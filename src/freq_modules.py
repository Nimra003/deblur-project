"""
freq_modules.py - variants B and C for the Restormer backbone-transfer project.

  A  original Restormer (nothing added)
  B  Restormer + frequency branch:         out = MDTA(y) + F_f
  C  Restormer + gated frequency branch:   out = G * F_f + (1 - G) * MDTA(y)      (gate_mode="blend")
                                       or  out = MDTA(y) + G * F_f                (gate_mode="residual")

y is the layer-normalised block input, exactly what MDTA receives in the official code.

Frequency branch (resolution independent, so it works on training patches and on full 1280x720 images):
  1. rfft2 of y.
  2. Per-channel soft low-pass mask on the radial frequency (cycles per pixel) with a learnable cutoff per channel.
  3. low = irfft2(spectrum * mask),  high = y - low   (the two bands are kept SEPARATE - their sum would just be y).
  4. F_f = W_out( GELU( W_in( concat[low, high] ) ) ),  W_in and W_out are 1x1 convolutions.
W_out starts at zero, so B starts exactly equal to A. The gate in C starts at sigmoid(gate_bias).

The new modules wrap the existing blocks, so every pretrained weight keeps its name and loads unchanged.
The FFT part always runs in float32 (cuFFT half precision only supports power-of-two sizes).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LEVELS = ("dec2", "dec1")
LEVEL_ATTR = {
    "dec3": "decoder_level3",   # H/4, 4*dim channels
    "dec2": "decoder_level2",   # H/2, 2*dim channels
    "dec1": "decoder_level1",   # H,   2*dim channels
    "refine": "refinement",     # H,   2*dim channels
}


class FrequencyBranch(nn.Module):
    def __init__(self, dim, bias=False, tau=0.03):
        super().__init__()
        self.tau = tau
        # one cutoff per channel (cycles/pixel, Nyquist = 0.5), spread so channels start with different bands
        self.cutoff = nn.Parameter(torch.linspace(0.05, 0.35, dim))
        self.proj_in = nn.Conv2d(2 * dim, dim, kernel_size=1, bias=bias)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        nn.init.zeros_(self.proj_out.weight)
        if bias:
            nn.init.zeros_(self.proj_out.bias)

    def lowpass_mask(self, h, w, device):
        fy = torch.fft.fftfreq(h, device=device).abs()        # (h,)
        fx = torch.fft.rfftfreq(w, device=device)             # (w//2 + 1,)
        r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)   # (h, w//2 + 1)
        cutoff = self.cutoff.clamp(0.01, 0.5).view(-1, 1, 1)  # (C, 1, 1)
        return torch.sigmoid((cutoff - r.unsqueeze(0)) / self.tau).unsqueeze(0)  # (1, C, h, w//2 + 1)

    def forward(self, y):
        h, w = y.shape[-2:]
        with torch.autocast(device_type=y.device.type, enabled=False):
            yf = y.float()
            spec = torch.fft.rfft2(yf, norm="ortho")
            mask = self.lowpass_mask(h, w, y.device)
            low = torch.fft.irfft2(spec * mask, s=(h, w), norm="ortho")
            feats = torch.cat([low, yf - low], dim=1)
        feats = feats.to(self.proj_in.weight.dtype)
        return self.proj_out(F.gelu(self.proj_in(feats)))


class SpatialGate(nn.Module):
    """Per-pixel, per-channel gate G = sigmoid(1x1(dwconv3x3(y))); starts as the constant sigmoid(bias_init)."""

    def __init__(self, dim, bias_init=-4.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw.weight)
        nn.init.constant_(self.pw.bias, bias_init)

    def forward(self, y):
        return torch.sigmoid(self.pw(self.dw(y)))


class FreqTransformerBlock(nn.Module):
    """Wraps an official Restormer TransformerBlock (reuses its norm1, attn, norm2, ffn objects)."""

    def __init__(self, blk, variant="B", gate_mode="blend", gate_bias=-4.0):
        super().__init__()
        assert variant in ("B", "C")
        assert gate_mode in ("blend", "residual")
        self.norm1, self.attn, self.norm2, self.ffn = blk.norm1, blk.attn, blk.norm2, blk.ffn
        dim = blk.norm1.body.weight.shape[0]
        bias = blk.attn.qkv.bias is not None
        self.freq = FrequencyBranch(dim, bias=bias)
        self.gate = SpatialGate(dim, gate_bias) if variant == "C" else None
        self.gate_mode = gate_mode

    def forward(self, x):
        y = self.norm1(x)
        a = self.attn(y)
        f = self.freq(y)
        if self.gate is None:
            out = a + f
        else:
            g = self.gate(y)
            out = g * f + (1.0 - g) * a if self.gate_mode == "blend" else a + g * f
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


def convert_to_variant(model, variant, levels=DEFAULT_LEVELS, gate_mode="blend", gate_bias=-4.0):
    """Replace the blocks of the chosen decoder levels in an official Restormer, in place."""
    variant = variant.upper()
    if variant == "A":
        return model
    if variant not in ("B", "C"):
        raise ValueError("variant must be A, B or C")
    for lv in levels:
        seq = getattr(model, LEVEL_ATTR[lv])
        for i in range(len(seq)):
            blk = seq[i]
            device = next(blk.parameters()).device
            seq[i] = FreqTransformerBlock(blk, variant, gate_mode, gate_bias).to(device)
    return model


def _state(ckpt):
    if isinstance(ckpt, dict):
        for key in ("params", "model", "state_dict"):
            if key in ckpt:
                return ckpt[key]
    return ckpt


def build_variant(variant, arch_cls, arch_params, weights=None, levels=DEFAULT_LEVELS,
                  gate_mode="blend", gate_bias=-4.0, resume=None):
    """Official Restormer -> (load official weights) -> convert -> (load one of OUR checkpoints)."""
    model = arch_cls(**arch_params)
    if weights is not None:
        model.load_state_dict(_state(torch.load(weights, map_location="cpu")))   # strict: must match exactly
    model = convert_to_variant(model, variant, levels, gate_mode, gate_bias)
    if resume is not None:
        model.load_state_dict(_state(torch.load(resume, map_location="cpu")))
    return model


def new_parameter_names(model):
    """Names of the parameters added by B/C (useful for 'train only the new parts')."""
    return [n for n, _ in model.named_parameters() if ".freq." in n or ".gate." in n]


def count_params(model):
    return sum(p.numel() for p in model.parameters())
