"""
freq_modules.py
Safe extension of the Restormer project with variants A, B, C and D.

A: Original Restormer.
B: Original MDTA output + additive frequency branch.
C: Original MDTA output + gated frequency branch.
D: Frequency-Conditioned MDTA (FC-MDTA).

D modifies the attention-logit calculation INSIDE MDTA:
    logits = (Q K^T) * temperature
           + alpha * (Q_high K_high^T) * temperature

Q_high and K_high are high-frequency components obtained by subtracting a
learnable soft low-pass reconstruction from Q and K. alpha is initialized
to zero, so D starts exactly equivalent to original Restormer at initialization.

For D, the original MDTA parameter names are preserved:
    temperature, qkv, qkv_dwconv, project_out
New parameters:
    freq_cutoff, freq_strength

Only decoder_level2 and decoder_level1 are modified by default.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LEVELS = ("dec2", "dec1")
LEVEL_ATTR = {
    "dec3": "decoder_level3",
    "dec2": "decoder_level2",
    "dec1": "decoder_level1",
    "refine": "refinement",
}


def _state(ckpt):
    if isinstance(ckpt, dict):
        for key in ("params", "model", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


class FrequencyBranch(nn.Module):
    """Original B/C frequency branch; retained unchanged for reproducibility."""
    def __init__(self, dim, bias=False, tau=0.03):
        super().__init__()
        self.tau = float(tau)
        self.cutoff = nn.Parameter(torch.linspace(0.05, 0.35, dim))
        self.proj_in = nn.Conv2d(2 * dim, dim, kernel_size=1, bias=bias)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        nn.init.zeros_(self.proj_out.weight)
        if bias:
            nn.init.zeros_(self.proj_out.bias)

    def lowpass_mask(self, h, w, device):
        fy = torch.fft.fftfreq(h, device=device).abs()
        fx = torch.fft.rfftfreq(w, device=device)
        radius = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        cutoff = self.cutoff.clamp(0.01, 0.5).view(-1, 1, 1)
        return torch.sigmoid((cutoff - radius.unsqueeze(0)) / self.tau).unsqueeze(0)

    def forward(self, y):
        h, w = y.shape[-2:]
        with torch.autocast(device_type=y.device.type, enabled=False):
            yf = y.float()
            spec = torch.fft.rfft2(yf, norm="ortho")
            mask = self.lowpass_mask(h, w, y.device)
            low = torch.fft.irfft2(spec * mask, s=(h, w), norm="ortho")
            feats = torch.cat([low, yf - low], dim=1)
        feats = feats.to(dtype=self.proj_in.weight.dtype)
        return self.proj_out(F.gelu(self.proj_in(feats)))


class SpatialGate(nn.Module):
    """Per-pixel, per-channel gate used by variant C."""
    def __init__(self, dim, bias_init=-4.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw.weight)
        nn.init.constant_(self.pw.bias, bias_init)

    def forward(self, y):
        return torch.sigmoid(self.pw(self.dw(y)))


class FreqTransformerBlock(nn.Module):
    """Original B/C wrapper; preserves the original norm and FFN modules."""
    def __init__(self, blk, variant="B", gate_mode="blend", gate_bias=-4.0):
        super().__init__()
        if variant not in ("B", "C"):
            raise ValueError("FreqTransformerBlock supports only B or C")
        if gate_mode not in ("blend", "residual"):
            raise ValueError("gate_mode must be 'blend' or 'residual'")
        self.norm1, self.attn = blk.norm1, blk.attn
        self.norm2, self.ffn = blk.norm2, blk.ffn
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


class FrequencyConditionedMDTA(nn.Module):
    """
    Variant D: changes the attention logits inside the original Restormer MDTA.

    The original MDTA layers are re-used directly, keeping their state-dict
    names unchanged. The added frequency term is zero-initialized.
    """
    def __init__(self, original_attn, tau=0.03):
        super().__init__()
        self.num_heads = original_attn.num_heads
        self.temperature = original_attn.temperature
        self.qkv = original_attn.qkv
        self.qkv_dwconv = original_attn.qkv_dwconv
        self.project_out = original_attn.project_out

        dim = self.qkv.in_channels
        self.tau = float(tau)
        # One learnable cutoff for each Q/K channel.
        self.freq_cutoff = nn.Parameter(torch.linspace(0.05, 0.35, dim))
        # One frequency contribution coefficient per attention head.
        self.freq_strength = nn.Parameter(torch.zeros(self.num_heads, 1, 1))

    def _high_frequency(self, z):
        """Return high-pass component of B,C,H,W tensor; FFT is performed in fp32."""
        b, c, h, w = z.shape
        with torch.autocast(device_type=z.device.type, enabled=False):
            zf = z.float()
            spectrum = torch.fft.rfft2(zf, norm="ortho")
            fy = torch.fft.fftfreq(h, device=z.device).abs()
            fx = torch.fft.rfftfreq(w, device=z.device)
            radius = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
            cutoff = self.freq_cutoff.clamp(0.01, 0.5).view(1, c, 1, 1)
            mask = torch.sigmoid((cutoff - radius.view(1, 1, h, -1)) / self.tau)
            low = torch.fft.irfft2(spectrum * mask, s=(h, w), norm="ortho")
            high = zf - low
        return high.to(dtype=z.dtype)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # Original Restormer channel-attention layout.
        qh = q.reshape(b, self.num_heads, -1, h * w)
        kh = k.reshape(b, self.num_heads, -1, h * w)
        vh = v.reshape(b, self.num_heads, -1, h * w)

        qn = F.normalize(qh, dim=-1)
        kn = F.normalize(kh, dim=-1)
        base_logits = (qn @ kn.transpose(-2, -1)) * self.temperature

        # Frequency-conditioned term: high-frequency Q/K channel correlations.
        q_high = self._high_frequency(q).reshape(b, self.num_heads, -1, h * w)
        k_high = self._high_frequency(k).reshape(b, self.num_heads, -1, h * w)
        q_high = F.normalize(q_high, dim=-1)
        k_high = F.normalize(k_high, dim=-1)
        freq_logits = (q_high @ k_high.transpose(-2, -1)) * self.temperature

        logits = base_logits + self.freq_strength.unsqueeze(0) * freq_logits
        attn = logits.softmax(dim=-1)
        out = attn @ vh
        out = out.reshape(b, c, h, w)
        return self.project_out(out)


def convert_to_variant(model, variant, levels=DEFAULT_LEVELS,
                       gate_mode="blend", gate_bias=-4.0):
    """Convert an official Restormer in place to A/B/C/D."""
    variant = variant.upper()
    if variant == "A":
        return model
    if variant not in ("B", "C", "D"):
        raise ValueError("variant must be A, B, C or D")

    for lv in levels:
        if lv not in LEVEL_ATTR:
            raise ValueError(f"Unknown level {lv!r}; choose from {tuple(LEVEL_ATTR)}")
        seq = getattr(model, LEVEL_ATTR[lv])
        for i in range(len(seq)):
            blk = seq[i]
            device = next(blk.parameters()).device
            if variant in ("B", "C"):
                seq[i] = FreqTransformerBlock(
                    blk, variant, gate_mode, gate_bias
                ).to(device)
            elif variant == "D":
                # Replace ONLY the MDTA module. TransformerBlock and residual
                # structure remain exactly as in official Restormer.
                blk.attn = FrequencyConditionedMDTA(blk.attn).to(device)
    return model


def build_variant(variant, arch_cls, arch_params, weights=None, levels=DEFAULT_LEVELS,
                  gate_mode="blend", gate_bias=-4.0, resume=None):
    """Load official checkpoint first, convert architecture, then load our checkpoint."""
    model = arch_cls(**arch_params)
    if weights is not None:
        official = torch.load(weights, map_location="cpu", weights_only=False)
        model.load_state_dict(_state(official), strict=True)
    model = convert_to_variant(model, variant, levels, gate_mode, gate_bias)
    if resume is not None:
        own = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(_state(own), strict=True)
    return model


def new_parameter_names(model):
    """Names of added B/C/D parameters for separate optimizer LR groups."""
    result = []
    for name, _ in model.named_parameters():
        if ".freq." in name or ".gate." in name:
            result.append(name)
        elif name.endswith(".freq_cutoff") or name.endswith(".freq_strength"):
            result.append(name)
    return result


def count_params(model):
    return sum(p.numel() for p in model.parameters())
