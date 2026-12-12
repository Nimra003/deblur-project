"""
inspect_models.py - (1) parameters and FLOPs of A, B, C   (2) how active did the trained branches become?

Runs on CPU, no GPU needed:
  python src\\inspect_models.py --repo "%USERPROFILE%\\restormer-official" ^
      --ckpt B=checkpoints\\B_final_weights.pth --ckpt C=checkpoints\\C_final_weights.pth --image some_photo.png

Part 1 uses 256x256 input. torch's FLOP counter covers convolutions and matrix products but NOT the FFT or
element-wise operations, so B and C are slightly under-counted: latency is the more honest cost figure.
Part 2 reports, for every block that received a branch:
  rel_out      mean|branch output| / mean|attention output| on your image   (about 0 = dormant, 0.1 or more = active)
  w_out, w_in  weight norms of the two 1x1 convolutions (w_out starts at exactly 0)
  cutoff_shift how far the learnable cutoffs moved from their starting values (cycles per pixel)
  gate         mean gate value, variant C only (starts at 0.018)
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freq_modules as FM  # noqa: E402

RESTORMER_PARAMS = dict(
    inp_channels=3, out_channels=3, dim=48,
    num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
)


def load_arch_class(repo):
    path = os.path.join(repo, "basicsr", "models", "archs", "restormer_arch.py")
    spec = importlib.util.spec_from_file_location("restormer_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Restormer


def count_flops(model, size=256):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    total = counter.get_total_flops()
    return total / 1e9, total / 2e9      # GFLOPs (2 per multiply-add), GMACs


def load_checkpoint_model(path, arch_cls):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = FM.build_variant(ck["variant"], arch_cls, RESTORMER_PARAMS, weights=None,
                             levels=tuple(ck.get("levels", FM.DEFAULT_LEVELS)),
                             gate_mode=ck.get("gate_mode", "blend"), gate_bias=ck.get("gate_bias", -4.0))
    model.load_state_dict(ck["params"])
    return model.eval(), ck


def load_image(path, size=256):
    from PIL import Image
    a = np.array(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    s = min(size, (min(h, w) // 8) * 8)
    top, left = (h - s) // 2, (w - s) // 2
    a = a[top:top + s, left:left + s]
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def branch_report(model, x):
    blocks = [(n, m) for n, m in model.named_modules() if isinstance(m, FM.FreqTransformerBlock)]
    store = {n: {} for n, _ in blocks}
    hooks = []
    for n, b in blocks:
        hooks.append(b.attn.register_forward_hook(lambda m, i, o, n=n: store[n].__setitem__("a", o.detach())))
        hooks.append(b.freq.register_forward_hook(lambda m, i, o, n=n: store[n].__setitem__("f", o.detach())))
        if b.gate is not None:
            hooks.append(b.gate.register_forward_hook(lambda m, i, o, n=n: store[n].__setitem__("g", o.detach())))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    rows = []
    for n, b in blocks:
        a, f = store[n]["a"], store[n]["f"]
        init_cut = torch.linspace(0.05, 0.35, b.freq.cutoff.numel())
        rows.append(dict(
            block=n,
            rel_out=(f.abs().mean() / a.abs().mean().clamp_min(1e-12)).item(),
            w_out=b.freq.proj_out.weight.norm().item(),
            w_in=b.freq.proj_in.weight.norm().item(),
            cutoff_shift=(b.freq.cutoff.detach() - init_cut).abs().mean().item(),
            gate=store[n]["g"].mean().item() if "g" in store[n] else float("nan"),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="folder containing basicsr/ (official Restormer clone)")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=path to a final_weights.pth (repeat)")
    ap.add_argument("--image", default=None, help="any image, used for the branch-activity check")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    arch_cls = load_arch_class(args.repo)

    print("=== Part 1: parameters and FLOPs (256x256, CPU) ===")
    base_params = base_gflops = None
    for variant in ("A", "B", "C"):
        model = FM.build_variant(variant, arch_cls, RESTORMER_PARAMS)
        n = FM.count_params(model)
        gf, gm = count_flops(model, args.size)
        if variant == "A":
            base_params, base_gflops = n, gf
        print(f"{variant}: {n:>12,} parameters ({100 * (n - base_params) / base_params:+.2f}%)   "
              f"{gf:7.1f} GFLOPs / {gm:7.1f} GMACs counted ({100 * (gf - base_gflops) / base_gflops:+.2f}%)")

    if not args.ckpt:
        return
    if not args.image:
        raise SystemExit("--image is required for the activity check")
    x = load_image(args.image, args.size)
    print(f"\n=== Part 2: how active are the trained branches? (image crop {tuple(x.shape[2:])}) ===")
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        model, ck = load_checkpoint_model(path, arch_cls)
        print(f"\n{name}: variant {ck['variant']}, iteration {ck.get('iter')}, blocks with a branch: {list(ck.get('levels', []))}")
        print(f"{'block':28s} {'rel_out':>9s} {'w_out':>8s} {'w_in':>8s} {'cutoff_shift':>13s} {'gate':>7s}")
        rows = branch_report(model, x)
        for r in rows:
            print(f"{r['block']:28s} {r['rel_out']:9.4f} {r['w_out']:8.4f} {r['w_in']:8.3f} {r['cutoff_shift']:13.5f} {r['gate']:7.3f}")
        print(f"average rel_out over {len(rows)} blocks: {np.mean([r['rel_out'] for r in rows]):.4f}")


if __name__ == "__main__":
    main()
