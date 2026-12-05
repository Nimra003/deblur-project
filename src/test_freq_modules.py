"""
CPU test for freq_modules.py. Uses a tiny Restormer so it runs in seconds.

  python src\\test_freq_modules.py --arch "%USERPROFILE%\\restormer-official\\basicsr\\models\\archs\\restormer_arch.py"
"""
import argparse
import copy
import importlib.util
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freq_modules as FM  # noqa: E402

SMALL = dict(
    inp_channels=3, out_channels=3, dim=16,
    num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
)

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))


def load_restormer(path):
    spec = importlib.util.spec_from_file_location("restormer_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Restormer


def max_diff(a, b):
    return (a - b).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, help="path to restormer_arch.py from the official repo")
    args = ap.parse_args()

    arch = load_restormer(args.arch)
    torch.manual_seed(0)
    A = arch(**SMALL).eval()
    x = torch.rand(1, 3, 48, 64)
    with torch.no_grad():
        yA = A(x)
    check("A runs and keeps the input shape", yA.shape == x.shape)

    # ---- branch and gate on their own
    br = FM.FrequencyBranch(8)
    z = torch.randn(2, 8, 15, 21)                      # odd sizes on purpose
    with torch.no_grad():
        out = br(z)
    check("frequency branch keeps odd sizes (15x21)", out.shape == z.shape)
    check("frequency branch output is exactly zero at start", out.abs().max().item() == 0.0)
    mask = br.lowpass_mask(16, 16, torch.device("cpu"))
    check("low-pass mask shape and range", mask.shape == (1, 8, 16, 9) and 0.0 <= mask.min().item() and mask.max().item() <= 1.0,
          f"shape {tuple(mask.shape)}")
    gate = FM.SpatialGate(8)
    with torch.no_grad():
        g = gate(z)
    check("gate starts at sigmoid(-4) = 0.018", abs(g.mean().item() - 0.018) < 1e-3, f"mean {g.mean().item():.4f}")

    # ---- whole network, two placements
    placements = {"default (dec2, dec1)": FM.DEFAULT_LEVELS, "all decoder + refinement": ("dec3", "dec2", "dec1", "refine")}
    for label, levels in placements.items():
        print(f"\n--- placement: {label}")
        B = FM.convert_to_variant(copy.deepcopy(A), "B", levels).eval()
        C_blend = FM.convert_to_variant(copy.deepcopy(A), "C", levels, gate_mode="blend").eval()
        C_res = FM.convert_to_variant(copy.deepcopy(A), "C", levels, gate_mode="residual").eval()
        with torch.no_grad():
            yB, yCb, yCr = B(x), C_blend(x), C_res(x)
        check("B output shape", yB.shape == x.shape)
        check("B equals A at start", max_diff(yB, yA) < 1e-6, f"max diff {max_diff(yB, yA):.2e}")
        check("C (residual gate) equals A at start", max_diff(yCr, yA) < 1e-6, f"max diff {max_diff(yCr, yA):.2e}")
        d = max_diff(yCb, yA)
        check("C (blend gate) is close to A at start", d < 0.05, f"max diff {d:.2e}; expected small, about 1e-3 to 1e-2")

        # old weights still load by name; only new parameters are missing
        for name, model in (("B", B), ("C", C_blend)):
            res = copy.deepcopy(model).load_state_dict(A.state_dict(), strict=False)
            only_new = all((".freq." in k or ".gate." in k) for k in res.missing_keys)
            check(f"{name}: pretrained weights load by name", len(res.unexpected_keys) == 0 and only_new,
                  f"{len(res.missing_keys)} new keys, {len(res.unexpected_keys)} unexpected")

        # parameters
        nA, nB, nC = FM.count_params(A), FM.count_params(B), FM.count_params(C_blend)
        added_b = sum(p.numel() for n, p in B.named_parameters() if n in FM.new_parameter_names(B))
        check("new_parameter_names covers exactly the added parameters", added_b == nB - nA,
              f"A {nA:,}  B {nB:,} (+{100 * (nB - nA) / nA:.1f}%)  C {nC:,} (+{100 * (nC - nA) / nA:.1f}%)")

        # gradients reach the new parts and the old weights
        for name, model in (("B", FM.convert_to_variant(copy.deepcopy(A), "B", levels)),
                            ("C", FM.convert_to_variant(copy.deepcopy(A), "C", levels, gate_mode="blend"))):
            model.train()
            model.zero_grad()
            loss = model(x).abs().mean()
            loss.backward()
            names = dict(model.named_parameters())
            g_out = [p.grad.abs().sum().item() for n, p in names.items() if n.endswith("freq.proj_out.weight")]
            check(f"{name}: gradient reaches freq.proj_out (zero-initialised)", len(g_out) > 0 and all(v > 0 for v in g_out))
            g_old = [p.grad.abs().sum().item() for n, p in names.items() if "attn.qkv.weight" in n]
            check(f"{name}: gradient reaches the pretrained attention weights", len(g_old) > 0 and all(v > 0 for v in g_old))
            if name == "C":
                g_gate = [p.grad.abs().sum().item() for n, p in names.items() if n.endswith("gate.pw.bias")]
                check("C: gradient reaches the gate", len(g_gate) > 0 and all(v > 0 for v in g_gate))

    print()
    if all(results):
        print(f"ALL {len(results)} TESTS PASSED")
    else:
        print(f"{results.count(False)} of {len(results)} CHECKS FAILED - paste this output to Claude")
        sys.exit(1)


if __name__ == "__main__":
    main()
