"""
test_model_d.py
Checks that D starts as original Restormer at alpha=0, preserves pretrained
weights, has working gradients, and completes a forward/backward pass.

Example:
python test_model_d.py --repo /path/to/Restormer
Optional official checkpoint:
python test_model_d.py --repo /path/to/Restormer --weights /path/to/motion_deblurring.pth
"""
import argparse
import copy
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freq_modules as FM


def load_arch(repo):
    path = os.path.join(repo, "basicsr", "models", "archs", "restormer_arch.py")
    spec = importlib.util.spec_from_file_location("restormer_arch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Restormer


def get_state(obj):
    if isinstance(obj, dict):
        for key in ("params", "model", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = load_arch(args.repo)

    params = dict(
        inp_channels=3, out_channels=3, dim=16,
        num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type="WithBias", dual_pixel_task=False
    )
    original = arch(**params)
    if args.weights:
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
        original.load_state_dict(get_state(ckpt), strict=True)

    model_d = copy.deepcopy(original)
    FM.convert_to_variant(model_d, "D", levels=FM.DEFAULT_LEVELS)
    original = original.to(device).eval()
    model_d = model_d.to(device).eval()

    # With frequency strength initialized to zero, D must equal original A.
    x = torch.randn(1, 3, 64, 64, device=device)
    with torch.no_grad():
        y_a = original(x)
        y_d = model_d(x)
    max_diff = (y_a - y_d).abs().max().item()
    print(f"Initial A-vs-D max absolute difference: {max_diff:.10g}")
    assert torch.allclose(y_a, y_d, atol=1e-6, rtol=1e-5), (
        "D does not reproduce original Restormer at zero frequency strength."
    )

    # Backward pass: new frequency strengths must receive finite gradients.
    model_d.train()
    model_d.zero_grad(set_to_none=True)
    out = model_d(x)
    loss = out.abs().mean()
    loss.backward()

    strengths = [
        p.grad for n, p in model_d.named_parameters()
        if n.endswith(".freq_strength")
    ]
    assert strengths, "No freq_strength parameters were found."
    assert all(g is not None and torch.isfinite(g).all() for g in strengths)
    print("Frequency-strength gradients: OK")

    # Original pretrained MDTA names must still be present.
    keys = model_d.state_dict().keys()
    for required in (
        "decoder_level2.0.attn.qkv.weight",
        "decoder_level2.0.attn.qkv_dwconv.weight",
        "decoder_level2.0.attn.project_out.weight",
    ):
        assert required in keys, f"Missing original pretrained key: {required}"
    print("Original MDTA state-dict names: preserved")
    print(f"Model D parameters: {FM.count_params(model_d):,}")
    print("ALL MODEL D TESTS PASSED")


if __name__ == "__main__":
    main()
