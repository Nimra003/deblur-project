"""
Day 1-2 benchmark for the Restormer motion-deblurring project (Kaggle, GPU T4 x2).

What it measures
  1. Parameter count and MACs at 256x256 (compare with the published ~141 G figure
     to confirm the counting convention).
  2. Training-step speed (it/s) and peak GPU memory for several patch/batch sizes.
  3. Inference latency and peak memory at 1280x720, batch size 1.
  4. Estimated hours for N training iterations and for evaluating all test sets.

Usage (inside the cloned Restormer repo, on a GPU notebook):
  python benchmark.py --repo . --weights Motion_Deblurring/pretrained_models/motion_deblurring.pth
  python benchmark.py --repo . --gpu 1            # benchmark the second T4
  python benchmark.py --dummy                     # CPU smoke test, no repo/GPU needed

To test two variants at once (one process per GPU), run two copies at the same time:
  CUDA_VISIBLE_DEVICES=0 python benchmark.py --repo . --tag gpu0 &
  CUDA_VISIBLE_DEVICES=1 python benchmark.py --repo . --tag gpu1 &
"""
import argparse
import importlib.util
import json
import os
import time

import torch
import torch.nn as nn

# Network settings for the motion-deblurring model. Check them against
# Motion_Deblurring/Options/Deblurring_Restormer.yml in the repo before trusting results.
RESTORMER_PARAMS = dict(
    inp_channels=3, out_channels=3, dim=48,
    num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
)

# Number of test images: GoPro 1,111 + HIDE 2,025 + RealBlur-R 980 + RealBlur-J 980
N_TEST_IMAGES = 1111 + 2025 + 980 + 980


def load_restormer(repo, weights=None):
    path = os.path.join(repo, "basicsr", "models", "archs", "restormer_arch.py")
    spec = importlib.util.spec_from_file_location("restormer_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.Restormer(**RESTORMER_PARAMS)
    if weights:
        ckpt = torch.load(weights, map_location="cpu")
        model.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt)
        print(f"loaded weights from {weights}")
    return model


class DummyNet(nn.Module):
    """Tiny stand-in so the script can be smoke-tested on CPU without the repo."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 3, 3, padding=1)
        )

    def forward(self, x):
        return x + self.body(x)


def is_oom(err):
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_gb(device):
    if device.type != "cuda":
        return float("nan")
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def count_flops(model, device, size=256):
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        print("FlopCounterMode not available (needs torch >= 2.1); skipping FLOPs")
        return None
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    flops = counter.get_total_flops()
    return flops / 1e9, flops / 2e9  # GFLOPs (2 per multiply-add), GMACs


def bench_train(model, device, patch, batch, amp, warmup=3, iters=10):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    x = torch.randn(batch, 3, patch, patch, device=device)
    y = torch.randn(batch, 3, patch, patch, device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            loss = (model(x) - y).abs().mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    sync(device)
    t0 = time.time()
    for _ in range(iters):
        step()
    sync(device)
    dt = (time.time() - t0) / iters
    return 1.0 / dt, peak_gb(device)


def bench_infer(model, device, h, w, amp, warmup=3, iters=10):
    model.eval()
    x = torch.randn(1, 3, h, w, device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        for _ in range(warmup):
            model(x)
        sync(device)
        t0 = time.time()
        for _ in range(iters):
            model(x)
        sync(device)
    return (time.time() - t0) / iters, peak_gb(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".", help="path to the cloned swz30/Restormer repo")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="also benchmark fp16 autocast")
    ap.add_argument("--dummy", action="store_true", help="CPU smoke test with a tiny model")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--patches", type=int, nargs="+", default=[128, 192, 256])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", default="benchmark_results.json")
    args = ap.parse_args()

    if args.dummy or not torch.cuda.is_available():
        device = torch.device("cpu")
        print("Running on CPU" + (" (dummy model)" if args.dummy else " - no GPU found"))
    else:
        device = torch.device(f"cuda:{args.gpu}")
        props = torch.cuda.get_device_properties(device)
        print(f"GPU: {props.name}, {props.total_memory / 1024 ** 3:.1f} GB")

    model = DummyNet() if args.dummy else load_restormer(args.repo, args.weights)
    model.to(device)
    results = {"device": str(device), "train": [], "infer": []}

    results["params_M"] = round(count_params(model), 2)
    print(f"Parameters: {results['params_M']} M (published: 26.1 M)")

    fl = count_flops(model, device)
    if fl:
        results["gflops_256"], results["gmacs_256"] = round(fl[0], 1), round(fl[1], 1)
        print(f"256x256: {fl[0]:.1f} GFLOPs = {fl[1]:.1f} GMACs  (papers list ~141 G for Restormer; "
              f"whichever of the two matches tells you the convention to use)")

    amp_modes = [False, True] if args.amp else [False]
    print("\n--- Training step (AdamW, L1) ---")
    for amp in amp_modes:
        for patch in args.patches:
            for batch in args.batches:
                try:
                    its, mem = bench_train(model, device, patch, batch, amp)
                    print(f"amp={amp!s:5} patch={patch:3d} batch={batch:2d}: {its:5.2f} it/s, {mem:5.1f} GB peak")
                    results["train"].append(dict(amp=amp, patch=patch, batch=batch, it_per_s=round(its, 3), peak_gb=round(mem, 2)))
                except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                    if is_oom(e):
                        print(f"amp={amp!s:5} patch={patch:3d} batch={batch:2d}: OOM")
                        results["train"].append(dict(amp=amp, patch=patch, batch=batch, oom=True))
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        break  # larger batches will also fail at this patch size
                    raise

    print("\n--- Inference, batch 1 ---")
    h, w = (64, 64) if args.dummy else (720, 1280)
    for amp in amp_modes:
        try:
            dt, mem = bench_infer(model, device, h, w, amp)
            print(f"amp={amp!s:5} {w}x{h}: {dt:.3f} s/image, {mem:.1f} GB peak")
            results["infer"].append(dict(amp=amp, size=f"{w}x{h}", s_per_image=round(dt, 3), peak_gb=round(mem, 2)))
            eval_h = dt * N_TEST_IMAGES / 3600
            print(f"   -> evaluating all {N_TEST_IMAGES} test images once: about {eval_h:.1f} GPU-hours per model "
                  f"(HIDE and RealBlur images are smaller, so this is an upper bound)")
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if is_oom(e):
                print(f"amp={amp!s:5} {w}x{h}: OOM -> you will need tiled inference")
                results["infer"].append(dict(amp=amp, size=f"{w}x{h}", oom=True))
            else:
                raise

    ok = [r for r in results["train"] if not r.get("oom") and not r["amp"]]
    if ok:
        print("\n--- Estimated GPU-hours for N fine-tuning iterations (fp32) ---")
        for r in ok:
            hours = [f"{n // 1000}k: {n / r['it_per_s'] / 3600:.1f}h" for n in (5000, 10000, 20000)]
            print(f"patch={r['patch']:3d} batch={r['batch']:2d} ({r['it_per_s']} it/s): " + "  ".join(hours))

    out = f"{os.path.splitext(args.out)[0]}_{args.tag}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out}. Paste the printed table into your team notes.")


if __name__ == "__main__":
    main()
