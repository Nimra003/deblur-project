"""
eval_deblur.py - one evaluation script for every model variant (A, B, C).

Same metric code, same padding, same timing for every model, so the numbers can be compared.
  * PSNR and SSIM on RGB uint8 images (outputs clamped to [0, 1] and rounded before scoring).
  * Input padded to a multiple of 8 with reflection and cropped back, as in the official test code.
  * One CSV row per image (needed later for bootstrap confidence intervals).
  * Resumable: rerun the same command and finished images are skipped.
  * Shardable: split a dataset across two GPUs with --shard 0/1 --nshards 2.

Quick test (first 10 GoPro images, compare with your pilot numbers):
  python eval_deblur.py --repo R --data_root D --weights W --tag A --datasets GoPro --limit 10 --out_dir /kaggle/working/test_run

Full run on both T4s at once, then merge:
  CUDA_VISIBLE_DEVICES=0 python eval_deblur.py ... --tag A --shard 0 --nshards 2 &
  CUDA_VISIBLE_DEVICES=1 python eval_deblur.py ... --tag A --shard 1 --nshards 2 &
  wait
  python eval_deblur.py --summarize --tag A --out_dir OUT --data_root D

Evaluate a model fine-tuned by train.py (variant and settings are read from the checkpoint):
  python eval_deblur.py --repo R --data_root D --ckpt final_weights.pth --tag B_ft --out_dir OUT

R = folder that contains basicsr/ (the cloned Restormer repo)
D = folder that contains GoPro/, HIDE/, RealBlur_R/, RealBlur_J/ (the extracted "test" folder)
W = path to motion_deblurring.pth
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

DATASETS = ["GoPro", "HIDE", "RealBlur_R", "RealBlur_J"]
EXTS = (".png", ".jpg", ".jpeg")
FIELDS = ["dataset", "file", "psnr", "ssim", "seconds"]

# If load_state_dict complains about shapes, copy the exact settings from the notebook
# where you already loaded the checkpoint successfully (26,126,644 parameters).
RESTORMER_PARAMS = dict(
    inp_channels=3, out_channels=3, dim=48,
    num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
)


# ---------------------------------------------------------------- model
def load_arch_class(repo):
    import importlib.util
    path = os.path.join(repo, "basicsr", "models", "archs", "restormer_arch.py")
    try:
        spec = importlib.util.spec_from_file_location("restormer_arch", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Restormer
    except Exception as err:  # fall back to the package import your notebook used
        print(f"file-path import failed ({err}); trying the package import")
        sys.path.insert(0, repo)
        from basicsr.models.archs.restormer_arch import Restormer
        return Restormer


def build_model(args):
    """--ckpt (written by train.py): variant and settings are read from the checkpoint.
    Without --ckpt: the official weights; B and C then start exactly equal to A."""
    import torch
    arch_cls = load_arch_class(args.repo)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.ckpt:
        import freq_modules as FM
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        variant = ck.get("variant", args.variant)
        model = FM.build_variant(variant, arch_cls, RESTORMER_PARAMS, weights=None,
                                 levels=tuple(ck.get("levels", FM.DEFAULT_LEVELS)),
                                 gate_mode=ck.get("gate_mode", "blend"), gate_bias=ck.get("gate_bias", -4.0))
        model.load_state_dict(ck["params"] if "params" in ck else ck)
        print(f"loaded {args.ckpt}: variant {variant}, iteration {ck.get('iter', '?')}")
        return model
    model = arch_cls(**RESTORMER_PARAMS)
    ckpt = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt)
    if args.variant != "A":
        import freq_modules as FM
        model = FM.convert_to_variant(model, args.variant)
    return model


def restore(model, img_u8, device, amp=False):
    """Run the model on one RGB uint8 image. Returns (restored uint8 image, forward seconds)."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(img_u8).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    h, w = x.shape[2], x.shape[3]
    H, W = -(-h // 8) * 8, -(-w // 8) * 8
    if H != h or W != w:
        x = F.pad(x, (0, W - w, 0, H - h), mode="reflect")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        y = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    y = y[:, :, :h, :w].float().clamp(0, 1)
    out = (y[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return out, dt


# ---------------------------------------------------------------- data and metrics
def read_rgb(path):
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))


def list_pairs(data_root, dataset):
    inp = os.path.join(data_root, dataset, "input")
    tgt = os.path.join(data_root, dataset, "target")
    names = sorted(f for f in os.listdir(inp) if f.lower().endswith(EXTS))
    missing = [f for f in names if not os.path.exists(os.path.join(tgt, f))]
    if missing:
        raise FileNotFoundError(f"{dataset}: {len(missing)} inputs have no target, e.g. {missing[:3]}")
    return names


def psnr_u8(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def ssim_u8(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


# ---------------------------------------------------------------- run and summarize
def csv_path(args, dataset):
    return os.path.join(args.out_dir, f"{args.tag}_{dataset}_s{args.shard}.csv")


def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {row["file"] for row in csv.DictReader(f)}


def run(args, model, device, restore_fn=restore):
    os.makedirs(args.out_dir, exist_ok=True)
    for ds in args.datasets:
        names = list_pairs(args.data_root, ds)
        if args.limit:
            names = names[: args.limit]
        names = names[args.shard::args.nshards]
        path = csv_path(args, ds)
        done = load_done(path)
        todo = [n for n in names if n not in done]
        print(f"{ds}: {len(names)} images in this shard, {len(done)} already done, {len(todo)} to do", flush=True)
        new_file = not os.path.exists(path)
        t_start = time.time()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for k, name in enumerate(todo):
                inp = read_rgb(os.path.join(args.data_root, ds, "input", name))
                tgt = read_rgb(os.path.join(args.data_root, ds, "target", name))
                out, dt = restore_fn(model, inp, device, args.amp)
                if out.shape != tgt.shape:
                    raise ValueError(f"{ds}/{name}: output {out.shape} vs target {tgt.shape}")
                writer.writerow(dict(dataset=ds, file=name, psnr=round(psnr_u8(out, tgt), 4),
                                     ssim=round(ssim_u8(out, tgt), 5), seconds=round(dt, 3)))
                f.flush()
                if len(done) + k < args.save_samples:
                    from PIL import Image
                    sdir = os.path.join(args.out_dir, "samples", args.tag, ds)
                    os.makedirs(sdir, exist_ok=True)
                    Image.fromarray(out).save(os.path.join(sdir, os.path.splitext(name)[0] + ".png"))
                if (k + 1) % 25 == 0:
                    el = time.time() - t_start
                    print(f"  {ds} {k + 1}/{len(todo)}  {el / 60:.1f} min elapsed", flush=True)


def summarize(args):
    data = {}
    for path in sorted(glob.glob(os.path.join(args.out_dir, f"{args.tag}_*_s*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                data.setdefault(row["dataset"], {})[row["file"]] = row  # duplicates collapse
    summary = {}
    print(f"\nModel {args.tag}")
    print(f"{'dataset':12s} {'images':>8s} {'expected':>9s} {'PSNR':>8s} {'SSIM':>8s} {'median s':>9s}")
    for ds in DATASETS:
        if ds not in data:
            continue
        rows = list(data[ds].values())
        psnr = [float(r["psnr"]) for r in rows]
        ssim = [float(r["ssim"]) for r in rows]
        secs = [float(r["seconds"]) for r in rows]
        expected = len(list_pairs(args.data_root, ds)) if args.data_root else None
        summary[ds] = dict(images=len(rows), expected=expected, psnr=float(np.mean(psnr)),
                           ssim=float(np.mean(ssim)), median_seconds=float(np.median(secs)))
        flag = "" if expected in (None, len(rows)) else "   <-- INCOMPLETE"
        exp = "-" if expected is None else str(expected)
        print(f"{ds:12s} {len(rows):8d} {exp:>9s} {np.mean(psnr):8.3f} {np.mean(ssim):8.4f} {np.median(secs):9.2f}{flag}")
    if not summary:
        print("no CSV files found - check --out_dir and --tag")
        return
    out = os.path.join(args.out_dir, f"summary_{args.tag}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A")
    ap.add_argument("--repo", default=None, help="folder containing basicsr/ (the Restormer repo)")
    ap.add_argument("--data_root", default=None, help="folder containing GoPro/, HIDE/, RealBlur_R/, RealBlur_J/")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--ckpt", default=None, help="checkpoint from train.py (final_weights.pth or last.pth)")
    ap.add_argument("--tag", default=None, help="name used in output files, e.g. A, B, C")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--out_dir", default="/kaggle/working/results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of each dataset (for tests)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (the baseline should use fp32)")
    ap.add_argument("--save_samples", type=int, default=3, help="save the first N restored images per dataset")
    ap.add_argument("--summarize", action="store_true", help="merge the CSV files and print the table")
    args = ap.parse_args()
    args.tag = args.tag or args.variant

    if args.summarize:
        summarize(args)
        return
    if not (args.repo and args.data_root and (args.weights or args.ckpt)):
        ap.error("--repo, --data_root and one of --weights / --ckpt are required for evaluation")

    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    model = build_model(args).to(device).eval()
    run(args, model, device)
    if device.type == "cuda":
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GB")
    print("done - merge with: python eval_deblur.py --summarize --tag", args.tag, "--out_dir", args.out_dir)


if __name__ == "__main__":
    main()
