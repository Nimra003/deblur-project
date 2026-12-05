"""
train.py - matched fine-tuning of variants A, B and C from the official GoPro checkpoint.

Everything that must stay identical across variants is a command-line argument with a default, so give
A, B and C exactly the same --iters --patch --batch --lr --lr_new_mult --min_lr --warmup --wd --clip --amp --seed.

  A  original Restormer, fine-tuned (this is the fair control: it gets the same extra training)
  B  + frequency branch        C  + gated frequency branch      (see freq_modules.py)

Data: GoPro training sequences, folders  <train_dir>/<sequence>/<blur_name>/*.png  and  <train_dir>/<sequence>/sharp/*.png
The last --val_seqs sequences (sorted by name) are held out for monitoring; the real test sets are never touched here.

Kaggle (one process per GPU):
  CUDA_VISIBLE_DEVICES=0 python train.py --variant A --repo R --weights W --train_dir T --out_dir /kaggle/working/ckpt/A ...
Resume: run the same command again (it picks up out_dir/last.pth), or add --resume PATH to continue from an attached output.
Laptop smoke test (CPU, tiny model, synthetic data, a few seconds):
  python src\\train.py --smoke --variant B --iters 6 --save_every 3 --out_dir %TEMP%\\smoke_B --repo <restormer-official folder>
"""
import argparse
import csv
import importlib.util
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freq_modules as FM  # noqa: E402

IMG_EXTS = (".png", ".jpg", ".jpeg")

RESTORMER_PARAMS = dict(
    inp_channels=3, out_channels=3, dim=48,
    num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
)
SMALL_PARAMS = dict(RESTORMER_PARAMS, dim=16, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1)


# ------------------------------------------------------------------ model
def load_arch_class(repo):
    path = os.path.join(repo, "basicsr", "models", "archs", "restormer_arch.py")
    try:
        spec = importlib.util.spec_from_file_location("restormer_arch", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Restormer
    except Exception as err:
        print(f"file-path import failed ({err}); trying the package import")
        sys.path.insert(0, repo)
        from basicsr.models.archs.restormer_arch import Restormer
        return Restormer


def make_scaler(device_type, enabled):
    try:
        return torch.amp.GradScaler(device_type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


# ------------------------------------------------------------------ data
def read_rgb(path):
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))


def to_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(255.0)


def list_sequences(root, blur_name):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, blur_name)))


def list_pairs(root, seqs, blur_name):
    pairs = []
    for s in seqs:
        bdir, sdir = os.path.join(root, s, blur_name), os.path.join(root, s, "sharp")
        for f in sorted(os.listdir(bdir)):
            if f.lower().endswith(IMG_EXTS) and os.path.exists(os.path.join(sdir, f)):
                pairs.append((os.path.join(bdir, f), os.path.join(sdir, f)))
    return pairs


class TrainSet(Dataset):
    """Random pair, random crop, random flips. 'length' is the number of samples still needed."""

    def __init__(self, pairs, patch, length):
        self.pairs, self.patch, self.length = pairs, patch, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        b, s = self.pairs[random.randrange(len(self.pairs))]
        x, y = read_rgb(b), read_rgb(s)
        h, w = x.shape[:2]
        ps = self.patch
        if h < ps or w < ps:
            raise ValueError(f"patch {ps} is larger than the image {h}x{w}")
        top, left = random.randint(0, h - ps), random.randint(0, w - ps)
        x, y = x[top:top + ps, left:left + ps], y[top:top + ps, left:left + ps]
        if random.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        if random.random() < 0.5:
            x, y = x[::-1], y[::-1]
        return to_tensor(x), to_tensor(y)


class ValSet(Dataset):
    """Fixed, evenly spaced frames from the held-out sequences, centre-cropped."""

    def __init__(self, pairs, n, crop):
        step = max(1, len(pairs) // n)
        self.pairs, self.crop = pairs[::step][:n], crop

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        b, s = self.pairs[i]
        x, y = read_rgb(b), read_rgb(s)
        h, w = x.shape[:2]
        c = self.crop
        top, left = (h - c) // 2, (w - c) // 2
        return to_tensor(x[top:top + c, left:left + c]), to_tensor(y[top:top + c, left:left + c])


class SyntheticTrain(Dataset):
    def __init__(self, patch, length):
        self.patch, self.length = patch, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        y = torch.rand(3, self.patch, self.patch, generator=g)
        return (y + 0.05 * torch.randn(3, self.patch, self.patch, generator=g)).clamp(0, 1), y


# ------------------------------------------------------------------ training helpers
def make_optimizer(model, lr, lr_new_mult, wd):
    new_names = set(FM.new_parameter_names(model))
    base, new = [], []
    for n, p in model.named_parameters():
        (new if n in new_names else base).append(p)
    groups = [dict(params=base, lr=lr, base_lr=lr, mult=1.0)]
    if new:
        groups.append(dict(params=new, lr=lr * lr_new_mult, base_lr=lr * lr_new_mult, mult=lr_new_mult))
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=wd)


def lr_at(it, total, base_lr, min_lr, warmup):
    if it < warmup:
        return base_lr * (it + 1) / warmup
    t = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def validate(model, ds, device, amp):
    model.eval()
    psnrs = []
    for i in range(len(ds)):
        x, y = ds[i]
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x.unsqueeze(0).to(device))
        out = (out.float().clamp(0, 1) * 255).round()
        tgt = (y.unsqueeze(0).to(device) * 255).round()
        mse = ((out - tgt) ** 2).mean().item()
        psnrs.append(100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse))
    model.train()
    return float(np.mean(psnrs))


def save_ckpt(path, model, opt, scaler, it, args):
    tmp = path + ".tmp"
    torch.save({"params": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "iter": it, "variant": args.variant, "levels": list(args.levels),
                "gate_mode": args.gate_mode, "gate_bias": args.gate_bias}, tmp)
    os.replace(tmp, path)


def append_row(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A", choices=["A", "B", "C"])
    ap.add_argument("--repo", required=True, help="folder containing basicsr/ (official Restormer repo)")
    ap.add_argument("--weights", default=None, help="official motion_deblurring.pth (starting point)")
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--blur_name", default="blur", help="name of the blurred-image folder inside each sequence")
    ap.add_argument("--val_seqs", type=int, default=2, help="number of held-out sequences (0 = no validation)")
    ap.add_argument("--val_n", type=int, default=24)
    ap.add_argument("--val_crop", type=int, default=512)
    ap.add_argument("--val_every", type=int, default=500, help="0 = only at start and end")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_new_mult", type=float, default=10.0, help="learning-rate multiplier for the new B/C parameters")
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.01, help="gradient-norm clip (check against the official training code)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast; same setting for every variant")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop cleanly after this many minutes (0 = no limit)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--levels", nargs="+", default=list(FM.DEFAULT_LEVELS))
    ap.add_argument("--gate_mode", default="blend", choices=["blend", "residual"])
    ap.add_argument("--gate_bias", type=float, default=-4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="CPU test: tiny model, synthetic data")
    args = ap.parse_args()

    if args.smoke:
        args.patch, args.batch, args.workers, args.val_seqs, args.val_crop, args.val_n = 64, 2, 0, 0, 64, 2
        args.log_every = 1
        arch_params, device = SMALL_PARAMS, torch.device("cpu")
    else:
        if not (args.weights and args.train_dir):
            ap.error("--weights and --train_dir are required (or use --smoke)")
        arch_params = RESTORMER_PARAMS
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- model
    model = FM.build_variant(args.variant, load_arch_class(args.repo), arch_params,
                             weights=None if args.smoke else args.weights,
                             levels=args.levels, gate_mode=args.gate_mode, gate_bias=args.gate_bias)
    model = model.to(device).train()
    n_all, n_new = FM.count_params(model), sum(p.numel() for n, p in model.named_parameters() if n in set(FM.new_parameter_names(model)))
    print(f"variant {args.variant} | device {device} | parameters {n_all:,} (new {n_new:,}) | amp {use_amp}")
    opt = make_optimizer(model, args.lr, args.lr_new_mult, args.wd)
    scaler = make_scaler(device.type, use_amp)

    # ---- resume
    ckpt_path = args.resume or os.path.join(args.out_dir, "last.pth")
    start_iter = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("variant") != args.variant:
            raise SystemExit(f"checkpoint is variant {ck.get('variant')} but --variant is {args.variant}")
        model.load_state_dict(ck["params"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_iter = int(ck["iter"])
        print(f"resumed from iteration {start_iter} ({ckpt_path})")
    elif args.resume:
        raise SystemExit(f"--resume file not found: {args.resume}")
    if start_iter >= args.iters:
        print(f"already at iteration {start_iter} >= --iters {args.iters}; nothing to do")
        return

    # ---- data
    remaining = (args.iters - start_iter) * args.batch
    val_ds = None
    if args.smoke:
        train_ds = SyntheticTrain(args.patch, remaining)
        val_ds = SyntheticTrain(args.val_crop, args.val_n)
    else:
        seqs = list_sequences(args.train_dir, args.blur_name)
        if len(seqs) <= args.val_seqs:
            raise SystemExit(f"found {len(seqs)} sequences in {args.train_dir}; need more than --val_seqs {args.val_seqs}")
        train_seqs, val_seqs = seqs[:len(seqs) - args.val_seqs], seqs[len(seqs) - args.val_seqs:]
        train_pairs = list_pairs(args.train_dir, train_seqs, args.blur_name)
        print(f"training pairs {len(train_pairs)} from {len(train_seqs)} sequences; held out {val_seqs}")
        train_ds = TrainSet(train_pairs, args.patch, remaining)
        if val_seqs:
            val_ds = ValSet(list_pairs(args.train_dir, val_seqs, args.blur_name), args.val_n, args.val_crop)
    torch.manual_seed(args.seed + start_iter)   # different crops after a resume
    loader_kwargs = dict(batch_size=args.batch, shuffle=False, num_workers=args.workers, drop_last=True,
                         pin_memory=device.type == "cuda")
    if args.workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(train_ds, **loader_kwargs)

    log_csv, val_csv = os.path.join(args.out_dir, "train_log.csv"), os.path.join(args.out_dir, "val_log.csv")
    if val_ds is not None and start_iter == 0:
        p = validate(model, val_ds, device, use_amp)
        print(f"validation at iteration 0: {p:.3f} dB on {len(val_ds)} held-out crops")
        append_row(val_csv, ["iter", "val_psnr"], {"iter": 0, "val_psnr": round(p, 4)})

    # ---- train
    t_start = time.time()
    t_log, loss_sum, loss_n, it = time.time(), 0.0, 0, start_iter
    stopped_early = False
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(it, args.iters, g["base_lr"], args.min_lr * g["mult"], args.warmup)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        loss = torch.nn.functional.l1_loss(out.float(), y)
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is not finite at iteration {it}; last good checkpoint is {ckpt_path}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        scaler.step(opt)
        scaler.update()
        it += 1
        loss_sum, loss_n = loss_sum + loss.item(), loss_n + 1

        if it % args.log_every == 0 or it == args.iters:
            ips = loss_n / (time.time() - t_log)
            mem = torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else float("nan")
            row = dict(iter=it, loss=round(loss_sum / loss_n, 5), lr=f"{opt.param_groups[0]['lr']:.2e}",
                       it_per_s=round(ips, 3), peak_gb=round(mem, 2))
            print("  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
            append_row(log_csv, list(row), row)
            t_log, loss_sum, loss_n = time.time(), 0.0, 0
        if it % args.save_every == 0 and it < args.iters:
            save_ckpt(ckpt_path, model, opt, scaler, it, args)
        if val_ds is not None and args.val_every and it % args.val_every == 0 and it < args.iters:
            p = validate(model, val_ds, device, use_amp)
            print(f"validation at iteration {it}: {p:.3f} dB")
            append_row(val_csv, ["iter", "val_psnr"], {"iter": it, "val_psnr": round(p, 4)})
        if args.max_minutes and (time.time() - t_start) / 60.0 > args.max_minutes and it < args.iters:
            stopped_early = True
            break

    save_ckpt(ckpt_path, model, opt, scaler, it, args)
    if stopped_early:
        print(f"stopped by --max_minutes at iteration {it}; rerun the same command to continue")
        return
    torch.save({"params": model.state_dict(), "iter": it, "variant": args.variant, "levels": list(args.levels),
                "gate_mode": args.gate_mode, "gate_bias": args.gate_bias},
               os.path.join(args.out_dir, "final_weights.pth"))
    if val_ds is not None:
        p = validate(model, val_ds, device, use_amp)
        print(f"validation at iteration {it}: {p:.3f} dB")
        append_row(val_csv, ["iter", "val_psnr"], {"iter": it, "val_psnr": round(p, 4)})
    print(f"done: {it} iterations in {(time.time() - t_start) / 60:.1f} min -> {args.out_dir}/final_weights.pth")


if __name__ == "__main__":
    main()
