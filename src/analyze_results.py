"""
analyze_results.py - result tables, paired bootstrap confidence intervals and a figure.

Reads the per-image CSV files written by the evaluation scripts:
    <folder>/<tag>_<dataset>_s<shard>.csv      (columns: dataset, file, psnr, ssim, seconds)
and compares every model with a reference model on exactly the same images.

Each model is given as  NAME=FOLDER:TAG  (the tag is the part after the LAST colon):
  python src\\analyze_results.py ^
     --model Original=results\\A_baseline\\results:A ^
     --model A_ft=results\\abc_eval:A --model B=results\\abc_eval:B --model C=results\\abc_eval:C ^
     --reference A_ft --out results\\analysis

Confidence intervals (95%, paired, 10,000 resamples):
  * per image    - what the project plan promised
  * per sequence - frames of one video sequence (GoPro, HIDE) or one scene (RealBlur) are strongly
                   correlated, so this is the more honest interval
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

DATASETS = ["GoPro", "HIDE", "RealBlur_R", "RealBlur_J"]


def load_model(folder, tag):
    frames = []
    pattern = re.compile(rf"^{re.escape(tag)}_({'|'.join(DATASETS)})_s\d+\.csv$")
    for name in sorted(os.listdir(folder)):
        if pattern.match(name):
            frames.append(pd.read_csv(os.path.join(folder, name)))
    if not frames:
        raise SystemExit(f"no CSV files for tag '{tag}' in {folder}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["dataset", "file"])
    return df


def cluster_key(dataset, fname):
    if dataset == "HIDE":
        m = re.search(r"GOPR\d+", fname)
        return m.group(0) if m else fname
    return fname.split("-")[0]          # GoPro: GOPR0384_11_00   RealBlur: scene002


def bootstrap_ci(diffs, clusters=None, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot)
    if clusters is None:
        for start in range(0, n_boot, 1000):
            stop = min(n_boot, start + 1000)
            idx = rng.integers(0, n, size=(stop - start, n))
            means[start:stop] = diffs[idx].mean(axis=1)
    else:
        codes, uniq = pd.factorize(clusters)
        sums = np.bincount(codes, weights=diffs)
        counts = np.bincount(codes).astype(float)
        k = len(uniq)
        for start in range(0, n_boot, 1000):
            stop = min(n_boot, start + 1000)
            idx = rng.integers(0, k, size=(stop - start, k))
            means[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=FOLDER:TAG (repeat for each model)")
    ap.add_argument("--reference", required=True, help="NAME of the model the others are compared with")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    models = {}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        folder, tag = rest.rsplit(":", 1)
        models[name] = load_model(folder, tag)
    if args.reference not in models:
        raise SystemExit(f"--reference {args.reference} is not one of {list(models)}")

    # ---------------- summary table
    rows = []
    for name, df in models.items():
        for ds in DATASETS:
            d = df[df.dataset == ds]
            if len(d):
                rows.append(dict(model=name, dataset=ds, images=len(d), psnr=d.psnr.mean(), ssim=d.ssim.mean(),
                                 median_seconds=d.seconds.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "summary_table.csv"), index=False)

    # ---------------- paired differences with bootstrap intervals
    ref = models[args.reference]
    drows = []
    for name, df in models.items():
        if name == args.reference:
            continue
        for ds in DATASETS:
            a = ref[ref.dataset == ds].set_index("file")
            b = df[df.dataset == ds].set_index("file")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for metric in ("psnr", "ssim"):
                diffs = (b.loc[common, metric] - a.loc[common, metric]).to_numpy(dtype=float)
                clusters = np.array([cluster_key(ds, f) for f in common])
                lo_i, hi_i = bootstrap_ci(diffs, None, args.n_boot)
                lo_c, hi_c = bootstrap_ci(diffs, clusters, args.n_boot)
                drows.append(dict(model=name, vs=args.reference, dataset=ds, metric=metric, images=len(common),
                                  clusters=len(set(clusters)), mean_diff=diffs.mean(),
                                  ci_image_low=lo_i, ci_image_high=hi_i, ci_cluster_low=lo_c, ci_cluster_high=hi_c,
                                  better_fraction=float((diffs > 0).mean())))
    diff = pd.DataFrame(drows)
    diff.to_csv(os.path.join(args.out, "paired_differences.csv"), index=False)

    # ---------------- print / save markdown
    lines = ["## Mean scores per dataset", "", "| model | dataset | images | PSNR (dB) | SSIM | median s/image |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['dataset']} | {r['images']} | {r['psnr']:.3f} | {r['ssim']:.4f} | {r['median_seconds']:.2f} |")
    lines += ["", f"## PSNR difference vs {args.reference} (paired, 95% bootstrap interval)", "",
              "| model | dataset | mean diff (dB) | interval per image | interval per sequence/scene | share of images better |",
              "|---|---|---|---|---|---|"]
    for _, r in diff[diff.metric == "psnr"].iterrows():
        lines.append(f"| {r['model']} | {r['dataset']} | {r['mean_diff']:+.4f} | [{r['ci_image_low']:+.4f}, {r['ci_image_high']:+.4f}] "
                     f"| [{r['ci_cluster_low']:+.4f}, {r['ci_cluster_high']:+.4f}] ({r['clusters']} clusters) | {100 * r['better_fraction']:.1f}% |")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "results_tables.md"), "w") as f:
        f.write(text + "\n")

    # ---------------- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        psnr = diff[diff.metric == "psnr"]
        names = list(psnr.model.unique())
        fig, axes = plt.subplots(1, len(DATASETS), figsize=(3.2 * len(DATASETS), 3.4), sharey=False)
        for ax, ds in zip(np.atleast_1d(axes), DATASETS):
            d = psnr[psnr.dataset == ds].set_index("model").reindex(names)
            y = d.mean_diff.to_numpy()
            err = np.vstack([y - d.ci_cluster_low.to_numpy(), d.ci_cluster_high.to_numpy() - y])
            ax.bar(range(len(names)), y, yerr=err, capsize=4, color="#4472c4")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=20)
            ax.set_title(ds)
        np.atleast_1d(axes)[0].set_ylabel(f"PSNR difference vs {args.reference} (dB)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "delta_psnr.png"), dpi=200)
        print(f"\nsaved {os.path.join(args.out, 'delta_psnr.png')}")
    except ImportError:
        print("matplotlib not installed - skipped the figure (pip install matplotlib)")
    print(f"saved tables to {args.out}")


if __name__ == "__main__":
    main()
