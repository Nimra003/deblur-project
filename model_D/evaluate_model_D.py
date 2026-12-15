"""
evaluate_model_D.py

Full evaluation of trained Model D:
Frequency-Conditioned MDTA (FC-MDTA)

Evaluates:
    GoPro
    HIDE
    RealBlur_R
    RealBlur_J

Metrics:
    PSNR
    SSIM
    Inference time
    Peak GPU memory

Outputs:
    Model_D_Evaluation/
        summary.json
        summary.csv
        per_image_results.csv
        sample_predictions/
"""

import os
import sys
import csv
import json
import time
import math
import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

RESTORMER_ROOT = (
    "/kaggle/input/notebooks/nimrahashmi22/"
    "01-setup/Restormer"
)

OFFICIAL_WEIGHTS = os.path.join(
    RESTORMER_ROOT,
    "Motion_Deblurring",
    "pretrained_models",
    "motion_deblurring.pth"
)

DATASET_ROOT = os.path.join(
    RESTORMER_ROOT,
    "Motion_Deblurring",
    "Datasets",
    "test"
)

MODEL_D_WEIGHTS = (
    "/kaggle/working/Model_D_Round1_5000/final_weights.pth"
)

# This file must be in the same folder as this script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FREQ_MODULE_PATH = os.path.join(SCRIPT_DIR, "freq_modules.py")

OUTPUT_DIR = "/kaggle/working/Model_D_Evaluation"
SAMPLE_DIR = os.path.join(OUTPUT_DIR, "sample_predictions")

DATASETS = [
    "GoPro",
    "HIDE",
    "RealBlur_R",
    "RealBlur_J"
]

LEVELS = ("dec2", "dec1")

USE_AMP = True
MAX_SAMPLES_TO_SAVE = 8

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


# ---------------------------------------------------------
# 2. ENVIRONMENT
# ---------------------------------------------------------

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

print("=" * 65)
print("MODEL D: FREQUENCY-CONDITIONED MDTA EVALUATION")
print("=" * 65)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(device))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(device).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )

print("PyTorch:", torch.__version__)


# ---------------------------------------------------------
# 3. IMPORT FREQUENCY MODULE
# ---------------------------------------------------------

if not os.path.exists(FREQ_MODULE_PATH):
    raise FileNotFoundError(
        f"Frequency module not found: {FREQ_MODULE_PATH}\n"
        "Place freq_modules.py beside evaluate_model_D.py."
    )

spec = importlib.util.spec_from_file_location(
    "freq_modules",
    FREQ_MODULE_PATH
)

FM = importlib.util.module_from_spec(spec)
sys.modules["freq_modules"] = FM
spec.loader.exec_module(FM)


# ---------------------------------------------------------
# 4. LOAD OFFICIAL RESTORMER ARCHITECTURE
# ---------------------------------------------------------

def load_arch_class(repo):

    arch_path = os.path.join(
        repo,
        "basicsr",
        "models",
        "archs",
        "restormer_arch.py"
    )

    if not os.path.exists(arch_path):
        raise FileNotFoundError(
            f"Restormer architecture not found: {arch_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "restormer_arch",
        arch_path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.Restormer


RESTORMER_PARAMS = dict(
    inp_channels=3,
    out_channels=3,
    dim=48,
    num_blocks=[4, 6, 6, 8],
    num_refinement_blocks=4,
    heads=[1, 2, 4, 8],
    ffn_expansion_factor=2.66,
    bias=False,
    LayerNorm_type="WithBias",
    dual_pixel_task=False,
)


# ---------------------------------------------------------
# 5. BUILD MODEL D AND LOAD CHECKPOINT
# ---------------------------------------------------------

def load_model():

    print("\nLoading official Restormer architecture...")

    Restormer = load_arch_class(RESTORMER_ROOT)

    if not os.path.exists(OFFICIAL_WEIGHTS):
        raise FileNotFoundError(
            f"Official checkpoint not found: {OFFICIAL_WEIGHTS}"
        )

    if not os.path.exists(MODEL_D_WEIGHTS):
        raise FileNotFoundError(
            f"Model D checkpoint not found: {MODEL_D_WEIGHTS}"
        )

    print("Building Model D...")
    print("Modified levels:", LEVELS)

    model = FM.build_variant(
        variant="D",
        arch_cls=Restormer,
        arch_params=RESTORMER_PARAMS,
        weights=OFFICIAL_WEIGHTS,
        levels=LEVELS,
        resume=MODEL_D_WEIGHTS
    )

    model = model.to(device)
    model.eval()

    print("Model D loaded successfully.")
    print("Total parameters:", f"{FM.count_params(model):,}")

    return model


# ---------------------------------------------------------
# 6. IMAGE UTILITIES
# ---------------------------------------------------------

def read_rgb(path):

    return np.array(
        Image.open(path).convert("RGB")
    )


def image_to_tensor(image):

    return (
        torch.from_numpy(
            np.ascontiguousarray(image)
        )
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
    )


def save_prediction(image, path):

    image = np.clip(image, 0, 255).round().astype(np.uint8)

    Image.fromarray(image).save(path)


# ---------------------------------------------------------
# 7. PSNR AND SSIM
# ---------------------------------------------------------

def calculate_psnr(pred, target):

    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    mse = np.mean((pred - target) ** 2)

    if mse == 0:
        return 100.0

    return 10.0 * math.log10((255.0 ** 2) / mse)


def calculate_ssim(pred, target):

    return structural_similarity(
        target,
        pred,
        data_range=255,
        channel_axis=2
    )


# ---------------------------------------------------------
# 8. FIND BLUR/SHARP IMAGE PAIRS
# ---------------------------------------------------------

def find_image_pairs(dataset_path):

    """
    Finds sibling blur/ and sharp/ directories.
    Supports both flat folders and nested sequences.
    """

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    pairs = []

    for current, dirs, files in os.walk(dataset_path):

        if os.path.basename(current).lower() != "blur":
            continue

        sharp_dir = os.path.join(
            os.path.dirname(current),
            "sharp"
        )

        if not os.path.isdir(sharp_dir):
            continue

        for filename in sorted(os.listdir(current)):

            if not filename.lower().endswith(IMG_EXTS):
                continue

            blur_path = os.path.join(current, filename)
            sharp_path = os.path.join(sharp_dir, filename)

            if os.path.isfile(sharp_path):
                pairs.append((blur_path, sharp_path))

    # Avoid duplicate pairs if directories were encountered more than once.
    unique = {}
    for blur_path, sharp_path in pairs:
        unique[os.path.abspath(blur_path)] = (
            blur_path,
            sharp_path
        )

    pairs = list(unique.values())

    return sorted(pairs, key=lambda pair: pair[0])


# ---------------------------------------------------------
# 9. MODEL INFERENCE
# ---------------------------------------------------------

@torch.inference_mode()
def run_inference(model, input_tensor):

    input_tensor = input_tensor.to(
        device,
        non_blocking=True
    )

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=USE_AMP and device.type == "cuda"
    ):

        output = model(input_tensor)

    return output.float().clamp(0, 1)


# ---------------------------------------------------------
# 10. EVALUATE ONE DATASET
# ---------------------------------------------------------

def evaluate_dataset(model, dataset_name):

    dataset_path = os.path.join(
        DATASET_ROOT,
        dataset_name
    )

    pairs = find_image_pairs(dataset_path)

    if not pairs:
        raise RuntimeError(
            f"No blur/sharp pairs found for {dataset_name}.\n"
            f"Checked: {dataset_path}"
        )

    print("\n" + "=" * 65)
    print("Evaluating:", dataset_name)
    print("Images found:", len(pairs))
    print("=" * 65)

    psnr_values = []
    ssim_values = []
    inference_times = []

    dataset_sample_dir = os.path.join(
        SAMPLE_DIR,
        dataset_name
    )

    os.makedirs(dataset_sample_dir, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for index, (blur_path, sharp_path) in enumerate(pairs):

        blur = read_rgb(blur_path)
        sharp = read_rgb(sharp_path)

        if blur.shape != sharp.shape:
            raise ValueError(
                f"Image dimensions differ:\n"
                f"{blur_path}: {blur.shape}\n"
                f"{sharp_path}: {sharp.shape}"
            )

        input_tensor = image_to_tensor(blur)

        # Warm-up on the first image; exclude it from timing.
        if index == 0:
            _ = run_inference(model, input_tensor)

            if device.type == "cuda":
                torch.cuda.synchronize(device)

        # Measure model inference time.
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        prediction = run_inference(
            model,
            input_tensor
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start_time

        inference_times.append(elapsed)

        # Convert output to uint8 RGB.
        prediction = (
            prediction.squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        prediction = np.clip(
            prediction * 255.0,
            0,
            255
        ).round().astype(np.uint8)

        # Calculate metrics.
        psnr = calculate_psnr(
            prediction,
            sharp
        )

        ssim = calculate_ssim(
            prediction,
            sharp
        )

        psnr_values.append(psnr)
        ssim_values.append(ssim)

        # Save a few example predictions.
        if index < MAX_SAMPLES_TO_SAVE:

            filename = os.path.basename(blur_path)

            save_prediction(
                prediction,
                os.path.join(
                    dataset_sample_dir,
                    filename
                )
            )

        if (index + 1) % 100 == 0 or index + 1 == len(pairs):

            print(
                f"{index + 1}/{len(pairs)} | "
                f"PSNR: {np.mean(psnr_values):.4f} | "
                f"SSIM: {np.mean(ssim_values):.4f} | "
                f"Time: {np.mean(inference_times):.3f}s"
            )

    peak_memory = 0.0

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

    result = {
        "dataset": dataset_name,
        "images_evaluated": len(pairs),
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "median_inference_seconds": float(
            np.median(inference_times)
        ),
        "mean_inference_seconds": float(
            np.mean(inference_times)
        ),
        "total_inference_seconds": float(
            np.sum(inference_times)
        ),
        "peak_gpu_memory_gb": float(peak_memory)
    }

    print("\nCompleted:", dataset_name)
    print(f"PSNR: {result['psnr']:.4f} dB")
    print(f"SSIM: {result['ssim']:.4f}")
    print(
        "Median inference time:",
        f"{result['median_inference_seconds']:.3f} sec/image"
    )
    print(
        "Peak GPU memory:",
        f"{peak_memory:.3f} GB"
    )

    return result


# ---------------------------------------------------------
# 11. MAIN EVALUATION
# ---------------------------------------------------------

def main():

    print("\nChecking required files...")

    for path in [
        RESTORMER_ROOT,
        OFFICIAL_WEIGHTS,
        MODEL_D_WEIGHTS,
        DATASET_ROOT
    ]:

        if not os.path.exists(path):
            raise FileNotFoundError(path)

    model = load_model()

    summary = {}
    all_results = []

    for dataset_name in DATASETS:

        result = evaluate_dataset(
            model,
            dataset_name
        )

        summary[dataset_name] = result
        all_results.append(result)

        # Save progress after each dataset.
        with open(
            os.path.join(OUTPUT_DIR, "summary.json"),
            "w"
        ) as f:

            json.dump(summary, f, indent=4)

    # -----------------------------------------------------
    # SAVE SUMMARY CSV
    # -----------------------------------------------------

    summary_csv = os.path.join(
        OUTPUT_DIR,
        "summary.csv"
    )

    with open(summary_csv, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    print("\n\n")
    print("=" * 75)
    print("MODEL D FINAL EVALUATION RESULTS")
    print("=" * 75)

    print(
        f"{'Dataset':<15}"
        f"{'Images':>10}"
        f"{'PSNR':>12}"
        f"{'SSIM':>12}"
        f"{'Time(s)':>12}"
        f"{'Memory(GB)':>14}"
    )

    print("-" * 75)

    for name, result in summary.items():

        print(
            f"{name:<15}"
            f"{result['images_evaluated']:>10}"
            f"{result['psnr']:>12.4f}"
            f"{result['ssim']:>12.4f}"
            f"{result['median_inference_seconds']:>12.3f}"
            f"{result['peak_gpu_memory_gb']:>14.3f}"
        )

    print("=" * 75)

    print("\nEvaluation completed successfully.")

    print("Results saved in:", OUTPUT_DIR)
    print("Summary JSON:", os.path.join(OUTPUT_DIR, "summary.json"))
    print("Summary CSV:", summary_csv)
    print("Sample predictions:", SAMPLE_DIR)


if __name__ == "__main__":
    main()
