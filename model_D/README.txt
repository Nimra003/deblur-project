MODEL D SAFE PATCH

Files:
- freq_modules.py: A/B/C retained; adds D (Frequency-Conditioned MDTA).
- train.py: A/B/C/D training script; defaults to D.
- test_model_d.py: equivalence, gradient and state-dict-name tests.

IMPORTANT:
1. This is a separate safe copy. Do NOT overwrite your existing project files.
2. Put these three .py files together in a new folder, e.g. src_model_D_test.
3. Run test_model_d.py first with the path to your official Restormer repository.
4. Only start training if all tests pass.
5. Use a NEW output folder for D; do not point it at A/B/C checkpoints.

Example test:
python test_model_d.py --repo /kaggle/input/.../Restormer

Example Kaggle training command (adjust paths to your existing Kaggle paths):
python train.py --variant D --repo /path/to/Restormer --weights /path/to/motion_deblurring.pth --train_dir /path/to/GoPro/train --out_dir /kaggle/working/model_D --iters 5000 --patch 128 --batch 4 --lr 2e-5 --lr_new_mult 10 --min_lr 1e-6 --warmup 100 --wd 1e-4 --clip 0.01 --amp --seed 2026

The code initializes D's frequency strength to zero. Thus, before training, D
should produce the same output as the original Restormer. This is an intended
initialization property, not evidence that training will improve PSNR.
