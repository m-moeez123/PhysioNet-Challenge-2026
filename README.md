# PhysioNet 2026 Challenge - Cognitive Impairment from PSG

This repository is a Challenge-style Python entry for the George B. Moody PhysioNet Challenge 2026.

Official pages:
- Challenge overview and rules: https://physionetchallenges.org/2026/
- Submission instructions: https://physionetchallenges.org/2026/submissions/
- Python example code: https://github.com/physionetchallenges/python-example-2026
- Official evaluation code: https://github.com/physionetchallenges/evaluation-2026

## Objective

Given PSG recordings and demographics, predict future cognitive impairment risk.
The core ranking metric is AUROC between defined positive and negative groups, and local development can also monitor the Challenge utility metric (TPR at 5% capacity).

## What This Repo Produces

- Training output: `model/model.sav` and `model/training_report.json`
- Inference output: `outputs/demographics.csv`

Important:
- `train_model.py` does not create prediction CSV files.
- Prediction CSV files are created by `run_model.py`.

## Project Files (Root)

- `team_code.py`: main training + inference logic (edit this)
- `train_model.py`: official entry-point wrapper (do not edit)
- `run_model.py`: official entry-point wrapper (do not edit)
- `helper_code.py`: official helper code (do not edit)
- `evaluate_local.py`: local metric helper for development
- `Dockerfile`: submission container build recipe
- `requirements.txt`: pinned dependencies for reproducibility
- `SUBMISSION_CHECKLIST.md`: operational pre-submission checks

## Quick Start

1. Install dependencies:

```bash
cd /home3/mmoeez/physionet2026
pip install -r requirements.txt
```

2. Download Challenge data (Kaggle API):

```bash
python download_data.py
```

3. Train model:

```bash
python train_model.py -d data/physionet2026/training_set -m ./model -v
```

4. Generate predictions:

```bash
python run_model.py -d data/physionet2026/training_set -m ./model -o ./outputs -v
```

5. Local evaluation on labeled data:

```bash
python evaluate_local.py \
    -d data/physionet2026/training_set/demographics.csv \
    -o outputs/demographics.csv \
    -s outputs/local_scores.txt
```

For official scoring, use the evaluation-2026 repository.

## Modeling Notes

- 84-feature multimodal pipeline (demographics, sleep architecture, respiratory, arousal, limb movement, EEG spectral, ECG/HRV).
- LightGBM with missing-value support.
- Missingness-indicator feature augmentation (explicit flags for NaN inputs).
- Small LightGBM seed ensemble for more stable site-robust probabilities.
- Feature stabilization before modeling: robust clipping + log transform for power features to reduce site/device amplitude shift.
- Site-grouped cross-validation summary saved in `model/training_report.json`.
- Session-aware label mapping in training to avoid patient/session misalignment.

Local `evaluate_local.py` now reports AUROC, AUPRC, Brier score, F1@0.5, and TPR@5% capacity.

## Challenge Compliance Notes

- Keep `train_model.py`, `run_model.py`, and `helper_code.py` compatible with official templates.
- Keep required files at repository root.
- Ensure Docker builds and runs locally before submission.
- Keep runtime practical for Challenge constraints (training time budget and inference time budget).

## Docker Smoke Test

```bash
docker build -t physionet2026-entry .
docker run -it --rm \
    -v "$PWD/data/physionet2026/training_set:/challenge/training_set" \
    -v "$PWD/model:/challenge/model" \
    -v "$PWD/outputs:/challenge/outputs" \
    physionet2026-entry \
    bash -lc "python train_model.py -d training_set -m model -v && python run_model.py -d training_set -m model -o outputs -v"
```

## Submission Runbook (Copy/Paste)

Official references:
- Submission instructions: https://physionetchallenges.org/2026/submissions/
- FAQ (submission + compute constraints): https://physionetchallenges.org/2026/faq/
- Submission form: https://forms.gle/2fqLf5UU1oDNzNES9

### 1) Final local checks in `physionet2026` environment

```bash
cd /home3/mmoeez/physionet2026
conda activate physionet2026

# Optional: refresh model and outputs locally.
python train_model.py -d data/physionet2026/training_set -m model -v
python run_model.py -d data/physionet2026/training_set -m model -o outputs -v
python evaluate_local.py -d data/physionet2026/training_set/demographics.csv -o outputs/demographics.csv -s outputs/local_scores.txt
```

### 2) Docker build and smoke test

If your host uses SELinux/Podman-compatible Docker, include `--security-opt label=disable`.

```bash
cd /home3/mmoeez/physionet2026

# Build image
docker build --security-opt label=disable -t physionet2026-entry .

# Quick runtime dependency smoke test
docker run --rm --security-opt label=disable physionet2026-entry \
    python -c "import numpy, pandas, scipy, sklearn, lightgbm, edfio; print('container ok')"
```

### 3) Repository hygiene before push

```bash
cd /home3/mmoeez/physionet2026

# Ensure required root files exist.
ls Dockerfile requirements.txt AUTHORS.txt LICENSE.txt LICENSE README.md team_code.py train_model.py run_model.py helper_code.py

# Ensure data and outputs are not tracked (requires git repo).
git status
```

### 4) Push private repository and submit

1. Create a private GitHub/GitLab repo.
2. Push this project with code at repository root on `main` or `master`.
3. Share repository access with `physionetchallengeshelper`.
4. Submit repository URL via: https://forms.gle/2fqLf5UU1oDNzNES9

Important reminders from official instructions:
- Keep `train_model.py`, `run_model.py`, and `helper_code.py` compatible with official examples.
- Keep model artifacts in `model/` and do not rely on writing into the data folder.
- No network access is available at challenge runtime; all required runtime assets must be in the image/repo/model folder.
