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

- Training output: `model/` (contains trained model artifacts)
- Inference output: Updated `demographics.csv` with predictions in the output folder.

Important:
- `train_model.py` does not create prediction CSV files.
- Prediction CSV files are created by `run_model.py`.

## Project Files (Root)

- `team_code.py`: main training + inference logic.
- `train_model.py`: official entry-point wrapper (do not edit).
- `run_model.py`: official entry-point wrapper (do not edit).
- `helper_code.py`: official helper code (do not edit).
- `Dockerfile`: submission container build recipe.
- `requirements.txt`: pinned dependencies for reproducibility.
- `AUTHORS.txt`: list of authors.
- `LICENSE.txt`: license for the code.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train model:

```bash
python train_model.py -d path/to/data -m path/to/model -v
```

3. Generate predictions:

```bash
python run_model.py -d path/to/data -m path/to/model -o path/to/output -v
```

## Modeling Notes

- Multimodal pipeline (demographics, sleep architecture, respiratory, arousal, limb movement, EEG spectral, ECG/HRV).
- LightGBM with missing-value support.
- Missingness-indicator feature augmentation (explicit flags for NaN inputs).
- Feature stabilization before modeling: robust clipping + log transform for power features to reduce site/device amplitude shift.
- Session-aware label mapping in training to avoid patient/session misalignment.

## Challenge Compliance Notes

- Keep `train_model.py`, `run_model.py`, and `helper_code.py` exact copies of official templates.
- Keep required files at repository root.
- Ensure Docker builds and runs before submission.
- Keep runtime practical for Challenge constraints.

## Docker Testing

```bash
docker build -t physionet2026-entry .

# Runtime dependency check
docker run --rm physionet2026-entry python -c "import team_code; print('container ok')"
```

## Submission Instructions

1. Create a private GitHub or GitLab repository.
2. Push this project to the `main` or `master` branch.
3. Share repository access with the `physionetchallengeshelper` user.
4. Submit the repository URL via the official submission form.
