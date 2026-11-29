# Cognitive Impairment Risk from Polysomnography

An independent machine-learning project developed in connection with the **George B. Moody PhysioNet Challenge 2026**. It explores prediction of future cognitive-impairment risk from polysomnography (PSG) recordings and demographic information.

The official 2026 Challenge phase has concluded. This repository presents the project implementation and does not imply endorsement by the Challenge organizers.

## Project overview

The pipeline extracts features from demographic information, sleep stages, respiratory events, arousals, limb movements, EEG spectra, and ECG/heart-rate variability. It trains a five-model LightGBM ensemble and provides command-line training and inference entry points.

The model uses 117 base features, missingness indicators, robust feature clipping/scaling, and log transforms for selected signal-power features. Training also calculates leave-one-site-out and stratified cross-validation diagnostics. No performance numbers are claimed here; results should only be reported with the relevant dataset, evaluation method, and reproducible evidence.

## Repository contents

| Path | Purpose |
| --- | --- |
| `team_code.py` | Feature pipeline, model training, model loading, and prediction logic |
| `src/features/` | Feature extractors for the input modalities |
| `train_model.py` | Command-line training entry point |
| `run_model.py` | Command-line inference entry point |
| `evaluate_model.py` | Local evaluation utility |
| `helper_code.py` | Data loading and Challenge utility functions |
| `channel_table.csv` | Channel-name mapping used during feature extraction |
| `requirements.txt` | Python dependency versions |
| `Dockerfile` | Container build configuration |
| `AUTHORS.txt` | Project authors |
| `LICENSE` | License and copyright notices |

## Data

This repository does not include PSG recordings, Challenge datasets, trained model files, or credentials. Obtain data through the relevant official source and follow its access and use terms. The Challenge dataset is associated with the [Human Sleep Project](https://bdsp.io/content/hsp/); see the [Challenge website](https://moody-challenge.physionet.org/2026/) for project-specific information.

The training and inference commands expect data in the Challenge format, including a `demographics.csv` file and the associated physiological-data and annotation directories. Do not commit any data, credentials, or locally generated model artifacts.

## Setup

The Docker image uses Python 3.10. To install dependencies in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
```

## Train

Use a training dataset that you are authorized to access:

```bash
python train_model.py -d /path/to/training_set -m ./model -v
```

Training saves the model and a training report in the model directory.

## Run inference

After training, run predictions against a dataset in the expected Challenge format:

```bash
python run_model.py \
  -d /path/to/data \
  -m ./model \
  -o ./outputs \
  -v
```

The inference entry point writes a demographics table with prediction fields to the output directory.

## Docker

Build the image from the repository root and check that the model code imports:

```bash
docker build -t physionet2026-entry .
docker run --rm physionet2026-entry \
  python -c "import team_code; print('container ok')"
```

The Dockerfile copies the repository into the image. Keep local datasets, credentials, and generated artifacts out of the build context before building.

## Attribution and licensing

This project was developed using the [official PhysioNet Challenge 2026 Python example](https://github.com/physionetchallenges/python-example-2026) as a starting point. `helper_code.py`, `train_model.py`, `run_model.py`, and `evaluate_model.py` contain modifications to Challenge example code. The upstream example is licensed under the BSD 3-Clause License and credits **George B. Moody PhysioNet Challenges**; its copyright notice and license terms are preserved in [`LICENSE`](LICENSE). This attribution does not imply endorsement by the Challenge organizers.

Project authors are listed in [`AUTHORS.txt`](AUTHORS.txt). The license file also identifies the project copyright holder. Review both authorship and licensing before redistributing this code or incorporating further third-party material.

## References

- [George B. Moody PhysioNet Challenge 2026](https://moody-challenge.physionet.org/2026/)
- [Challenge submission instructions](https://moody-challenge.physionet.org/2026/submissions/)
- [Official Python example](https://github.com/physionetchallenges/python-example-2026)
- [Human Sleep Project](https://bdsp.io/content/hsp/)
