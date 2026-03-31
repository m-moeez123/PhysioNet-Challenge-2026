# PhysioNet 2026 Submission Checklist

## Required repository structure
- [ ] `team_code.py` exists at repository root.
- [ ] `train_model.py` unchanged from official example.
- [ ] `run_model.py` unchanged from official example.
- [ ] `helper_code.py` unchanged from official example.
- [ ] `requirements.txt` includes all dependencies with versions.
- [ ] `Dockerfile` builds locally.

## Metadata files
- [ ] `AUTHORS.txt` matches Challenge registration and CinC abstract author list.
- [ ] Open-source license file exists (`LICENSE`).
- [ ] `README.md` includes reproducible train and run commands.

## Functional checks
- [ ] `python train_model.py -d <training_set> -m <model_dir> -v` finishes.
- [ ] `python run_model.py -d <training_or_holdout_set> -m <model_dir> -o <output_dir> -v` finishes.
- [ ] Output CSV is generated in output directory.
- [ ] No hardcoded local absolute paths.
- [ ] Code handles missing channels/annotations without crashing.

## Docker checks
- [ ] `docker build -t physionet2026-entry .` succeeds.
- [ ] Container run of train command succeeds on a subset.
- [ ] Container run of run command succeeds on a subset.

## Rules and operations
- [ ] Do not expose Challenge method details publicly during active Challenge.
- [ ] Keep team name and contact email consistent across submissions.
- [ ] Submit early (do not wait for final days).
- [ ] Keep per-submission runtime within limits (72h training / 24h validation run target).

## Current local status (2026-03-31)
- [x] Docker image builds locally with current `Dockerfile`.
- [x] Container starts and imports core runtime dependencies.
- [x] Local train and inference run complete outside container in `physionet2026` env.
- [x] `run_model.py` writes `outputs/demographics.csv`.
- [x] `requirements.txt` pinned to tested versions from `physionet2026` env.
- [x] Private GitHub repository push to `main` completed.
- [ ] Replace placeholder content in `AUTHORS.txt` with official CinC/registration author list.
- [ ] Share repository with `physionetchallengeshelper`, then submit the official form.
