#!/usr/bin/env python
"""
download_data.py
================
Downloads the PhysioNet 2026 Challenge dataset using the Kaggle CLI,
with FULL RESUME SUPPORT so a network timeout doesn't restart from scratch.

WHAT CHANGED vs the original script:
  - Replaced `kagglehub` (no resume) with `kaggle datasets download` (resumes).
  - The Kaggle CLI uses HTTP Range requests internally → safe to kill/restart.
  - After download, unzips straight into data/ using Python's zipfile module.

Usage:
    # Activate your environment first
    conda activate physionet2026

    # Option A: foreground (see live progress)
    python download_data.py

    # Option B: background with resume-safe logging
    nohup python download_data.py >> download.log 2>&1 &

    # If it times out again, just re-run the SAME command.
    # It will skip already-downloaded chunks and continue.

Requirements:
    pip install kaggle          (already installed in physionet2026 env)
    ~/.kaggle/kaggle.json       (your Kaggle API credentials)
"""

import os
import sys
import subprocess
import zipfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "physionet/physionetchallenge2026data"

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR     = PROJECT_ROOT / "data"
DOWNLOAD_DIR = DATA_DIR / "_downloads"    # Temporary zip location
FINAL_DIR    = DATA_DIR / "physionet2026" # Where unzipped data lives

# Max retries if the command itself fails (network blip, not a timeout)
MAX_RETRIES = 20
RETRY_WAIT_SEC = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_kaggle_bin() -> str:
    """Finds the kaggle executable in the current Python env."""
    # Try same-env first (most reliable)
    bin_dir = Path(sys.executable).parent
    for name in ["kaggle", "kaggle.exe"]:
        candidate = bin_dir / name
        if candidate.exists():
            return str(candidate)
    # Fallback: PATH
    import shutil
    found = shutil.which("kaggle")
    if found:
        return found
    raise RuntimeError(
        "kaggle CLI not found. Install it: pip install kaggle\n"
        "Then put your API key at ~/.kaggle/kaggle.json"
    )


def check_kaggle_credentials():
    """Verifies ~/.kaggle/kaggle.json exists and is readable."""
    creds = Path.home() / ".kaggle" / "kaggle.json"
    if not creds.exists():
        print("ERROR: Kaggle credentials not found at ~/.kaggle/kaggle.json")
        print("       1. Go to https://www.kaggle.com → Account → API → Create New Token")
        print("       2. Place the downloaded kaggle.json at ~/.kaggle/kaggle.json")
        print("       3. chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)
    os.chmod(creds, 0o600)
    print(f"✓ Kaggle credentials found: {creds}")


def find_zip_file(download_dir: Path) -> Path | None:
    """Finds the .zip file in the download directory."""
    zips = list(download_dir.glob("*.zip"))
    return zips[0] if zips else None


def check_already_unzipped() -> bool:
    """Returns True if the data was already fully unzipped."""
    if not FINAL_DIR.exists():
        return False
    # Quick sanity check: training_set should exist
    training = FINAL_DIR / "training_set"
    if training.exists():
        n = len(list(training.rglob("*.edf")))
        if n > 0:
            print(f"✓ Data already unzipped: {FINAL_DIR} ({n} EDF files in training_set)")
            return True
    return False


# ---------------------------------------------------------------------------
# Main download function
# ---------------------------------------------------------------------------

def download_dataset():
    print("=" * 65)
    print("PhysioNet 2026 Challenge – Resumable Data Download")
    print("=" * 65)
    print(f"\nDataset     : {KAGGLE_DATASET}")
    print(f"Download dir: {DOWNLOAD_DIR}")
    print(f"Final dir   : {FINAL_DIR}\n")

    # Skip if already done
    if check_already_unzipped():
        make_symlink_and_print_usage()
        return

    check_kaggle_credentials()
    kaggle_bin = get_kaggle_bin()
    print(f"✓ kaggle CLI : {kaggle_bin}\n")

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 1: Download with retry loop
    # -----------------------------------------------------------------------
    # `kaggle datasets download` automatically resumes partial downloads.
    # -p = save path, --unzip is NOT used (we unzip manually for control).
    cmd = [
        kaggle_bin, "datasets", "download",
        KAGGLE_DATASET,
        "-p", str(DOWNLOAD_DIR),
        # Do NOT pass --unzip here; we handle it ourselves with progress feedback
    ]

    print("Starting download (will resume automatically on timeout)...")
    print(f"Command: {' '.join(cmd)}\n")

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"[Attempt {attempt}/{MAX_RETRIES}] {time.strftime('%H:%M:%S')}")
        result = subprocess.run(cmd, check=False)

        if result.returncode == 0:
            print("\n✓ Download completed successfully!")
            break

        # Check if zip is partially there (network timeout, not an auth error)
        zip_file = find_zip_file(DOWNLOAD_DIR)
        if zip_file:
            size_gb = zip_file.stat().st_size / 1e9
            print(f"  Partial download: {zip_file.name} ({size_gb:.2f} GB so far)")
            print(f"  Waiting {RETRY_WAIT_SEC}s then retrying...")
            time.sleep(RETRY_WAIT_SEC)
        else:
            print("  No partial file found. Check your credentials and dataset slug.")
            sys.exit(1)

        if attempt == MAX_RETRIES:
            print("Max retries reached. Run this script again to continue.")
            sys.exit(1)

    # -----------------------------------------------------------------------
    # Step 2: Unzip
    # -----------------------------------------------------------------------
    zip_file = find_zip_file(DOWNLOAD_DIR)
    if zip_file is None:
        print("ERROR: Download completed but no zip file found in", DOWNLOAD_DIR)
        sys.exit(1)

    zip_size_gb = zip_file.stat().st_size / 1e9
    print(f"\nUnzipping {zip_file.name} ({zip_size_gb:.1f} GB)...")
    print(f"  Destination: {FINAL_DIR}")
    print("  (This may take 10–30 minutes for a large archive)\n")

    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_file, 'r') as zf:
        members = zf.namelist()
        total = len(members)
        for i, member in enumerate(members, 1):
            zf.extract(member, FINAL_DIR)
            if i % 500 == 0 or i == total:
                print(f"  Extracted {i}/{total} files...", flush=True)

    print("\n✓ Unzip complete!")

    # -----------------------------------------------------------------------
    # Step 3: Clean up the zip (optional — comment out to keep it)
    # -----------------------------------------------------------------------
    print(f"\nCleaning up zip file ({zip_size_gb:.1f} GB)...")
    zip_file.unlink()
    print("✓ Zip deleted.")

    make_symlink_and_print_usage()


def make_symlink_and_print_usage():
    """Creates the convenience symlink and prints usage instructions."""
    # Symlink: data/physionet2026 → data/physionet2026 (already is the dir)
    print(f"\n{'='*65}")
    print("✓ Data is ready!")
    print(f"{'='*65}")
    print(f"\nData location: {FINAL_DIR}")
    print("\nContents:")
    for item in sorted(FINAL_DIR.iterdir()):
        kind = "DIR " if item.is_dir() else "FILE"
        print(f"  [{kind}] {item.name}")
    print("\nNext steps:")
    print(f"  python train_model.py -d {FINAL_DIR}/training_set -m ./model -v")
    print(f"  python run_model.py   -d {FINAL_DIR}/training_set -m ./model -o ./outputs -v")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    download_dataset()
