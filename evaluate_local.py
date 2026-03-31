#!/usr/bin/env python
"""
Local evaluation helper for PhysioNet 2026 Challenge development.

This script is for local benchmarking on labeled data only.
For official scoring, use the Challenge evaluation repository.
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score

from helper_code import HEADERS, compute_auc, compute_challenge_score


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate local predictions on labeled data.")
    parser.add_argument("-d", "--demographics", type=str, required=True,
                        help="Path to labeled demographics.csv")
    parser.add_argument("-o", "--outputs", type=str, required=True,
                        help="Path to output demographics.csv with model predictions")
    parser.add_argument("-s", "--scores", type=str, default=None,
                        help="Optional output text file for metrics")
    return parser.parse_args()


def _to_binary_label(value):
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes"):
            return 1
        if v in ("false", "0", "no"):
            return 0
        return None
    if pd.isna(value):
        return None
    return int(bool(value))


def _resolve_input_path(path: str, candidates: list[str]) -> str:
    """Resolve a path directly or via common fallback locations."""
    if os.path.isfile(path):
        return path
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return path


def main():
    args = parse_args()

    args.demographics = _resolve_input_path(
        args.demographics,
        [
            "data/physionet2026/training_set/demographics.csv",
            "data/physionet2026/validation_set/demographics.csv",
            "data/physionet2026/test_set/demographics.csv",
        ],
    )
    args.outputs = _resolve_input_path(
        args.outputs,
        [
            "outputs/demographics.csv",
        ],
    )

    if not os.path.isfile(args.demographics):
        raise FileNotFoundError(
            "Could not find demographics file: "
            f"{args.demographics}\n"
            "Example: -d data/physionet2026/training_set/demographics.csv"
        )

    if not os.path.isfile(args.outputs):
        raise FileNotFoundError(
            "Could not find outputs file: "
            f"{args.outputs}\n"
            "Example: -o outputs/demographics.csv"
        )

    labels_df = pd.read_csv(args.demographics)
    outputs_df = pd.read_csv(args.outputs)

    id_col = HEADERS["bids_folder"]
    y_col = HEADERS["label"]
    p_col = HEADERS["prediction_prob"]

    if y_col not in labels_df.columns:
        raise ValueError(f"Missing label column in demographics file: {y_col}")
    if p_col not in outputs_df.columns:
        raise ValueError(f"Missing prediction probability column in outputs file: {p_col}")

    merged = labels_df[[id_col, y_col]].merge(outputs_df[[id_col, p_col]], on=id_col, how="inner")

    y = []
    p = []
    for _, row in merged.iterrows():
        label = _to_binary_label(row[y_col])
        prob = row[p_col]
        if label is None or pd.isna(prob):
            continue
        y.append(label)
        p.append(float(prob))

    if len(y) == 0:
        raise RuntimeError("No overlapping labeled predictions found.")

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if len(np.unique(y)) < 2:
        auroc = float("nan")
        auprc = float("nan")
        brier = float("nan")
        f1 = float("nan")
    else:
        auroc, auprc = compute_auc(y, p)
        brier = float(brier_score_loss(y, p))
        f1 = float(f1_score(y, (p >= 0.5).astype(int), pos_label=1, average="binary"))

    try:
        challenge = compute_challenge_score(y, p, num_permutations=2000, seed=42)
        challenge = float(challenge) if challenge is not None else float("nan")
    except Exception:
        challenge = float("nan")

    lines = [
        f"n_samples: {len(y)}",
        f"n_positive: {int(np.sum(y))}",
        f"n_negative: {int(len(y) - np.sum(y))}",
        f"auroc: {auroc:.6f}" if not math.isnan(auroc) else "auroc: nan",
        f"auprc: {auprc:.6f}" if not math.isnan(auprc) else "auprc: nan",
        f"brier_score: {brier:.6f}" if not math.isnan(brier) else "brier_score: nan",
        f"f1_at_0.5: {f1:.6f}" if not math.isnan(f1) else "f1_at_0.5: nan",
        f"challenge_score_tpr_at_5pct: {challenge:.6f}" if not math.isnan(challenge) else "challenge_score_tpr_at_5pct: nan",
    ]

    text = "\n".join(lines)
    print(text)

    if args.scores:
        os.makedirs(os.path.dirname(os.path.abspath(args.scores)), exist_ok=True)
        with open(args.scores, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
