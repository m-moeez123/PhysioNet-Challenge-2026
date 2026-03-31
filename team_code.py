#!/usr/bin/env python
"""
team_code.py
=============
Main entry point for the PhysioNet 2026 Challenge submission.

This is the ONLY file you should edit. It implements three functions:
  1. train_model()  – loads data, extracts features, trains a LightGBM classifier
  2. load_model()   – loads the saved model from disk
  3. run_model()    – runs inference for a single patient

ARCHITECTURE OVERVIEW:
  Data (EDF + CSV)
      │
      ▼
  Feature Pipeline
  ┌──────────────────────────────────────────────┐
  │  Demographics (11)  │  Sleep Stages (14)      │
  │  Apnea Events (12)  │  Arousals (8)           │
  │  Limb Movements (6) │  EEG Spectral (12)      │
  │  ECG/HRV (9)                                  │
  └──────────────────────────────────────────────┘
      │  Total: 84 features per patient  (168 with missingness indicators)
      ▼
  Feature Stabilization (rank-normalize signal features, log-transform powers)
      ▼
  LightGBM Seed Ensemble (5 seeds, heavy regularization)
      ▼
  Binary label + Probability (Cognitive Impairment risk)

KEY DESIGN DECISIONS (Phase 1 improvements):
  1. Heavy regularization: max_depth=3, num_leaves=7, min_child=30, high L1/L2
     - Only 622 training samples across 3 sites; must avoid overfitting
  2. No scale_pos_weight: training data is already balanced (311/311)
  3. Rank-based feature normalization for signal features: inherently site-invariant
  4. Single model (no robust-blend): simpler → less overfitting
  5. Prevalence-adjusted threshold: 0.15 (test prevalence is 5-15%, not 50%)
  6. 5-seed ensemble for stability
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

# Allow imports from the src/ directory
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
SRC_DIR      = os.path.join(SCRIPT_DIR, 'src')
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SRC_DIR)

from helper_code import (
    HEADERS, DEMOGRAPHICS_FILE, PHYSIOLOGICAL_DATA_SUBFOLDER,
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    find_patients, load_signal_data, load_demographics,
    load_rename_rules, standardize_channel_names_rename_only, derive_bipolar_signal,
    compute_auc, compute_challenge_score,
)

# Feature modules (our custom pipeline)
from src.features.demographic_features  import extract_demographic_features
from src.features.sleep_stage_features  import extract_sleep_stage_features
from src.features.apnea_features        import extract_apnea_features
from src.features.arousal_features      import extract_arousal_features
from src.features.limb_movement_features import extract_limb_movement_features
from src.features.eeg_spectral_features import extract_eeg_spectral_features
from src.features.ecg_features          import extract_ecg_features

# Default channel table path (relative to this script)
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, 'channel_table.csv')

# ============================================================
# Feature Dimension Constants (must match extractors exactly!)
# ============================================================
DEMO_DIM   = 11    # demographic_features.py
STAGE_DIM  = 22    # sleep_stage_features.py (+8 in Phase 2)
APNEA_DIM  = 16    # apnea_features.py (+4 in Phase 2)
AROUSAL_DIM = 12   # arousal_features.py (+4 in Phase 2)
LIMB_DIM   = 6     # limb_movement_features.py
EEG_DIM    = 19    # eeg_spectral_features.py (+7 in Phase 2, per channel)
ECG_DIM    = 9     # ecg_features.py
TOTAL_DIM  = DEMO_DIM + STAGE_DIM + APNEA_DIM + AROUSAL_DIM + LIMB_DIM + (EEG_DIM * 2) + ECG_DIM + 3
# = 11 + 22 + 16 + 12 + 6 + 38 + 9 + 3 = 117

# Feature layout indices for domain stabilization.
# Layout (117):
# 0-10 demo, 11-32 stage, 33-48 apnea, 49-60 arousal, 61-66 limb,
# 67-85 EEG1, 86-104 EEG2, 105-113 ECG, 114-116 interactions.
EEG_ABS_POWER_COLS = [67, 68, 69, 70, 71, 86, 87, 88, 89, 90]
# Also including stage-specific absolute powers if they exist
EEG_ABS_POWER_COLS += [79, 81, 83, 98, 100, 102] 

EEG_RATIO_COLS = [77, 78, 96, 97]
ECG_POWER_COLS = [109, 110, 112]
ECG_RATIO_COLS = [111]

# Signal-derived feature indices that need rank normalization for site invariance.
# EEG1(67-85) + EEG2(86-104) + ECG(105-113)
SIGNAL_FEATURE_COLS = list(range(67, 114))

# Prevalence-adjusted decision threshold.
# Training is balanced (50%), but test/validation = 5-15%.
# A lower threshold produces better sensitivity at low prevalence.
DECISION_THRESHOLD = 0.15


def _compute_site_sample_weights(groups: np.ndarray) -> np.ndarray:
    """Inverse-frequency weighting so each site contributes equally."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    weight_map = {g: (1.0 / float(c)) for g, c in zip(uniq, counts)}
    w = np.asarray([weight_map[g] for g in groups], dtype=np.float32)
    # Normalize so average weight is 1.0 (keeps LightGBM losses comparable).
    w_sum = float(np.sum(w))
    if w_sum > 0:
        w *= float(len(w)) / w_sum
    return w


def _build_record_label_map(patient_data_file: str) -> dict:
    """
    Build session-aware labels keyed by (BidsFolder, SessionID).
    """
    df = pd.read_csv(patient_data_file)
    label_col = HEADERS['label']
    key_cols = [HEADERS['bids_folder'], HEADERS['session_id'], label_col]
    sub = df[key_cols].dropna(subset=[label_col]).drop_duplicates()

    label_map = {}
    for _, row in sub.iterrows():
        patient_id = row[HEADERS['bids_folder']]
        session_id = row[HEADERS['session_id']]
        raw = row[label_col]
        if isinstance(raw, str):
            v = raw.strip().lower()
            if v in ('true', '1', 'yes'):
                label = 1
            elif v in ('false', '0', 'no'):
                label = 0
            else:
                continue
        else:
            if pd.isna(raw):
                continue
            label = int(bool(raw))
        label_map[(str(patient_id), str(session_id))] = label
    return label_map


def _get_lightgbm_model(random_state: int = 42):
    """
    Creates a heavily regularized LightGBM classifier.

    Key differences from baseline:
    - No scale_pos_weight (training is already balanced)
    - Much stronger regularization (max_depth=3, num_leaves=7, min_child=30)
    - Higher L1/L2 penalties
    - min_gain_to_split prevents splits on noise
    - Lower learning rate + fewer trees to prevent memorization
    """
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=30,
        subsample=0.7,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_gain_to_split=0.1,
        use_missing=True,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def _augment_with_missing_indicators(X: np.ndarray) -> np.ndarray:
    """
    Augment numeric features with per-feature missingness flags.
    This helps tree models distinguish "true zero" from "missing sensor/annotation".
    """
    missing = np.isnan(X).astype(np.float32)
    return np.concatenate([X, missing], axis=1)


def _fit_feature_transform(X: np.ndarray) -> dict:
    """
    Fit robust clipping bounds and rank-normalization parameters on training data.
    """
    lower = np.nanpercentile(X, 1.0, axis=0)
    upper = np.nanpercentile(X, 99.0, axis=0)

    # If a feature is entirely NaN, keep it unchanged by setting open bounds.
    lower = np.where(np.isfinite(lower), lower, -np.inf)
    upper = np.where(np.isfinite(upper), upper, np.inf)
    upper = np.maximum(upper, lower)

    # Compute per-feature median and IQR for signal features (rank normalization)
    medians = np.nanmedian(X, axis=0)
    q25 = np.nanpercentile(X, 25.0, axis=0)
    q75 = np.nanpercentile(X, 75.0, axis=0)
    iqr = q75 - q25
    # Avoid division by zero
    iqr = np.where(iqr > 1e-10, iqr, 1.0)

    return {
        'clip_lower': lower.astype(np.float32),
        'clip_upper': upper.astype(np.float32),
        'medians': medians.astype(np.float32),
        'iqr': iqr.astype(np.float32),
    }


def _apply_feature_transform(X: np.ndarray, transform: dict) -> np.ndarray:
    """
    Apply robust clipping and domain-specific stabilization transforms.

    Changes from baseline:
    - Applies IQR-based robust z-scoring to signal features for site invariance
    - Log-stabilizes absolute power features
    """
    X_out = X.astype(np.float32, copy=True)

    low = transform.get('clip_lower')
    high = transform.get('clip_upper')
    if low is not None and high is not None:
        for j in range(X_out.shape[1]):
            col = X_out[:, j]
            mask = np.isfinite(col)
            if not np.any(mask):
                continue
            col_clip = np.clip(col[mask], low[j], high[j])
            col[mask] = col_clip
            X_out[:, j] = col

    # Log-stabilize absolute power features to reduce site amplitude shifts.
    for j in EEG_ABS_POWER_COLS + ECG_POWER_COLS:
        if j >= X_out.shape[1]:
            continue
        col = X_out[:, j]
        mask = np.isfinite(col)
        if np.any(mask):
            colv = np.maximum(col[mask], 0.0)
            col[mask] = np.log1p(colv)
            X_out[:, j] = col

    # Clip ratios to reduce outlier influence from noisy denominator values.
    for j in EEG_RATIO_COLS + ECG_RATIO_COLS:
        if j >= X_out.shape[1]:
            continue
        col = X_out[:, j]
        mask = np.isfinite(col)
        if np.any(mask):
            col[mask] = np.clip(col[mask], 0.0, 20.0)
            X_out[:, j] = col

    # Robust z-score normalization for signal-derived features.
    # This makes features more comparable across sites with different hardware.
    medians = transform.get('medians')
    iqr = transform.get('iqr')
    if medians is not None and iqr is not None:
        for j in SIGNAL_FEATURE_COLS:
            if j >= X_out.shape[1]:
                continue
            col = X_out[:, j]
            mask = np.isfinite(col)
            if np.any(mask):
                col[mask] = (col[mask] - medians[j]) / iqr[j]
                X_out[:, j] = col

    return X_out


def _safe_challenge_score(labels: np.ndarray, outputs: np.ndarray) -> float:
    try:
        score = compute_challenge_score(labels, outputs, num_permutations=2000, seed=42)
        return float(score) if score is not None else float('nan')
    except Exception:
        return float('nan')


def _cross_validate_loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """
    Leave-One-Site-Out cross-validation for honest evaluation.

    This is the correct evaluation for this challenge since test/validation
    come from unseen sites. Reports per-fold and weighted-average metrics.
    """
    from sklearn.model_selection import GroupKFold

    fold_metrics = []
    oof = np.full(len(y), np.nan, dtype=np.float64)
    n_unique = len(np.unique(groups))
    n_splits = min(3, n_unique)
    if n_splits < 2:
        return fold_metrics, oof

    splitter = GroupKFold(n_splits=n_splits)
    for fold_idx, (tr, va) in enumerate(splitter.split(X, y, groups=groups), start=1):
        transform = _fit_feature_transform(X[tr])
        X_train = _apply_feature_transform(X[tr], transform)
        X_valid = _apply_feature_transform(X[va], transform)

        X_train_full = _augment_with_missing_indicators(X_train)
        X_valid_full = _augment_with_missing_indicators(X_valid)

        model = _get_lightgbm_model(random_state=42)
        w_train = _compute_site_sample_weights(groups[tr])
        model.fit(X_train_full, y[tr], sample_weight=w_train)

        # Provide feature names to avoid sklearn warning spam.
        X_valid_pred = X_valid_full
        try:
            names = getattr(model, 'feature_names_in_', None)
            if names is not None and len(names) == X_valid_full.shape[1]:
                X_valid_pred = pd.DataFrame(X_valid_full, columns=names)
        except Exception:
            X_valid_pred = X_valid_full
        prob = model.predict_proba(X_valid_pred)[:, 1]
        oof[va] = prob

        if len(np.unique(y[va])) < 2:
            auroc = float('nan')
        else:
            auroc, _ = compute_auc(y[va], prob)
            auroc = float(auroc)

        fold_metrics.append({
            'fold': int(fold_idx),
            'train_size': int(len(tr)),
            'valid_size': int(len(va)),
            'valid_pos': int(np.sum(y[va])),
            'valid_neg': int(len(va) - np.sum(y[va])),
            'auroc': auroc,
            'challenge_score_tpr_at_5pct': _safe_challenge_score(y[va], prob),
        })

    return fold_metrics, oof


def _cross_validate_stratified(X: np.ndarray, y: np.ndarray):
    """
    RepeatedStratifiedKFold for development-time feature quality signal.

    This ignores site structure and gives a better signal on whether features
    are informative in general (useful during feature engineering).
    """
    from sklearn.model_selection import RepeatedStratifiedKFold

    fold_aurocs = []
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

    for tr, va in splitter.split(X, y):
        transform = _fit_feature_transform(X[tr])
        X_train = _apply_feature_transform(X[tr], transform)
        X_valid = _apply_feature_transform(X[va], transform)

        X_train_full = _augment_with_missing_indicators(X_train)
        X_valid_full = _augment_with_missing_indicators(X_valid)

        model = _get_lightgbm_model(random_state=42)
        model.fit(X_train_full, y[tr])

        # Provide feature names to avoid sklearn warning spam.
        X_valid_pred = X_valid_full
        try:
            names = getattr(model, 'feature_names_in_', None)
            if names is not None and len(names) == X_valid_full.shape[1]:
                X_valid_pred = pd.DataFrame(X_valid_full, columns=names)
        except Exception:
            X_valid_pred = X_valid_full
        prob = model.predict_proba(X_valid_pred)[:, 1]
        if len(np.unique(y[va])) >= 2:
            auc_val, _ = compute_auc(y[va], prob)
            fold_aurocs.append(float(auc_val))

    return float(np.mean(fold_aurocs)) if fold_aurocs else float('nan')


# ============================================================
# Feature Extraction Pipeline
# ============================================================

def _standardize_channels(physiological_data: dict,
                           physiological_fs: dict,
                           csv_path: str) -> tuple:
    """
    Applies channel name standardization and bipolar derivation.
    Returns (processed_channels dict, processed_fs dict).
    """
    original_labels = list(physiological_data.keys())
    rename_rules = load_rename_rules(os.path.abspath(csv_path))
    rename_map, cols_to_drop = standardize_channel_names_rename_only(
        original_labels, rename_rules)

    # Apply renaming
    processed_channels = {}
    processed_fs = {}
    for old_label, data in physiological_data.items():
        if old_label in cols_to_drop:
            continue
        new_label = rename_map.get(old_label, old_label.lower())
        processed_channels[new_label] = data
        if old_label in physiological_fs:
            processed_fs[new_label] = physiological_fs[old_label]

    # Derive bipolar EEG/EOG channels from unipolar references
    bipolar_configs = [
        ('f3-m2', 'f3', ['m2']), ('f4-m1', 'f4', ['m1']),
        ('c3-m2', 'c3', ['m2']), ('c4-m1', 'c4', ['m1']),
        ('o1-m2', 'o1', ['m2']), ('o2-m1', 'o2', ['m1']),
        ('e1-m2', 'e1', ['m2']), ('e2-m1', 'e2', ['m1']),
    ]
    for target, pos, neg_list in bipolar_configs:
        if target in processed_channels or pos not in processed_channels:
            continue
        if not all(n in processed_channels for n in neg_list):
            continue
        all_chs = [pos] + neg_list
        fs_vals = [processed_fs.get(ch, 0) for ch in all_chs]
        if len(set(fs_vals)) > 1:
            continue
        ref_sig = processed_channels[neg_list[0]] if len(neg_list) == 1 else \
                  tuple(processed_channels[n] for n in neg_list)
        derived = derive_bipolar_signal(processed_channels[pos], ref_sig)
        if derived is not None:
            processed_channels[target] = derived
            processed_fs[target]       = processed_fs[pos]

    return processed_channels, processed_fs


def extract_all_features(patient_data: dict,
                         physiological_data: dict,
                         physiological_fs: dict,
                         algo_data: dict,
                         human_data: dict = None,
                         csv_path: str = DEFAULT_CSV_PATH,
                         stats: dict = None) -> np.ndarray:
    """
    Runs the entire feature extraction pipeline for a single patient.

    Returns:
        np.ndarray of shape (TOTAL_DIM,), dtype=float32.
    """
    def _note(key: str):
        if stats is None:
            return
        stats[key] = int(stats.get(key, 0)) + 1

    def _ensure_vec(vec, dim: int, name: str) -> np.ndarray:
        """Coerce feature group outputs to fixed length; fall back to all-NaNs."""
        try:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            _note(f'bad_{name}_vec')
            return np.full(dim, np.nan, dtype=np.float32)
        if arr.shape[0] != dim:
            _note(f'bad_{name}_dim')
            return np.full(dim, np.nan, dtype=np.float32)
        return arr

    algo_data = algo_data or {}

    # --- 1. Demographics ---
    try:
        demo_feat = extract_demographic_features(patient_data)
    except Exception:
        demo_feat = np.full(DEMO_DIM, np.nan, dtype=np.float32)
    demo_feat = _ensure_vec(demo_feat, DEMO_DIM, 'demo')

    # --- 2. Standardize EEG channels ---
    try:
        channels, fs_map = _standardize_channels(physiological_data, physiological_fs, csv_path)
    except Exception:
        channels, fs_map = {}, {}

    # --- 3. Sleep Stage Architecture (from CAISR annotations) ---
    stage_signal = algo_data.get('stage_caisr', np.array([]))
    try:
        stage_feat = extract_sleep_stage_features(stage_signal)
    except Exception:
        stage_feat = np.full(STAGE_DIM, np.nan, dtype=np.float32)
    stage_feat = _ensure_vec(stage_feat, STAGE_DIM, 'stage')

    # Use TST from stage features for indexing other features
    tst_min = stage_feat[0]
    tst_hours = (float(tst_min) / 60.0) if (np.isfinite(tst_min) and tst_min > 0) else None

    # --- 4. Respiratory / Apnea Events ---
    resp_signal = algo_data.get('resp_caisr', np.array([]))
    try:
        apnea_feat = extract_apnea_features(resp_signal, tst_hours, stage_signal)
    except Exception:
        apnea_feat = np.full(APNEA_DIM, np.nan, dtype=np.float32)
    apnea_feat = _ensure_vec(apnea_feat, APNEA_DIM, 'apnea')

    # --- 5. Arousals ---
    arous_signal = algo_data.get('arousal_caisr', np.array([]))
    try:
        arousal_feat = extract_arousal_features(arous_signal, tst_hours, stage_signal)
    except Exception:
        arousal_feat = np.full(AROUSAL_DIM, np.nan, dtype=np.float32)
    arousal_feat = _ensure_vec(arousal_feat, AROUSAL_DIM, 'arousal')

    # --- 6. Limb Movements ---
    limb_signal = algo_data.get('limb_caisr', np.array([]))
    try:
        limb_feat = extract_limb_movement_features(limb_signal, tst_hours)
    except Exception:
        limb_feat = np.full(LIMB_DIM, np.nan, dtype=np.float32)
    limb_feat = _ensure_vec(limb_feat, LIMB_DIM, 'limb')

    # --- 7. EEG Spectral (C3-M2 and C4-M1 if available) ---
    eeg_candidates = [
        ('c3-m2', 'c3'),  # Preferred derivation first
        ('c4-m1', 'c4'),  # Second EEG channel
    ]
    eeg_feats = []
    for ch_standard, ch_fallback in eeg_candidates:
        _s1 = channels.get(ch_standard)
        _s2 = channels.get(ch_fallback)
        sig = _s1 if _s1 is not None else _s2
        _f1 = fs_map.get(ch_standard)
        _f2 = fs_map.get(ch_fallback)
        fs  = _f1 if _f1 is not None else (_f2 if _f2 is not None else 128.0)
        try:
            eeg_feat = extract_eeg_spectral_features(sig, fs, stage_signal) if sig is not None \
                       else np.full(EEG_DIM, np.nan, dtype=np.float32)
        except Exception:
            eeg_feat = np.full(EEG_DIM, np.nan, dtype=np.float32)
        eeg_feats.append(_ensure_vec(eeg_feat, EEG_DIM, f'eeg_{ch_standard}'))

    # --- 8. ECG / HRV ---
    _ecg1   = channels.get('ecg')
    _ecg2   = channels.get('ekg')
    ecg_sig = _ecg1 if _ecg1 is not None else _ecg2
    _ef1  = fs_map.get('ecg')
    _ef2  = fs_map.get('ekg')
    ecg_fs = _ef1 if _ef1 is not None else (_ef2 if _ef2 is not None else 256.0)
    try:
        ecg_feat = extract_ecg_features(ecg_sig, ecg_fs) if ecg_sig is not None \
                   else np.full(ECG_DIM, np.nan, dtype=np.float32)
    except Exception:
        ecg_feat = np.full(ECG_DIM, np.nan, dtype=np.float32)
    ecg_feat = _ensure_vec(ecg_feat, ECG_DIM, 'ecg')

    # --- Concatenate all feature groups ---
    all_features = np.concatenate([
        demo_feat,          # 11
        stage_feat,         # 22
        apnea_feat,         # 16
        arousal_feat,       # 12
        limb_feat,          # 6
        eeg_feats[0],       # 19
        eeg_feats[1],       # 19
        ecg_feat,           # 9
    ]).astype(np.float32)

    # --- 9. Interaction Features (Phase 2) ---
    # WHY: The effect of sleep disruption on CI is often moderated by age.
    age = demo_feat[0]
    n3_pct = stage_feat[6]
    n2_sigma = eeg_feats[0][12] # N2 Sigma Abs (C3-M2)
    ahi = apnea_feat[0]
    
    interactions = np.array([
        age * n3_pct if not np.isnan(age) and not np.isnan(n3_pct) else np.nan,
        age * n2_sigma if not np.isnan(age) and not np.isnan(n2_sigma) else np.nan,
        age * ahi if not np.isnan(age) and not np.isnan(ahi) else np.nan
    ], dtype=np.float32)
    
    all_features = np.concatenate([all_features, interactions])

    # Replace Inf (but NOT NaN) — Inf breaks LightGBM; NaN is intentional signal
    all_features = np.where(np.isinf(all_features), np.nan, all_features)

    return all_features


# ============================================================
# Challenge Interface Functions (do not change signatures!)
# ============================================================

def train_model(data_folder: str, model_folder: str, verbose: bool = False,
                csv_path: str = DEFAULT_CSV_PATH):
    """
    Trains the cognitive impairment prediction model.

    Called by train_model.py. Do not change the function signature.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("PhysioNet 2026 Challenge – Training Pipeline (Phase 1)")
        print("=" * 60)
        print(f"Data folder  : {data_folder}")
        print(f"Model folder : {model_folder}")

    # -----------------------------------------------------------------------
    # 1. Find all patient records
    # -----------------------------------------------------------------------
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_list = find_patients(patient_data_file)
    label_map = _build_record_label_map(patient_data_file)
    n = len(patient_list)

    if n == 0:
        raise FileNotFoundError(f"No patients found in {patient_data_file}")

    if verbose:
        print(f"\nFound {n} patient records. Extracting features...")

    # -----------------------------------------------------------------------
    # 2. Extract features and labels (optionally use a local cache)
    # -----------------------------------------------------------------------
    CACHE_VERSION = 1
    cache_path = os.path.join(model_folder, 'feature_cache.npz')

    def _try_load_cache():
        if not os.path.isfile(cache_path):
            return None
        try:
            cache = np.load(cache_path, allow_pickle=False)
        except Exception:
            return None
        required = {'cache_version', 'feature_dim', 'demographics_mtime', 'demographics_size', 'X', 'y', 'groups'}
        if not required.issubset(set(cache.files)):
            return None
        try:
            if int(cache['cache_version']) != int(CACHE_VERSION):
                return None
            if int(cache['feature_dim']) != int(TOTAL_DIM):
                return None
            if float(cache['demographics_mtime']) != float(os.path.getmtime(patient_data_file)):
                return None
            if int(cache['demographics_size']) != int(os.path.getsize(patient_data_file)):
                return None
            Xc = np.asarray(cache['X'], dtype=np.float32)
            yc = np.asarray(cache['y'], dtype=int)
            gc = np.asarray(cache['groups']).astype(str)
            if Xc.ndim != 2 or Xc.shape[1] != TOTAL_DIM:
                return None
            if len(yc) != Xc.shape[0] or len(gc) != Xc.shape[0]:
                return None
            return Xc, yc, gc
        except Exception:
            return None

    cached = _try_load_cache()
    if cached is not None:
        X, y, groups = cached
        if verbose:
            print(f"\nLoaded cached features: {X.shape} from {cache_path}")
        stats = {
            'total_records': int(n),
            'used_records': int(len(y)),
            'missing_label': -1,
            'missing_physio': -1,
            'errors': -1,
            'loaded_from_cache': True,
            'cache_path': cache_path,
        }
    else:
        features_list = []
        labels_list   = []
        groups_list   = []

        stats = {
            'total_records': int(n),
            'used_records': 0,
            'missing_label': 0,
            'missing_physio': 0,
            'errors': 0,
            'loaded_from_cache': False,
        }

        pbar = tqdm(patient_list, desc="Extracting", unit="record", disable=not verbose)
        for record in pbar:
            patient_id = record[HEADERS['bids_folder']]
            site_id    = record[HEADERS['site_id']]
            session_id = record[HEADERS['session_id']]

            if verbose:
                pbar.set_postfix({"patient": patient_id[:20]})

            try:
                # Load label first — skip records without a valid label
                key = (str(patient_id), str(session_id))
                label = label_map.get(key)
                if label not in (0, 1):
                    stats['missing_label'] += 1
                    continue

                # Load demographics
                patient_data = load_demographics(patient_data_file, patient_id, session_id)

                # Load physiological signal
                phys_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER,
                                         site_id, f"{patient_id}_ses-{session_id}.edf")
                if not os.path.exists(phys_file):
                    if verbose:
                        tqdm.write(f"  Missing physio EDF for {patient_id} — skipping")
                    stats['missing_physio'] += 1
                    continue
                phys_data, phys_fs = load_signal_data(phys_file)

                # Load algorithmic annotations
                algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
                                         site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
                algo_data = {}
                if os.path.exists(algo_file):
                    algo_data, _ = load_signal_data(algo_file)

                # Extract all features
                feat = extract_all_features(
                    patient_data, phys_data, phys_fs, algo_data, None, csv_path, stats=stats
                )

                features_list.append(feat)
                labels_list.append(int(label))
                groups_list.append(site_id)
                stats['used_records'] += 1

                # Free memory
                del phys_data, algo_data

            except Exception as e:
                tqdm.write(f"  ERROR on {patient_id}: {e}")
                stats['errors'] += 1
                continue

        pbar.close()

        if len(features_list) == 0:
            raise RuntimeError("No features were extracted. Check data paths and formats.")

        X = np.array(features_list, dtype=np.float32)
        y = np.array(labels_list,   dtype=int)
        groups = np.array(groups_list).astype(str)

        # Save cache for faster iteration.
        os.makedirs(model_folder, exist_ok=True)
        try:
            np.savez_compressed(
                cache_path,
                cache_version=int(CACHE_VERSION),
                feature_dim=int(TOTAL_DIM),
                demographics_mtime=float(os.path.getmtime(patient_data_file)),
                demographics_size=int(os.path.getsize(patient_data_file)),
                X=X,
                y=y,
                groups=groups,
            )
            if verbose:
                print(f"Saved feature cache: {cache_path}")
        except Exception as e:
            if verbose:
                print(f"Warning: could not save feature cache: {e}")

    if verbose:
        print(f"\nFeature matrix: {X.shape} | Labels: {y.shape}")
        print(f"Class distribution: CI={y.sum()}, No-CI={len(y)-y.sum()}")

    if len(np.unique(y)) < 2:
        raise RuntimeError(
            "Training labels contain only one class after filtering. "
            "Check demographics labels and data subset."
        )

    # -----------------------------------------------------------------------
    # 3. Cross-Validation (both LOSO and Stratified for comparison)
    # -----------------------------------------------------------------------
    if verbose:
        print("\nRunning Leave-One-Site-Out cross-validation...")

    fold_metrics, oof_prob = _cross_validate_loso(X, y, groups)

    finite_oof = np.isfinite(oof_prob)
    if np.any(finite_oof) and len(np.unique(y[finite_oof])) >= 2:
        cv_auroc, _ = compute_auc(y[finite_oof], oof_prob[finite_oof])
        cv_auroc = float(cv_auroc)
    else:
        cv_auroc = float('nan')
    cv_challenge = _safe_challenge_score(y[finite_oof], oof_prob[finite_oof]) if np.any(finite_oof) else float('nan')

    if verbose:
        print(f"LOSO CV AUROC (OOF): {cv_auroc:.4f}")
        print(f"LOSO CV TPR@5% (OOF): {cv_challenge:.4f}")

    # Also run stratified CV for development feedback
    if verbose:
        print("\nRunning Stratified CV for development signal...")
    strat_auroc = _cross_validate_stratified(X, y)
    if verbose:
        print(f"Stratified CV AUROC (mean): {strat_auroc:.4f}")

    # -----------------------------------------------------------------------
    # 4. Train Final Model (5-seed ensemble on ALL training data)
    # -----------------------------------------------------------------------
    if verbose:
        print("\nTraining final LightGBM ensemble (5 seeds)...")

    feature_transform = _fit_feature_transform(X)
    X_stab = _apply_feature_transform(X, feature_transform)
    X_model = _augment_with_missing_indicators(X_stab)

    w_full = _compute_site_sample_weights(groups)

    ensemble_seeds = [42, 314, 2718, 1618, 577]
    models = []
    for seed in ensemble_seeds:
        model_i = _get_lightgbm_model(random_state=seed)
        model_i.fit(X_model, y, sample_weight=w_full)
        models.append(model_i)

    # -----------------------------------------------------------------------
    # 5. Feature importance analysis
    # -----------------------------------------------------------------------
    avg_importance = np.zeros(X_model.shape[1])
    for m in models:
        avg_importance += m.feature_importances_
    avg_importance /= len(models)

    # Get top 20 feature indices (from original 84 features, not the 168 with missing indicators)
    orig_importance = avg_importance[:TOTAL_DIM]
    top_indices = np.argsort(orig_importance)[::-1][:20]

    feature_group_names = (
        [f'demo_{i}' for i in range(DEMO_DIM)] +
        [f'stage_{i}' for i in range(STAGE_DIM)] +
        [f'apnea_{i}' for i in range(APNEA_DIM)] +
        [f'arousal_{i}' for i in range(AROUSAL_DIM)] +
        [f'limb_{i}' for i in range(LIMB_DIM)] +
        [f'eeg1_{i}' for i in range(EEG_DIM)] +
        [f'eeg2_{i}' for i in range(EEG_DIM)] +
        [f'ecg_{i}' for i in range(ECG_DIM)] +
        ['int_age_x_n3_pct', 'int_age_x_n2_sigma', 'int_age_x_ahi']
    )

    top_features = [(feature_group_names[i], float(orig_importance[i])) for i in top_indices]

    # -----------------------------------------------------------------------
    # 6. Save the model
    # -----------------------------------------------------------------------
    os.makedirs(model_folder, exist_ok=True)
    model_path = os.path.join(model_folder, 'model.sav')
    report = {
        'feature_dim': int(TOTAL_DIM),
        'model_feature_dim': int(X_model.shape[1]),
        'uses_missing_indicators': True,
        'uses_feature_stabilization': True,
        'ensemble_seeds': ensemble_seeds,
        'decision_threshold': DECISION_THRESHOLD,
        'n_samples': int(len(y)),
        'n_positive': int(np.sum(y)),
        'n_negative': int(len(y) - np.sum(y)),
        'stats': stats,
        'missing_feature_rate': float(np.mean(np.isnan(X))),
        'site_counts': {str(k): int(v) for k, v in zip(*np.unique(groups, return_counts=True))},
        'cv': {
            'n_folds': int(len(fold_metrics)),
            'auroc_oof': cv_auroc,
            'challenge_score_tpr_at_5pct_oof': cv_challenge,
            'stratified_cv_auroc': strat_auroc,
            'folds': fold_metrics,
        },
        'top_features': top_features,
    }
    joblib.dump(
        {
            'models': models,
            'feature_dim': TOTAL_DIM,
            'model_feature_dim': int(X_model.shape[1]),
            'decision_threshold': DECISION_THRESHOLD,
            'feature_transform': {
                'clip_lower': feature_transform['clip_lower'],
                'clip_upper': feature_transform['clip_upper'],
                'medians': feature_transform['medians'],
                'iqr': feature_transform['iqr'],
            },
            'report': report,
        },
        model_path,
        protocol=4,
    )

    report_path = os.path.join(model_folder, 'training_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    if verbose:
        print(f"\nModel saved to: {model_path}")
        print(f"Training report: {report_path}")
        if report['cv']['n_folds'] > 0:
            print(f"LOSO CV AUROC (OOF): {report['cv']['auroc_oof']:.4f}")
            print(f"LOSO CV TPR@5% (OOF): {report['cv']['challenge_score_tpr_at_5pct_oof']:.4f}")
            print(f"Stratified CV AUROC: {report['cv']['stratified_cv_auroc']:.4f}")
        print(f"\nTop 10 features by importance:")
        for name, imp in top_features[:10]:
            print(f"  {name:20s}  {imp:.1f}")
        print("Training complete!\n")


def load_model(model_folder: str, verbose: bool = False) -> dict:
    """
    Loads the trained model from disk.
    Called by run_model.py. Do not change the function signature.
    """
    model_path = os.path.join(model_folder, 'model.sav')
    model = joblib.load(model_path)

    # Cache feature names (LightGBM exposes them via a read-only property). This
    # lets us pass a DataFrame with matching column names at inference time and
    # avoid extremely noisy sklearn warnings about feature-name mismatches.
    clfs = model.get('models', [model.get('model')])
    if not isinstance(clfs, list):
        clfs = [clfs]
    if 'feature_names' not in model and clfs and clfs[0] is not None:
        try:
            names = getattr(clfs[0], 'feature_names_in_', None)
            if names is not None:
                model['feature_names'] = list(names)
        except Exception:
            pass

    return model


def run_model(model: dict, record: dict, data_folder: str,
              verbose: bool = False) -> tuple:
    """
    Generates predictions for a single patient record.
    Called by run_model.py. Do not change the function signature.

    Args:
        model: Output of load_model().
        record: Dict with BidsFolder, SiteID, SessionID keys.
        data_folder: Root folder of the dataset.
        verbose: Whether to print progress.

    Returns:
        (binary_output: bool, probability_output: float)
    """
    clfs = model.get('models', [model.get('model')])
    if not isinstance(clfs, list):
        clfs = [clfs]

    expected_dim = model.get('feature_dim', TOTAL_DIM)
    expected_model_dim = model.get('model_feature_dim', expected_dim)
    feature_transform = model.get('feature_transform')
    threshold = model.get('decision_threshold', DECISION_THRESHOLD)

    patient_id = record[HEADERS['bids_folder']]
    site_id    = record[HEADERS['site_id']]
    session_id = record[HEADERS['session_id']]

    try:
        # Load demographics
        patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
        patient_data = load_demographics(patient_data_file, patient_id, session_id)

        # Load physiological signal
        phys_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER,
                                 site_id, f"{patient_id}_ses-{session_id}.edf")
        if os.path.exists(phys_file):
            phys_data, phys_fs = load_signal_data(phys_file)
        else:
            phys_data, phys_fs = {}, {}

        # Load algorithmic annotations
        algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
                                 site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
        if os.path.exists(algo_file):
            algo_data, _ = load_signal_data(algo_file)
        else:
            algo_data = {}

        # Extract features
        feat = extract_all_features(
            patient_data, phys_data, phys_fs, algo_data, {}, DEFAULT_CSV_PATH
        )

        # Pad or trim to expected dimension (safety for version mismatches)
        if len(feat) < expected_dim:
            feat = np.pad(feat, (0, expected_dim - len(feat)), constant_values=np.nan)
        elif len(feat) > expected_dim:
            feat = feat[:expected_dim]

        X = feat.reshape(1, -1)
        if feature_transform is not None:
            X = _apply_feature_transform(X, feature_transform)

        X_full = _augment_with_missing_indicators(X)
        if X_full.shape[1] < expected_model_dim:
            X_full = np.pad(
                X_full,
                ((0, 0), (0, expected_model_dim - X_full.shape[1])),
                constant_values=np.nan,
            )
        elif X_full.shape[1] > expected_model_dim:
            X_full = X_full[:, :expected_model_dim]

        # Predict with mean probability over ensemble members.
        # LightGBM may store generic feature names (Column_0, Column_1, ...) and
        # sklearn warns if we predict with a bare numpy array. Supplying a
        # DataFrame with matching column names avoids that warning spam.
        X_pred = X_full
        feature_names = model.get('feature_names')
        if feature_names is not None:
            try:
                if len(feature_names) == X_full.shape[1]:
                    X_pred = pd.DataFrame(X_full, columns=feature_names)
            except Exception:
                X_pred = X_full

        probs = [float(clf.predict_proba(X_pred)[0][1]) for clf in clfs]
        probability_output = float(np.mean(probs))
        probability_output = float(np.clip(probability_output, 0.0, 1.0))

        # Use prevalence-adjusted threshold instead of 0.5
        binary_output = bool(probability_output >= threshold)

    except Exception as e:
        if verbose:
            print(f"  Error running model on {patient_id}: {e}")
        binary_output      = False
        probability_output = 0.0

    return binary_output, probability_output
