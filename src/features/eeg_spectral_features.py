"""
src/features/eeg_spectral_features.py
========================================
Extracts EEG spectral power features from raw polysomnographic EEG channels.

LEARNING NOTE – EEG and Cognitive Impairment:
  The brain generates rhythmic electrical activity (oscillations) at different
  frequencies, each reflecting different cognitive and physiological states:

  ┌────────────┬──────────────┬────────────────────────────────────────────────┐
  │ Band       │ Freq (Hz)    │ Cognitive/Sleep Relevance                      │
  ├────────────┼──────────────┼────────────────────────────────────────────────┤
  │ Delta      │ 0.5 – 4      │ Deep sleep (N3). Glymphatic clearance.         │
  │ Theta      │ 4 – 8        │ Memory encoding, hippocampal activity.         │
  │ Alpha      │ 8 – 13       │ Relaxed wakefulness, inhibitory gating.        │
  │ Sigma      │ 11 – 16      │ Sleep spindles (N2). Memory consolidation.     │
  │ Beta       │ 16 – 30      │ Cortical activation, attention.                │
  └────────────┴──────────────┴────────────────────────────────────────────────┘

  Key biomarkers for cognitive impairment:
  1. Sigma (Sleep Spindle) Power: Sleep spindles are thalamo-cortical bursts
     during N2 sleep. Spindle density ↓ in MCI and Alzheimer's, even before
     clinical symptoms appear. This is one of the most sensitive early markers.
  2. Delta/Theta Ratio: Slowing of EEG (more theta/delta, less alpha) is a
     hallmark of cognitive impairment and tracks disease severity.
  3. Alpha Power: Reduced occipital alpha → loss of cortical inhibitory control.

  Implementation strategy:
  - We compute features over the ENTIRE recording using Welch's method (PSD)
    for robustness against noise and non-stationarity.
  - We also separately compute features during N2 sleep (where spindles occur)
    if sleep stage data is available.

Output vector (19 features):
  [0]  Delta absolute power
  [1]  Theta absolute power
  [2]  Alpha absolute power
  [3]  Sigma absolute power    ← KEY (sleep spindle proxy)
  [4]  Beta absolute power
  [5]  Delta relative power    (delta / total power)
  [6]  Theta relative power
  [7]  Alpha relative power
  [8]  Sigma relative power    ← KEY
  [9]  Beta relative power
  [10] Delta/Theta ratio        ← Slowing biomarker
  [11] Sigma/Alpha ratio        (spindle activity relative to wakefulness)
    [12] N2 sigma absolute power
    [13] N2 sigma relative power
    [14] N3 delta absolute power
    [15] N3 delta relative power
    [16] REM theta absolute power
    [17] REM theta relative power
    [18] SEF95 (spectral edge frequency, 95%)
"""

import numpy as np

# Frequency band definitions (Hz)
BAND_DELTA = (0.5, 4.0)
BAND_THETA = (4.0, 8.0)
BAND_ALPHA = (8.0, 13.0)
BAND_SIGMA = (11.0, 16.0)   # Overlaps with alpha — sleep spindle range
BAND_BETA  = (16.0, 30.0)
BANDS = [BAND_DELTA, BAND_THETA, BAND_ALPHA, BAND_SIGMA, BAND_BETA]

# Welch's method parameters
WELCH_NPERSEG_SEC = 4.0     # 4-second segments
WELCH_NOVERLAP_FRAC = 0.5   # 50% overlap


def _compute_band_power(freqs: np.ndarray, psd: np.ndarray,
                         band: tuple) -> float:
    """
    Computes power in a frequency band using trapezoidal integration.

    WHY: Simpler methods (just summing PSD values) are sensitive to frequency
    resolution. Integration is more physically meaningful (power = area under PSD).
    """
    low, high = band
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return np.nan
    v = float(np.trapz(psd[mask], freqs[mask]))
    return v if np.isfinite(v) else np.nan


def _compute_sef(freqs: np.ndarray, psd: np.ndarray, percentile: float = 0.95) -> float:
    """
    Computes the Spectral Edge Frequency (SEF) — the frequency below which
    a given percentile of the total power exists.
    """
    if freqs is None or psd is None:
        return np.nan
    freqs = np.asarray(freqs)
    psd = np.asarray(psd)
    if len(psd) == 0 or len(freqs) == 0:
        return np.nan
    cum_power = np.cumsum(psd)
    total = float(cum_power[-1]) if len(cum_power) > 0 else float('nan')
    if (not np.isfinite(total)) or total <= 1e-12:
        return np.nan
    threshold = float(percentile) * total
    idx = int(np.searchsorted(cum_power, threshold, side='left'))
    if idx < 0 or idx >= len(freqs):
        return np.nan
    v = float(freqs[idx])
    return v if np.isfinite(v) else np.nan


def extract_eeg_spectral_features(eeg_signal: np.ndarray,
                                   fs: float,
                                   stage_signal: np.ndarray = None) -> np.ndarray:
    """
    Computes EEG spectral power features, including stage-conditioned biomarkers.

    Args:
        eeg_signal (np.ndarray): 1D array of EEG voltage values.
        fs (float): Sampling frequency in Hz.
        stage_signal (np.ndarray): Optional 1D array of 30s epoch labels.
                                   0=W, 1=N1, 2=N2, 3=N3, 4=REM.

    Returns:
        np.ndarray: Feature vector of length 19.
    """
    # Base dimension for empty/invalid signals
    OUT_DIM = 19
    if fs is None or (not np.isfinite(fs)) or fs <= 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)
    if eeg_signal is None or len(eeg_signal) < int(fs * WELCH_NPERSEG_SEC * 2):
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    if np.std(eeg_signal) < 1e-10:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    from src.features.feature_utils import extract_segments_by_stage, compute_power_spectrum

    # 1. Entire Night Features
    try:
        freqs, psd = compute_power_spectrum(eeg_signal, fs, WELCH_NPERSEG_SEC)
    except Exception:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    mask_band = (freqs >= 0.5) & (freqs <= 30.0)
    f_b, p_b = freqs[mask_band], psd[mask_band]
    if len(f_b) == 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    abs_powers = [_compute_band_power(f_b, p_b, b) for b in BANDS]
    if not np.all(np.isfinite(abs_powers)):
        return np.full(OUT_DIM, np.nan, dtype=np.float32)
    total_p = float(np.sum(abs_powers))
    if (not np.isfinite(total_p)) or total_p <= 1e-12:
        rel_powers = [np.nan] * len(abs_powers)
    else:
        rel_powers = [float(p) / total_p for p in abs_powers]

    dt_ratio = (abs_powers[0] / abs_powers[1]) if abs_powers[1] > 1e-12 else np.nan
    sa_ratio = (abs_powers[3] / abs_powers[2]) if abs_powers[2] > 1e-12 else np.nan
    sef95 = _compute_sef(f_b, p_b, 0.95)

    # 2. Stage-Specific Features
    # N2 Sigma (spindles), N3 Delta (slow-wave), REM Theta (REM slowing)
    n2_sigma_abs, n2_sigma_rel = np.nan, np.nan
    n3_delta_abs, n3_delta_rel = np.nan, np.nan
    rem_theta_abs, rem_theta_rel = np.nan, np.nan

    if stage_signal is not None and len(stage_signal) > 0:
        # N2: Stage 2
        sig_n2 = extract_segments_by_stage(eeg_signal, fs, stage_signal, [2])
        if len(sig_n2) >= int(fs * WELCH_NPERSEG_SEC * 2):
            try:
                f_n2, p_n2 = compute_power_spectrum(sig_n2, fs, WELCH_NPERSEG_SEC)
                n2_sigma_abs = _compute_band_power(f_n2, p_n2, BAND_SIGMA)
                # Relative to total power during N2
                mask_n2 = (f_n2 >= 0.5) & (f_n2 <= 30.0)
                total_n2 = float(np.trapz(p_n2[mask_n2], f_n2[mask_n2])) if np.any(mask_n2) else np.nan
                n2_sigma_rel = (n2_sigma_abs / total_n2) if (
                    np.isfinite(n2_sigma_abs) and np.isfinite(total_n2) and total_n2 > 1e-12
                ) else np.nan
            except Exception:
                pass

        # N3: Stage 3
        sig_n3 = extract_segments_by_stage(eeg_signal, fs, stage_signal, [3])
        if len(sig_n3) >= int(fs * WELCH_NPERSEG_SEC * 2):
            try:
                f_n3, p_n3 = compute_power_spectrum(sig_n3, fs, WELCH_NPERSEG_SEC)
                n3_delta_abs = _compute_band_power(f_n3, p_n3, BAND_DELTA)
                mask_n3 = (f_n3 >= 0.5) & (f_n3 <= 30.0)
                total_n3 = float(np.trapz(p_n3[mask_n3], f_n3[mask_n3])) if np.any(mask_n3) else np.nan
                n3_delta_rel = (n3_delta_abs / total_n3) if (
                    np.isfinite(n3_delta_abs) and np.isfinite(total_n3) and total_n3 > 1e-12
                ) else np.nan
            except Exception:
                pass

        # REM: Stage 4
        sig_rem = extract_segments_by_stage(eeg_signal, fs, stage_signal, [4])
        if len(sig_rem) >= int(fs * WELCH_NPERSEG_SEC * 2):
            try:
                f_rem, p_rem = compute_power_spectrum(sig_rem, fs, WELCH_NPERSEG_SEC)
                rem_theta_abs = _compute_band_power(f_rem, p_rem, BAND_THETA)
                mask_rem = (f_rem >= 0.5) & (f_rem <= 30.0)
                total_rem = float(np.trapz(p_rem[mask_rem], f_rem[mask_rem])) if np.any(mask_rem) else np.nan
                rem_theta_rel = (rem_theta_abs / total_rem) if (
                    np.isfinite(rem_theta_abs) and np.isfinite(total_rem) and total_rem > 1e-12
                ) else np.nan
            except Exception:
                pass

    features = np.array(
        abs_powers +           # [0-4]
        rel_powers +           # [5-9]
        [dt_ratio, sa_ratio] + # [10-11]
        [n2_sigma_abs, n2_sigma_rel, 
         n3_delta_abs, n3_delta_rel, 
         rem_theta_abs, rem_theta_rel, 
         sef95],               # [12-18]
        dtype=np.float32
    )

    # Preserve NaNs (missing/uncomputable) but avoid Inf.
    features = np.where(np.isinf(features), np.nan, features)
    return features
