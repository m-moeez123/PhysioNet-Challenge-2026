"""
src/features/feature_utils.py
================================
Shared utility functions used across all feature extraction modules.

LEARNING NOTE:
  Good code reuse practices:
  - Don't copy-paste the same logic across files — put it here instead.
  - These utilities handle the "boring but important" parts: resampling,
    segment extraction, safe division, and windowing.
"""

import numpy as np
from typing import Optional, List, Tuple


def safe_divide(numerator: float, denominator: float,
                default: float = 0.0) -> float:
    """
    Safe division that returns `default` instead of dividing by zero.

    WHY: Division-by-zero (e.g., computing AHI when TST=0) should gracefully
    return 0 rather than crashing. This is common in real clinical data.
    """
    return numerator / denominator if denominator != 0 else default


def resample_signal(signal: np.ndarray, fs_original: float,
                    fs_target: float) -> np.ndarray:
    """
    Resamples a 1D signal from fs_original to fs_target using scipy.

    WHY: Different sites record EEG at different sampling rates
    (e.g., 128, 200, 256, 512 Hz). Resampling to a common rate
    allows us to apply the same feature extraction logic.

    Args:
        signal: Input 1D signal.
        fs_original: Original sampling frequency in Hz.
        fs_target: Desired sampling frequency in Hz.

    Returns:
        Resampled signal as np.ndarray.
    """
    if abs(fs_original - fs_target) < 0.01:
        return signal  # Already at target rate

    from scipy.signal import resample_poly
    from math import gcd

    # Convert rates to integers for resample_poly
    scale = 1000  # precision factor
    up   = int(fs_target * scale)
    down = int(fs_original * scale)
    g    = gcd(up, down)
    up   //= g
    down //= g

    try:
        return resample_poly(signal, up, down)
    except Exception:
        # Fallback: linear interpolation
        n_target = int(len(signal) * fs_target / fs_original)
        x_orig   = np.linspace(0, 1, len(signal))
        x_target = np.linspace(0, 1, n_target)
        return np.interp(x_target, x_orig, signal)


def extract_segments_by_stage(signal: np.ndarray, signal_fs: float,
                               stage_signal: np.ndarray,
                               target_stages: List[int],
                               epoch_duration_sec: float = 30.0) -> np.ndarray:
    """
    Extracts and concatenates segments of a signal corresponding to specific
    sleep stages.

    WHY: EEG spindles only occur during N2 sleep. We want to compute their
    power only where spindles CAN occur — not during Wake or REM where
    spindles are absent (which would dilute the feature).

    Args:
        signal: Raw physiological signal (at signal_fs Hz).
        signal_fs: Sampling frequency of the signal.
        stage_signal: 1D array of 30-second epoch stage labels.
        target_stages: List of stage codes to keep (e.g., [2] for N2).
        epoch_duration_sec: Duration of each epoch in seconds (30s default).

    Returns:
        Concatenated signal segments for the target stages (or empty array).
    """
    epoch_samples = int(signal_fs * epoch_duration_sec)
    selected = []

    for i, stage in enumerate(stage_signal):
        if stage in target_stages:
            start = i * epoch_samples
            end   = start + epoch_samples
            if end <= len(signal):
                selected.append(signal[start:end])

    if selected:
        return np.concatenate(selected)
    return np.array([])


def compute_power_spectrum(signal: np.ndarray, fs: float,
                           nperseg_sec: float = 4.0
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Power Spectral Density using Welch's method.

    Returns: (frequencies array, PSD array) — both in physical units.
    """
    from scipy.signal import welch
    nperseg = min(int(fs * nperseg_sec), len(signal))
    noverlap = nperseg // 2
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return freqs, psd


def handle_missing_channels(channel_dict: dict,
                             required_channels: List[str],
                             signal_length_fallback: int,
                             fs_fallback: float) -> Tuple[Optional[np.ndarray], float]:
    """
    Tries each channel in a priority-ordered list and returns the first found.
    Returns (None, 0.0) if none are available.

    WHY: EEG channel naming is inconsistent across sites (e.g., 'C3-M2' vs
    'C3-A2' vs 'c3_m2'). We standardize names first, then fall back gracefully.

    Args:
        channel_dict: Dictionary {channel_name: signal_array}.
        required_channels: List of names in priority order (try first first).
        signal_length_fallback: Not used for signal; just documents expected length.
        fs_fallback: Default FS if channel FS is unavailable.

    Returns:
        Tuple of (signal_array or None, sampling_frequency)
    """
    for ch in required_channels:
        if ch in channel_dict:
            sig = channel_dict[ch]
            if sig is not None and len(sig) > 0:
                return sig, fs_fallback
    return None, 0.0


def clip_outliers(signal: np.ndarray,
                  lower_pct: float = 1.0,
                  upper_pct: float = 99.0) -> np.ndarray:
    """
    Clips signal values to [lower_pct, upper_pct] percentile range.

    WHY: Physiological signals often contain spike artifacts from electrode
    movement or electrical noise. Without clipping, these dominate variance
    statistics and spectral estimates.
    """
    if len(signal) == 0:
        return signal
    lo = np.percentile(signal, lower_pct)
    hi = np.percentile(signal, upper_pct)
    return np.clip(signal, lo, hi)
