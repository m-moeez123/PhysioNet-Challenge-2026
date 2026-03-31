"""
src/features/ecg_features.py
==============================
Extracts heart rate variability (HRV) features from raw ECG signal.

LEARNING NOTE – HRV and Cognitive Impairment:
  The heart is directly controlled by the autonomic nervous system (ANS):
  - Parasympathetic (vagal) activity: Slows heart rate, increases HRV.
    Driven by the brainstem vagal nuclei.
  - Sympathetic activity: Speeds heart rate, reduces HRV.

  HRV = how much VARIATION exists in the time between consecutive heartbeats.
  A healthy heart does NOT beat like a metronome — variability is healthy.
  REDUCED HRV indicates:
  - Sympathetic dominance / reduced vagal tone
  - Cardiovascular disease (hypertension, heart failure)
  - Autonomic neuropathy (diabetic, neurodegenerative)
  - Stress, depression, and early cognitive decline

  Specific connections to neurodegeneration:
  1. Brainstem degeneration (early in Lewy body / Parkinson's) directly
     reduces vagal tone → ↓ HRV, even before motor symptoms appear.
  2. Alzheimer's: Cholinergic system (which regulates vagal output) is
     earliest affected → ↓RMSSD, ↓pNN50.
  3. HRV during sleep is "purer" than during daytime: no confounding from
     movement, breathing effort, or psychological stress.

Time-domain HRV metrics:
  - SDNN: Standard deviation of NN intervals. Reflects overall variability.
    < 50ms → poor prognosis in cardiac disease.
  - RMSSD: Root mean square of successive differences.
    Primarily reflects parasympathetic (vagal) activity.
  - pNN50: Proportion of consecutive intervals differing by > 50ms.
    Also a vagal activity marker.
  - Mean HR: Average heart rate in beats per minute.

Frequency-domain HRV:
  - LF (0.04–0.15 Hz): Largely sympathetic + some parasympathetic.
  - HF (0.15–0.4 Hz): Purely parasympathetic (respiratory sinus arrhythmia).
  - LF/HF ratio: Sympathovagal balance. HIGH = sympathetic dominance.

Output vector (9 features):
  [0]  Mean HR (bpm)
  [1]  SDNN (ms)       ← Overall HRV
  [2]  RMSSD (ms)      ← Parasympathetic activity ← KEY
  [3]  pNN50 (%)       ← Vagal index ← KEY
  [4]  LF power (ms²)
  [5]  HF power (ms²)  ← Parasympathetic power ← KEY
  [6]  LF/HF ratio     ← Sympathovagal balance
  [7]  Total HRV power (ms²)
  [8]  Mean RR interval (ms)
"""

import numpy as np

# HRV frequency bands (Hz)
HRV_LF = (0.04, 0.15)
HRV_HF = (0.15, 0.40)

# Parameters for R-peak detection
MIN_RR_MS = 300.0    # Minimum physiological RR interval (~200 bpm max)
MAX_RR_MS = 2000.0   # Maximum physiological RR interval (~30 bpm min)


def _detect_r_peaks_simple(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    Simple R-peak detector using local maxima in a bandpass-filtered ECG.
    
    WHY: A proper R-peak detector (Pan-Tompkins) requires complex DSP.
    This simpler version is sufficient for aggregate HRV features.
    Production code should use neurokit2 or wfdb for better accuracy.
    
    Returns:
        np.ndarray: Sample indices of detected R-peaks.
    """
    from scipy.signal import butter, filtfilt, find_peaks

    # Band-pass filter (5–20 Hz) to isolate QRS complex
    try:
        nyq = fs / 2.0
        low  = max(5.0 / nyq, 0.01)
        high = min(20.0 / nyq, 0.99)
        b, a = butter(3, [low, high], btype='band')
        ecg_filt = filtfilt(b, a, ecg)
    except Exception:
        ecg_filt = ecg.copy()

    # Square the signal to emphasize QRS peaks
    ecg_sq = ecg_filt ** 2

    # Minimum distance between peaks = 0.3s (200 bpm max)
    min_dist = int(fs * 0.3)
    # Height threshold = 50% of max power
    height = 0.5 * np.max(ecg_sq)

    peaks, _ = find_peaks(ecg_sq, height=height, distance=min_dist)
    return peaks


def _compute_hrv_frequency(rr_ms: np.ndarray, mean_rr_sec: float) -> dict:
    """
    Computes LF and HF power by interpolating RR intervals to uniform grid.
    
    WHY: Standard FFT requires uniform time intervals, but RR intervals are
    unevenly spaced. We interpolate to 4 Hz (sufficient to capture up to 2 Hz
    HF band) before computing PSD.
    """
    try:
        from scipy.signal import welch
        from scipy.interpolate import interp1d

        # Build cumulative time axis for RR intervals
        rr_sec = rr_ms / 1000.0
        t = np.cumsum(rr_sec)
        t = np.insert(t, 0, 0)[:-1]   # Time of each R-peak

        if len(t) < 4:
            return {'lf': np.nan, 'hf': np.nan}

        # Interpolate to 4 Hz uniform grid
        fs_interp = 4.0
        t_uniform = np.arange(t[0], t[-1], 1.0 / fs_interp)

        if len(t_uniform) < 8:
            return {'lf': np.nan, 'hf': np.nan}

        f_interp = interp1d(t, rr_sec, kind='linear', fill_value='extrapolate')
        rr_interp = f_interp(t_uniform)

        # Remove linear trend (prevents spectral leakage)
        rr_interp = rr_interp - np.mean(rr_interp)

        # Welch PSD
        nperseg = min(len(rr_interp), int(fs_interp * 60))   # 60s segments
        freqs, psd = welch(rr_interp, fs=fs_interp, nperseg=nperseg)

        # Convert to ms² for clinical convention
        psd_ms2 = psd * (1000.0 ** 2)

        def band_power(fmin, fmax):
            mask = (freqs >= fmin) & (freqs <= fmax)
            if not np.any(mask):
                return np.nan
            v = float(np.trapz(psd_ms2[mask], freqs[mask]))
            return v if np.isfinite(v) else np.nan

        return {
            'lf': band_power(*HRV_LF),
            'hf': band_power(*HRV_HF),
        }

    except Exception:
        return {'lf': np.nan, 'hf': np.nan}


def extract_ecg_features(ecg_signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Extracts HRV features from a raw ECG signal.

    Args:
        ecg_signal (np.ndarray): 1D raw ECG signal in mV (or arbitrary units).
        fs (float): Sampling frequency in Hz (typically 200–512 Hz for ECG).

    Returns:
        np.ndarray: Feature vector of length 9. All-zeros if signal is invalid.
    """
    if ecg_signal is None or len(ecg_signal) < int(fs * 60):  # Need ≥ 1 min
        return np.full(9, np.nan, dtype=np.float32)

    if np.std(ecg_signal) < 1e-10:
        return np.full(9, np.nan, dtype=np.float32)

    try:
        # -----------------------------------------------------------------------
        # 1. Detect R-peaks
        # -----------------------------------------------------------------------
        r_peaks = _detect_r_peaks_simple(ecg_signal, fs)

        if len(r_peaks) < 10:
            return np.full(9, np.nan, dtype=np.float32)

        # -----------------------------------------------------------------------
        # 2. Compute RR intervals (in milliseconds)
        # -----------------------------------------------------------------------
        rr_samples = np.diff(r_peaks)
        rr_ms = rr_samples * (1000.0 / fs)

        # Filter physiologically implausible intervals
        valid_rr = (rr_ms >= MIN_RR_MS) & (rr_ms <= MAX_RR_MS)
        rr_ms = rr_ms[valid_rr]

        if len(rr_ms) < 5:
            return np.full(9, np.nan, dtype=np.float32)

        # -----------------------------------------------------------------------
        # 3. Time-Domain HRV Metrics
        # -----------------------------------------------------------------------
        mean_rr  = float(np.mean(rr_ms))
        mean_hr  = 60000.0 / mean_rr if mean_rr > 0 else np.nan

        sdnn = float(np.std(rr_ms))

        # Successive differences
        diff_rr  = np.diff(rr_ms)
        rmssd    = float(np.sqrt(np.mean(diff_rr ** 2)))
        pnn50    = float(np.mean(np.abs(diff_rr) > 50.0) * 100.0)

        # -----------------------------------------------------------------------
        # 4. Frequency-Domain HRV Metrics
        # -----------------------------------------------------------------------
        hrv_freq = _compute_hrv_frequency(rr_ms, mean_rr / 1000.0)
        lf_power = hrv_freq['lf']
        hf_power = hrv_freq['hf']

        total_power = lf_power + hf_power
        lf_hf = (lf_power / hf_power) if (np.isfinite(lf_power) and np.isfinite(hf_power) and hf_power > 0) else np.nan

        # -----------------------------------------------------------------------
        # Assemble (length 9)
        # -----------------------------------------------------------------------
        features = np.array([
            mean_hr,     # [0]  Mean HR (bpm)
            sdnn,        # [1]  SDNN (ms)
            rmssd,       # [2]  RMSSD (ms)   ← KEY
            pnn50,       # [3]  pNN50 (%)    ← KEY
            lf_power,    # [4]  LF power (ms²)
            hf_power,    # [5]  HF power (ms²)  ← KEY
            lf_hf,       # [6]  LF/HF ratio
            total_power, # [7]  Total HRV power
            mean_rr,     # [8]  Mean RR (ms)
        ], dtype=np.float32)

        # Preserve NaNs (missing/uncomputable) but avoid Inf.
        features = np.where(np.isinf(features), np.nan, features)
        return features

    except Exception as e:
        return np.full(9, np.nan, dtype=np.float32)
