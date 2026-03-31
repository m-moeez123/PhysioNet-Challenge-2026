"""
src/features/arousal_features.py
==================================
Extracts sleep arousal features from CAISR automated annotations.

LEARNING NOTE – Arousals and Memory/Cognition:
  Arousals are brief cortical activations (3–30 seconds) that interrupt sleep
  without the patient fully waking up. They are detected via sudden EEG
  frequency acceleration (more high-frequency, less delta waves).

  Why arousals matter for cognitive impairment:
  1. Memory Consolidation: Deep sleep (N3) and REM have "consolidation windows"
     that require uninterrupted continuity. Arousals shorten these windows,
     impairing hippocampal replay that converts short-term to long-term memory.
  2. Glymphatic Clearance: The glymphatic system (brain's waste-clearance system)
     is most active during N3. Arousals that fragment N3 → reduced amyloid-beta
     clearance → plaque accumulation (Alzheimer's hallmark).
  3. Autonomic Stress: Each arousal triggers a brief sympathetic surge (heart rate
     spike, blood pressure rise) → cumulative cardiovascular stress over years.

CAISR Arousal Encoding (0.5-second resolution = 2 samples/second):
  0 = No Arousal
  1 = Arousal

Output vector (8 features):
  [0]  Arousal Index       - # arousals per hour of sleep
  [1]  Arousal Density     - fraction of recording with arousal (0–1)
  [2]  Mean Arousal Duration (seconds)
  [3]  Median Arousal Duration (seconds)
  [4]  Max Arousal Duration (seconds)
  [5]  Std Arousal Duration (seconds)
  [6]  Total Number of Arousals
  [7]  Arousal Fragmentation Index (# arousals / TST in minutes)
"""

import numpy as np

AROUSAL_FS = 2.0    # CAISR arousal annotations are at 0.5-second resolution = 2Hz


def extract_arousal_features(arousal_signal: np.ndarray,
                              tst_hours: float = None,
                              stage_signal: np.ndarray = None) -> np.ndarray:
    """
    Extracts arousal-related features, including stage-specific indices.

    Args:
        arousal_signal (np.ndarray): 1D binary array at 2Hz.
        tst_hours (float): Total Sleep Time in hours.
        stage_signal (np.ndarray): 1D array of 30s epoch labels.

    Returns:
        np.ndarray: Feature vector of length 12.
    """
    OUT_DIM = 12
    if arousal_signal is None or len(arousal_signal) == 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    # Total recording duration in hours (assuming 2Hz)
    recording_hours = len(arousal_signal) / (AROUSAL_FS * 3600.0)
    ref_hours = tst_hours if (tst_hours is not None and np.isfinite(tst_hours) and tst_hours > 0) else recording_hours

    if (not np.isfinite(ref_hours)) or ref_hours <= 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    # 1. Event Detection
    binary = (arousal_signal > 0).astype(int)
    diff   = np.diff(binary, prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends   = np.where(diff == -1)[0]
    n_arousals = len(starts)

    # 2. Base Index and Density
    arousal_index = n_arousals / ref_hours
    arousal_density = float(np.mean(binary))

    # 3. Duration and Intervals
    mean_dur, median_dur, max_dur, std_dur = 0.0, 0.0, 0.0, 0.0
    mean_iai = 0.0
    if n_arousals > 0:
        durations_sec = (ends - starts) / AROUSAL_FS
        mean_dur   = float(np.mean(durations_sec))
        median_dur = float(np.median(durations_sec))
        max_dur    = float(np.max(durations_sec))
        std_dur    = float(np.std(durations_sec))
        
        if n_arousals > 1:
            # Inter-Arousal Interval: from end of one to start of next
            intervals_samples = starts[1:] - ends[:-1]
            mean_iai = float(np.mean(intervals_samples)) / AROUSAL_FS

    # 4. Stage-Specific Indices
    rem_ai, nrem_ai, rem_nrem_ratio = np.nan, np.nan, np.nan
    if stage_signal is not None and len(stage_signal) > 0:
        # Resample stage signal to 2Hz to match arousal_signal
        # stages_2hz has length len(stage_signal)*60 (30s * 2Hz)
        stages_2hz = np.repeat(stage_signal, 60)
        limit = min(len(stages_2hz), len(arousal_signal))
        
        is_rem = (stages_2hz[:limit] == 4)  # STAGE_REM
        is_nrem = np.isin(stages_2hz[:limit], [1, 2, 3])
        
        rem_hours = np.sum(is_rem) / (AROUSAL_FS * 3600.0)
        nrem_hours = np.sum(is_nrem) / (AROUSAL_FS * 3600.0)
        
        if rem_hours > 0.05:
            n_rem = np.sum(np.diff(binary[:limit][is_rem], prepend=0) == 1)
            rem_ai = n_rem / rem_hours
        if nrem_hours > 0.05:
            n_nrem = np.sum(np.diff(binary[:limit][is_nrem], prepend=0) == 1)
            nrem_ai = n_nrem / nrem_hours
        
        if np.isfinite(rem_ai) and np.isfinite(nrem_ai) and nrem_ai > 0:
            rem_nrem_ratio = rem_ai / nrem_ai

    tst_minutes = ref_hours * 60.0
    frag_index = n_arousals / tst_minutes if tst_minutes > 0 else 0.0

    return np.array([
        arousal_index,    # [0]
        arousal_density,  # [1]
        mean_dur,         # [2]
        median_dur,       # [3]
        max_dur,          # [4]
        std_dur,          # [5]
        float(n_arousals),# [6]
        frag_index,       # [7]
        # New features
        rem_ai,           # [8]
        nrem_ai,          # [9]
        rem_nrem_ratio,   # [10]
        mean_iai,         # [11]
    ], dtype=np.float32)
