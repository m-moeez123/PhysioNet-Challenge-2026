"""
src/features/apnea_features.py
================================
Extracts respiratory event features from CAISR (automated) annotations.

LEARNING NOTE – Respiratory Events and Cognitive Impairment:
  Sleep-disordered breathing (SDB) is one of the most studied risk factors
  for cognitive decline. Mechanisms include:
  1. Chronic intermittent hypoxia: Reduced oxygen during apnea → neuronal
     stress, hippocampal damage, and oxidative damage to brain cells.
  2. Sleep fragmentation: Apneas cause arousals that disrupt restorative sleep
     (N3/REM), impairing memory consolidation.
  3. Vascular effects: SDB causes hypertension and endothelial dysfunction,
     increasing cerebrovascular disease risk → vascular dementia.
  4. Central apneas specifically: Indicate disrupted autonomic control
     from the brainstem, suggesting early neurological dysfunction.

CAISR Respiratory Classes (1-second resolution):
  0 = No Event
  1 = Obstructive Apnea (OA): Airflow blockage with chest/abdominal effort
  2 = Central Apnea (CA): No airflow AND no breathing effort (neurological)
  3 = Mixed Apnea (MA): Starts central, becomes obstructive
  4 = Hypopnea (HY): Partial reduction in airflow ≥ 10 seconds
  5 = RERA: Respiratory Effort-Related Arousal (sub-apneic event)

Key Derived Metrics:
  - AHI (Apnea-Hypopnea Index): #(Apneas+Hypopneas) per hour of sleep.
    Severity: Mild=5–15, Moderate=15–30, Severe>30 events/hour.
  - CAI (Central Apnea Index): #Central apneas per hour.
    CAI > 5 → may indicate Cheyne-Stokes or neurogenic breathing.

Output vector (12 features):
  [0]  AHI          - Apnea-Hypopnea Index (events/hour)
  [1]  OAI          - Obstructive Apnea Index (events/hour)
  [2]  CAI          - Central Apnea Index (events/hour)   ← KEY for neurodegeneration
  [3]  MAI          - Mixed Apnea Index (events/hour)
  [4]  HI           - Hypopnea Index (events/hour)
  [5]  RERA_I       - RERA Index (events/hour)
  [6]  Total Resp Events (count)
  [7]  Mean Apnea Duration (seconds)
  [8]  Max Apnea Duration (seconds)
  [9]  Std Apnea Duration (seconds)
  [10] % Recording with Any Respiratory Event
  [11] Obstructive Fraction (OA / (OA + CA + MA), indicates airway vs. neural)
"""

import numpy as np

# CAISR class codes (1-second resolution)
RESP_NONE = 0
RESP_OA   = 1
RESP_CA   = 2
RESP_MA   = 3
RESP_HY   = 4
RESP_RERA = 5

# Apneas = OA + CA + MA (not HY or RERA)
APNEA_CLASSES = {RESP_OA, RESP_CA, RESP_MA}


def _count_events_per_hour(signal: np.ndarray, event_classes: set,
                            total_hours: float) -> float:
    """
    Counts discrete events (continuous event blocks) of given classes per hour.

    WHY: We count events (onset of each block), not seconds, because a 30-second
    apnea counts as 1 event clinically, not 30 events.
    """
    if len(signal) == 0 or total_hours <= 0:
        return 0.0
    binary = np.isin(signal, list(event_classes)).astype(int)
    # Rising edge = start of a new event block (0→1 transition)
    diff = np.diff(binary, prepend=0)
    n_events = np.count_nonzero(diff == 1)
    return n_events / total_hours


def _get_event_durations(signal: np.ndarray,
                          event_classes: set) -> np.ndarray:
    """
    Returns an array of individual event durations (in seconds, at 1Hz resolution).

    WHY: Duration statistics capture whether events are brief or prolonged.
    Prolonged apneas cause deeper hypoxic dips → more brain damage.
    """
    binary = np.isin(signal, list(event_classes)).astype(int)
    diff = np.diff(binary, prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends   = np.where(diff == -1)[0]
    durations = ends - starts   # In seconds (1Hz signal)
    return durations


def extract_apnea_features(resp_signal: np.ndarray,
                            tst_hours: float = None,
                            stage_signal: np.ndarray = None) -> np.ndarray:
    """
    Extracts respiratory event features, including stage-specific indices.

    Args:
        resp_signal (np.ndarray): 1D array at 1Hz (CAISR event codes).
        tst_hours (float): Total sleep time in hours.
        stage_signal (np.ndarray): 1D array of 30s epoch labels.
                                   0=W, 1=N1, 2=N2, 3=N3, 4=REM.

    Returns:
        np.ndarray: Feature vector of length 16.
    """
    OUT_DIM = 16
    if resp_signal is None or len(resp_signal) == 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    # Use total recording hours if TST not provided
    if tst_hours is None or (not np.isfinite(tst_hours)) or tst_hours <= 0:
        tst_hours = len(resp_signal) / 3600.0

    if (not np.isfinite(tst_hours)) or tst_hours <= 0:
        return np.full(OUT_DIM, np.nan, dtype=np.float32)

    # 1. Base Indices
    ahi  = _count_events_per_hour(resp_signal, APNEA_CLASSES | {RESP_HY}, tst_hours)
    oai  = _count_events_per_hour(resp_signal, {RESP_OA}, tst_hours)
    cai  = _count_events_per_hour(resp_signal, {RESP_CA}, tst_hours)
    mai  = _count_events_per_hour(resp_signal, {RESP_MA}, tst_hours)
    hi   = _count_events_per_hour(resp_signal, {RESP_HY}, tst_hours)
    rera_i = _count_events_per_hour(resp_signal, {RESP_RERA}, tst_hours)

    # 2. Total Count and Duration
    durations = _get_event_durations(resp_signal, APNEA_CLASSES | {RESP_HY})
    if len(durations) > 0:
        mean_dur = float(np.mean(durations))
        max_dur  = float(np.max(durations))
        std_dur  = float(np.std(durations))
        cum_dur  = float(np.sum(durations))
    else:
        mean_dur = max_dur = std_dur = cum_dur = 0.0

    # 3. Fraction and Obstructive Balance
    event_frac = float(np.mean(resp_signal != RESP_NONE))
    n_oa = np.sum(resp_signal == RESP_OA)
    n_ca = np.sum(resp_signal == RESP_CA)
    n_ma = np.sum(resp_signal == RESP_MA)
    denom = n_oa + n_ca + n_ma
    obstructive_frac = float(n_oa / denom) if denom > 0 else 0.0

    # 4. Stage-Specific AHI
    # We map 30s epochs into the 1Hz resp_signal to find events in REM vs NREM.
    rem_ahi, nrem_ahi, rem_nrem_ratio = np.nan, np.nan, np.nan
    if stage_signal is not None and len(stage_signal) > 0:
        # Resample stage signal to 1Hz to match resp_signal
        # stages_1hz has length len(stage_signal)*30
        stages_1hz = np.repeat(stage_signal, 30)
        limit = min(len(stages_1hz), len(resp_signal))
        
        is_rem = (stages_1hz[:limit] == 4)  # STAGE_REM
        is_nrem = np.isin(stages_1hz[:limit], [1, 2, 3]) # STAGE_N1, N2, N3
        
        rem_hours = np.sum(is_rem) / 3600.0
        nrem_hours = np.sum(is_nrem) / 3600.0
        
        if rem_hours > 0.05: # At least 3 minutes of REM
            rem_ahi = _count_events_per_hour(resp_signal[:limit][is_rem], 
                                              APNEA_CLASSES | {RESP_HY}, rem_hours)
        if nrem_hours > 0.05:
            nrem_ahi = _count_events_per_hour(resp_signal[:limit][is_nrem], 
                                               APNEA_CLASSES | {RESP_HY}, nrem_hours)
        
        if nrem_ahi > 0:
            rem_nrem_ratio = rem_ahi / nrem_ahi

    return np.array([
        ahi,             # [0]
        oai,             # [1]
        cai,             # [2]
        mai,             # [3]
        hi,              # [4]
        rera_i,          # [5]
        len(durations),  # [6] Total count
        mean_dur,        # [7]
        max_dur,         # [8]
        std_dur,         # [9]
        event_frac,      # [10]
        obstructive_frac,# [11]
        # New features
        cum_dur,         # [12]
        rem_ahi,         # [13]
        nrem_ahi,        # [14]
        rem_nrem_ratio,  # [15]
    ], dtype=np.float32)
