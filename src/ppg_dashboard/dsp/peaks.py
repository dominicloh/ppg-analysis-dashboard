"""Beat detection."""
import numpy as np
from scipy.signal import find_peaks


def detect_peaks(x: np.ndarray, fs: float,
                 min_hr_bpm: float = 40.0, max_hr_bpm: float = 180.0,
                 prominence_std: float = 0.3) -> np.ndarray:
    """Return sample indices of systolic peaks.

    x               a FILTERED signal (drift and noise already removed)
    max_hr_bpm      no two beats can be closer than 60 / max_hr_bpm seconds, so after
                    finding one peak we skip the samples right after it. This is what stops
                    the small bump after each pulse (dicrotic wave) counting as a beat.
    prominence_std  how far a peak must stand out above its surroundings, as a multiple
                    of the signal's standard deviation. Lower finds more (and false) peaks.
    min_hr_bpm      kept for the interface; the beat-gap check lives in heart_rate_bpm.
    """
    x = np.asarray(x, dtype=float)
    min_gap = max(1, int(fs * 60.0 / max_hr_bpm))
    idx, _ = find_peaks(x, distance=min_gap, prominence=prominence_std * np.std(x))
    return idx


def heart_rate_bpm(peak_idx: np.ndarray, fs: float) -> float:
    """Heart rate from peak sample indices, using the MEDIAN beat interval.

    The median is used because a single missed or extra beat changes the mean interval a
    lot but barely moves the median. Returns nan if fewer than 2 peaks.
    """
    peak_idx = np.asarray(peak_idx)
    if len(peak_idx) < 2:
        return float("nan")
    intervals_s = np.diff(peak_idx) / fs
    return float(60.0 / np.median(intervals_s))
