"""Time-domain heart-rate variability from beat-to-beat intervals.

With a 15 s scan you get ~15 beats, so these numbers are "ultra-short" HRV: indicative
only, and much noisier than a 5-minute recording. Frequency-domain HRV (LF/HF) is not
attempted: 15 s cannot resolve it.
"""
import numpy as np


def intervals_ms(peak_idx, fs):
    """Beat-to-beat intervals in milliseconds from peak sample indices."""
    return np.diff(np.asarray(peak_idx)) / fs * 1000.0


def sdnn(rr_ms):
    """Standard deviation of intervals: overall variability (ms)."""
    rr = np.asarray(rr_ms, dtype=float)
    return float(np.std(rr, ddof=1)) if len(rr) >= 2 else float("nan")


def rmssd(rr_ms):
    """Root mean square of successive differences: short-term, beat-to-beat variability (ms)."""
    rr = np.asarray(rr_ms, dtype=float)
    return float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 3 else float("nan")
