"""ECG R-peak detection: a simplified Pan-Tompkins pipeline.

Why not just find_peaks on the ECG like we did for PPG? Because the ECG has other bumps (P and
T waves, noise) and the baseline moves. The QRS complex is special: it is the steepest and
narrowest part of the beat. So instead of looking for the tallest point, we build a "QRS
energy" signal that is only large where the signal is steep and fast:

    1. bandpass 5-15 Hz   keep the frequencies where the QRS lives, drop P/T waves and drift
    2. derivative         steepness (a QRS has the steepest slopes in the beat)
    3. square             makes everything positive and boosts the big slopes over small ones
    4. moving average     smears each QRS into one smooth bump (~150 ms = QRS width)

Then find bumps, keep the ones that are big enough, and snap each back to the true R peak
in the (already filtered) ECG.
"""
import numpy as np
from scipy.signal import find_peaks

from ppg_dashboard.dsp.filters import bandpass


def qrs_feature(x, fs, band=(5.0, 15.0), window_s=0.15):
    """The 'QRS energy' signal described in the module docstring."""
    b = bandpass(x, fs, band[0], band[1], order=2, zero_phase=True)
    energy = np.gradient(b) ** 2
    w = max(1, int(round(window_s * fs)))
    return np.convolve(energy, np.ones(w) / w, mode="same")


def detect_r_peaks(x, fs, max_hr_bpm=200.0, threshold_frac=0.35, refine_s=0.08,
                   return_details=False):
    """Return sample indices of R peaks in an ECG (already filtered, any polarity).

    With return_details=True, returns (peaks, qrs_feature_signal, threshold) so the
    dashboard can plot what the detector actually "saw".

    threshold_frac: a bump counts as a heartbeat if it is at least this fraction of a
                    typical (90th percentile) QRS bump. Lower = more sensitive, more false beats.
    refine_s:       after finding a QRS bump, look this far either side for the largest
                    excursion of the ECG itself: that sample is the R peak.
    """
    x = np.asarray(x, dtype=float)
    feat = qrs_feature(x, fs)
    min_gap = max(1, int(fs * 60.0 / max_hr_bpm))
    cand, _ = find_peaks(feat, distance=min_gap)
    if len(cand) == 0:
        empty = np.array([], dtype=int)
        return (empty, feat, float("nan")) if return_details else empty
    typical = np.percentile(feat[cand], 90)
    threshold = threshold_frac * typical
    cand = cand[feat[cand] >= threshold]

    half = int(round(refine_s * fs))
    peaks = []
    for c in cand:
        lo, hi = max(0, c - half), min(len(x), c + half + 1)
        peaks.append(lo + int(np.argmax(np.abs(x[lo:hi]))))     # abs: works if the lead is upside down
    peaks = np.unique(peaks)
    # two candidates can refine to nearby samples: keep the later one only if far enough apart
    keep = [peaks[0]] if len(peaks) else []
    for p in peaks[1:]:
        if p - keep[-1] >= min_gap:
            keep.append(p)
    out = np.array(keep, dtype=int)
    return (out, feat, float(threshold)) if return_details else out
