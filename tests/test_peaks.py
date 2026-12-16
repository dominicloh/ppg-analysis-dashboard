import numpy as np
import pytest

from ppg_dashboard.dsp.filters import bandpass
from ppg_dashboard.dsp.peaks import detect_peaks, heart_rate_bpm
from ppg_dashboard.dsp.synthetic import make_ppg


def call_or_skip(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip(f"{fn.__name__} not implemented yet")


def match(detected_t, true_t, tol=0.06):
    hits = sum(np.any(np.abs(detected_t - b) <= tol) for b in true_t)
    precision = hits / max(len(detected_t), 1)
    recall = hits / len(true_t)
    return precision, recall


def test_peaks_on_clean_signal():
    s = make_ppg()
    idx = call_or_skip(detect_peaks, s.signal, s.fs)
    p, r = match(idx / s.fs, s.beat_times)
    assert p > 0.95 and r > 0.95


def test_peaks_with_noise_and_drift_after_filtering():
    # Realistic order: filter first, then detect. Needs bandpass() implemented too.
    s = make_ppg(noise_std=0.08, drift_amp=1.0, mains_amp=0.1, seed=3)
    y = call_or_skip(bandpass, s.signal, s.fs, 0.5, 8.0)
    idx = call_or_skip(detect_peaks, y, s.fs)
    p, r = match(idx / s.fs, s.beat_times)
    assert p > 0.9 and r > 0.9


def test_heart_rate_estimate():
    s = make_ppg(hr_bpm=72)
    idx = call_or_skip(detect_peaks, s.signal, s.fs)
    assert abs(call_or_skip(heart_rate_bpm, idx, s.fs) - s.hr_bpm) < 3
