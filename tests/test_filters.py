import numpy as np
import pytest
from scipy.signal import welch

from ppg_dashboard.dsp.filters import bandpass, remove_baseline
from ppg_dashboard.dsp.synthetic import make_ppg


def band_power(x, fs, lo, hi):
    f, p = welch(x, fs=fs, nperseg=min(len(x), 1024))
    return p[(f >= lo) & (f < hi)].sum()


def call_or_skip(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip(f"{fn.__name__} not implemented yet")


def test_bandpass_removes_drift_and_keeps_heartbeat():
    s = make_ppg(drift_amp=1.0, drift_hz=0.1, noise_std=0.05, seed=1)
    y = call_or_skip(bandpass, s.signal, s.fs, 0.5, 8.0)
    assert band_power(y, s.fs, 0.0, 0.3) < 0.05 * band_power(s.signal, s.fs, 0.0, 0.3)
    hr_hz = s.hr_bpm / 60
    assert band_power(y, s.fs, hr_hz - 0.2, hr_hz + 0.2) > 0.5 * band_power(
        s.signal, s.fs, hr_hz - 0.2, hr_hz + 0.2)


def test_bandpass_attenuates_mains():
    s = make_ppg(mains_amp=0.3)
    y = call_or_skip(bandpass, s.signal, s.fs, 0.5, 8.0)
    assert band_power(y, s.fs, 45, 55) < 0.01 * band_power(s.signal, s.fs, 45, 55)


def test_remove_baseline_flattens_drift():
    s = make_ppg(drift_amp=1.0, drift_hz=0.1)
    y = call_or_skip(remove_baseline, s.signal, s.fs)
    assert band_power(y, s.fs, 0.0, 0.3) < 0.2 * band_power(s.signal, s.fs, 0.0, 0.3)
