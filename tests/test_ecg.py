import numpy as np
import pytest

from ppg_dashboard.dsp.ecg import detect_r_peaks, qrs_feature
from ppg_dashboard.dsp.filters import bandpass, notch
from ppg_dashboard.dsp.hrv import intervals_ms, rmssd, sdnn
from ppg_dashboard.dsp.peaks import heart_rate_bpm
from ppg_dashboard.dsp.synthetic_ecg import make_ecg

TRIM = 1.0


def _score(s, idx, tol=0.05):
    det = idx / s.fs
    det = det[(det >= TRIM) & (det <= s.t[-1] - TRIM)]
    tb = s.beat_times[(s.beat_times >= TRIM) & (s.beat_times <= s.t[-1] - TRIM)]
    hits = sum(bool(np.any(np.abs(det - b) <= tol)) for b in tb)
    return hits / len(det), hits / len(tb)


def _clean_up(s):
    return notch(bandpass(s.signal, s.fs, 0.5, 40.0), s.fs, 50.0)


# ---------------------------------------------------------------- synthetic
def test_synthetic_ecg_has_requested_rate_and_r_peaks_at_beat_times():
    s = make_ecg(hr_bpm=72, seed=1)
    assert s.hr_bpm == pytest.approx(72, abs=4)
    i = int(round(s.beat_times[3] * s.fs))
    assert s.clean[i] == pytest.approx(s.clean[i - 10:i + 10].max(), rel=1e-3)   # R is the local max


def test_synthetic_ecg_inverted_flips_sign():
    a, b = make_ecg(seed=2), make_ecg(seed=2, inverted=True)
    np.testing.assert_allclose(a.signal, -b.signal)


# ---------------------------------------------------------------- notch
def test_notch_removes_50hz_and_keeps_the_rest():
    fs = 250.0
    t = np.arange(0, 10, 1 / fs)
    keep = np.sin(2 * np.pi * 10 * t)
    x = keep + np.sin(2 * np.pi * 50 * t)
    y = notch(x, fs, 50.0)
    core = slice(250, -250)
    assert np.std(y[core] - keep[core]) < 0.05


def test_notch_rejects_bad_frequency():
    with pytest.raises(ValueError):
        notch(np.zeros(100), 250.0, freq=130.0)


# ---------------------------------------------------------------- detection
def test_detects_every_beat_on_clean_signal():
    s = make_ecg(seed=3)
    prec, rec = _score(s, detect_r_peaks(s.signal, s.fs))
    assert prec == 1.0 and rec == 1.0


@pytest.mark.parametrize("hr", [45, 72, 110, 150])
def test_heart_rate_recovered_through_drift_mains_noise(hr):
    s = make_ecg(hr_bpm=hr, drift_amp=1.0, mains_amp=0.2, noise_std=0.05, seed=4)
    idx = detect_r_peaks(_clean_up(s), s.fs)
    inside = idx[(idx / s.fs >= TRIM) & (idx / s.fs <= s.t[-1] - TRIM)]
    assert heart_rate_bpm(inside, s.fs) == pytest.approx(s.hr_bpm, abs=2.0)
    prec, rec = _score(s, idx)
    assert prec >= 0.95 and rec >= 0.95


def test_works_when_lead_is_upside_down():
    s = make_ecg(inverted=True, drift_amp=1.0, noise_std=0.05, seed=5)
    prec, rec = _score(s, detect_r_peaks(_clean_up(s), s.fs))
    assert prec >= 0.95 and rec >= 0.95


def test_spikes_can_fool_the_detector():
    """Teaching point: a sharp spike looks like a QRS. Filtering cannot fix this."""
    s = make_ecg(n_spikes=6, spike_amp=3.0, seed=6)
    prec, _ = _score(s, detect_r_peaks(_clean_up(s), s.fs))
    assert prec < 1.0


def test_return_details_gives_feature_and_threshold():
    s = make_ecg(seed=7)
    idx, feat, thr = detect_r_peaks(s.signal, s.fs, return_details=True)
    assert len(feat) == len(s.signal) and thr > 0 and np.all(feat[idx] >= thr)
    np.testing.assert_allclose(qrs_feature(s.signal, s.fs), feat)


def test_flat_signal_gives_no_beats():
    assert len(detect_r_peaks(np.zeros(2000), 250.0)) == 0


# ---------------------------------------------------------------- hrv
def test_hrv_known_values():
    rr = np.array([800.0, 820.0, 800.0, 820.0])
    assert rmssd(rr) == pytest.approx(20.0)
    assert sdnn(rr) == pytest.approx(np.std(rr, ddof=1))
    assert rmssd(np.array([800.0, 800.0, 800.0])) == 0.0
    assert np.isnan(rmssd(np.array([800.0, 810.0])))     # too few intervals


def test_intervals_ms():
    np.testing.assert_allclose(intervals_ms([0, 200, 400], 250.0), [800.0, 800.0])
