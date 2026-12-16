import numpy as np
from ppg_dashboard.dsp.synthetic import make_ppg


def test_length_and_rate():
    s = make_ppg(duration=15, fs=250)
    assert len(s.signal) == 15 * 250 and s.fs == 250


def test_true_hr_close_to_requested():
    s = make_ppg(hr_bpm=72, hrv_frac=0.0)
    assert abs(s.hr_bpm - 72) < 1.0


def test_defaults_are_clean():
    s = make_ppg()
    assert np.allclose(s.signal, s.clean)


def test_drift_adds_low_frequency_energy():
    s = make_ppg(drift_amp=1.0)
    assert not np.allclose(s.signal, s.clean)


def test_seed_is_reproducible():
    a = make_ppg(noise_std=0.1, n_spikes=3, seed=5).signal
    b = make_ppg(noise_std=0.1, n_spikes=3, seed=5).signal
    assert np.array_equal(a, b)
