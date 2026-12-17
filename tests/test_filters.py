import numpy as np
import pytest
from scipy.signal import welch

from ppg_dashboard.dsp.filters import DESIGNS, bandpass, design_sos, remove_baseline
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


def test_bandpass_rejects_cutoff_above_nyquist():
    s = make_ppg()
    with pytest.raises(ValueError):
        call_or_skip(bandpass, s.signal, s.fs, 0.5, 200.0)


def test_causal_filter_delays_the_pulse_but_zero_phase_does_not():
    s = make_ppg()
    zp = call_or_skip(bandpass, s.signal, s.fs, 0.5, 8.0, zero_phase=True)
    causal = call_or_skip(bandpass, s.signal, s.fs, 0.5, 8.0, zero_phase=False)
    sl = slice(int(2 * s.fs), int(12 * s.fs))   # ignore the filter's edge effects

    def lag(y):
        # shift (in samples) at which y best lines up with the clean signal
        shifts = range(-60, 61)
        scores = [np.dot(np.roll(y, -k)[sl], s.clean[sl]) for k in shifts]
        return list(shifts)[int(np.argmax(scores))]

    assert abs(lag(zp)) <= 3          # about 12 ms or less
    assert lag(causal) > abs(lag(zp))  # causal lags behind (about 12 ms at 0.5-8 Hz)


@pytest.mark.parametrize("design", list(DESIGNS))
def test_every_design_removes_drift_and_keeps_heartbeat(design):
    s = make_ppg(drift_amp=1.0, noise_std=0.05, seed=1)
    y = bandpass(s.signal, s.fs, 0.5, 8.0, design=design)
    assert band_power(y, s.fs, 0.0, 0.3) < 0.1 * band_power(s.signal, s.fs, 0.0, 0.3)
    hr_hz = s.hr_bpm / 60
    assert band_power(y, s.fs, hr_hz - 0.2, hr_hz + 0.2) > 0.5 * band_power(
        s.signal, s.fs, hr_hz - 0.2, hr_hz + 0.2)


def test_unknown_design_raises():
    with pytest.raises(ValueError):
        design_sos(250, 0.5, 8.0, design="nope")


def test_chebyshev_rolls_off_faster_than_butterworth_at_order_4():
    from scipy.signal import sosfreqz
    fs = 250
    gain = {}
    for d in ("butter", "cheby1"):
        w, h = sosfreqz(design_sos(fs, 0.5, 8.0, order=4, design=d), worN=4096, fs=fs)
        gain[d] = abs(h[np.argmin(abs(w - 16.0))])      # well above the upper edge
    assert gain["cheby1"] < gain["butter"]
