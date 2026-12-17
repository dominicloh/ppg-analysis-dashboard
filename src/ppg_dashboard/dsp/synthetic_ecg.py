"""Synthetic ECG generator (single lead, like a hand-to-hand lead I).

Like synthetic.py for PPG: a fake recording where the true R-peak times are known, so
filters and the QRS detector can be checked against a right answer.

Model, per beat: five Gaussian bumps for the P, Q, R, S and T waves. The wave timings
shrink a little at faster heart rates (as in real hearts), then we add the usual problems:
baseline drift and breathing, 50 Hz mains, white noise, muscle (EMG) noise and spikes.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class SyntheticECG:
    t: np.ndarray            # time axis in seconds
    fs: float                # sampling rate in Hz
    clean: np.ndarray        # heartbeats only: the ideal output of a perfect filter
    signal: np.ndarray       # clean + drift + mains + noise + spikes (what you analyse)
    beat_times: np.ndarray   # true R-peak times in seconds
    hr_bpm: float            # true mean heart rate from the beat times


# (offset from R peak in s, amplitude as fraction of R, width sigma in s)
_WAVES = {
    "P": (-0.18, 0.15, 0.040),
    "Q": (-0.030, -0.12, 0.011),
    "R": (0.0, 1.0, 0.012),
    "S": (0.030, -0.25, 0.013),
    "T": (0.26, 0.30, 0.060),
}


def make_ecg(
    duration: float = 15.0,
    fs: float = 250.0,
    hr_bpm: float = 72.0,
    hrv_frac: float = 0.03,
    r_amp: float = 1.0,
    drift_amp: float = 0.0,
    drift_hz: float = 0.15,
    mains_amp: float = 0.0,
    mains_hz: float = 50.0,
    noise_std: float = 0.0,
    emg_std: float = 0.0,
    n_spikes: int = 0,
    spike_amp: float = 2.0,
    inverted: bool = False,
    seed: int = 0,
) -> SyntheticECG:
    """Generate a synthetic ECG. Everything defaults to OFF so you add one problem at a time.

    r_amp:    R-wave height (mV-ish). Hand-to-hand ECGs are often smaller than chest ECGs.
    emg_std:  muscle noise, which sits at about 20-100 Hz and so overlaps the ECG band.
    inverted: flip polarity (a hand-to-hand lead can come out upside down).
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    t = np.arange(n) / fs

    mean_rr = 60.0 / hr_bpm
    beats = []
    bt = 0.5
    while bt < duration - 0.5:
        beats.append(bt)
        bt += mean_rr * (1.0 + hrv_frac * rng.standard_normal())
    beat_times = np.array(beats)

    # Wave timings scale with sqrt(RR): faster heart, tighter beat
    scale = np.sqrt(mean_rr / 0.83)
    clean = np.zeros(n)
    for b in beat_times:
        for off, amp, sig in _WAVES.values():
            clean += r_amp * amp * np.exp(-0.5 * ((t - (b + off * scale)) / (sig * scale)) ** 2)

    signal = clean.copy()
    if drift_amp:
        signal += drift_amp * np.sin(2 * np.pi * drift_hz * t + 0.5)
        signal += 0.4 * drift_amp * np.sin(2 * np.pi * 0.05 * t + 2.0)
    if mains_amp:
        signal += mains_amp * np.sin(2 * np.pi * mains_hz * t)
    if noise_std:
        signal += noise_std * rng.standard_normal(n)
    if emg_std:
        hi = min(90.0, 0.9 * fs / 2)
        sos = butter(2, [20.0, hi], btype="band", fs=fs, output="sos")
        emg = sosfiltfilt(sos, rng.standard_normal(n))
        signal += emg_std * emg / np.std(emg)
    for _ in range(n_spikes):
        centre = rng.uniform(0.5, duration - 0.5)
        signal += spike_amp * np.exp(-0.5 * ((t - centre) / 0.01) ** 2) * rng.choice([-1, 1])

    if inverted:
        clean, signal = -clean, -signal
    true_hr = 60.0 / float(np.mean(np.diff(beat_times)))
    return SyntheticECG(t, fs, clean, signal, beat_times, true_hr)
