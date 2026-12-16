"""Synthetic PPG generator.

A fake recording where we KNOW the truth (beat times, heart rate, what noise was
added). Use it to check every filter and detector against a known answer before
trusting them on real kiosk scans.

Model, per beat: a systolic Gaussian pulse plus a smaller, later Gaussian for the
diastolic / dicrotic bump. On top of that we can add the problems seen in real scans:
baseline drift, breathing, mains interference, random noise and sharp spikes.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticPPG:
    t: np.ndarray            # time axis in seconds
    fs: float                # sampling rate in Hz
    clean: np.ndarray        # cardiac pulses only: the ideal output of a perfect filter
    signal: np.ndarray       # clean + drift + breathing + noise + spikes (what you analyse)
    beat_times: np.ndarray   # true systolic peak times in seconds
    hr_bpm: float            # true mean heart rate from the beat times
    resp_rate_bpm: float     # true breathing rate used (0 if none)


def make_ppg(
    duration: float = 15.0,
    fs: float = 250.0,
    hr_bpm: float = 72.0,
    hrv_frac: float = 0.03,
    drift_amp: float = 0.0,
    drift_hz: float = 0.1,
    resp_rate_bpm: float = 0.0,
    resp_baseline_amp: float = 0.2,
    resp_am_depth: float = 0.1,
    noise_std: float = 0.0,
    mains_amp: float = 0.0,
    mains_hz: float = 50.0,
    n_spikes: int = 0,
    spike_amp: float = 3.0,
    seed: int = 0,
) -> SyntheticPPG:
    """Generate a synthetic PPG. Everything defaults to OFF so you add one problem at a time.

    hrv_frac: beat-to-beat interval jitter as a fraction of the mean interval.
    resp_*:   breathing shows up as baseline wander AND as amplitude modulation.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    t = np.arange(n) / fs

    # Beat times with a little interval jitter (so HRV is not exactly zero)
    mean_rr = 60.0 / hr_bpm
    beats = []
    bt = 0.4
    while bt < duration - 0.3:
        beats.append(bt)
        bt += mean_rr * (1.0 + hrv_frac * rng.standard_normal())
    beat_times = np.array(beats)

    # Breathing modulates pulse amplitude; build it as a function of time first
    resp_hz = resp_rate_bpm / 60.0
    am = 1.0 + (resp_am_depth * np.sin(2 * np.pi * resp_hz * t) if resp_rate_bpm else 0.0)

    # Sum of pulses: systolic Gaussian + smaller, later diastolic Gaussian
    clean = np.zeros(n)
    for b in beat_times:
        clean += np.exp(-0.5 * ((t - b) / 0.06) ** 2)
        clean += 0.35 * np.exp(-0.5 * ((t - (b + 0.28)) / 0.09) ** 2)
    clean = clean * am

    signal = clean.copy()
    if drift_amp:
        signal += drift_amp * np.sin(2 * np.pi * drift_hz * t + 0.5)
    if resp_rate_bpm:
        signal += resp_baseline_amp * np.sin(2 * np.pi * resp_hz * t + 1.0)
    if mains_amp:
        signal += mains_amp * np.sin(2 * np.pi * mains_hz * t)
    if noise_std:
        signal += noise_std * rng.standard_normal(n)
    for _ in range(n_spikes):
        centre = rng.uniform(0.5, duration - 0.5)
        signal += spike_amp * np.exp(-0.5 * ((t - centre) / 0.01) ** 2) * rng.choice([-1, 1])

    true_hr = 60.0 / float(np.mean(np.diff(beat_times)))
    return SyntheticPPG(t, fs, clean, signal, beat_times, true_hr, resp_rate_bpm)
