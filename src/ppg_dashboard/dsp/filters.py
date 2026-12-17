"""Filters. YOUR PART: implement the functions below.

Read docs/01-filters.md first. Run `pytest tests/test_filters.py` as you go:
tests are skipped until a function stops raising NotImplementedError.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt, sosfiltfilt


def bandpass(x: np.ndarray, fs: float, low: float, high: float,
             order: int = 2, zero_phase: bool = True) -> np.ndarray:
    """Butterworth bandpass: keeps frequencies between `low` and `high` (Hz).

    x          signal samples
    fs         sampling rate in Hz (250 for the kiosk)
    low, high  band edges in Hz. For PPG a starting point is 0.5 to 8.
    order      filter order PER EDGE. A bandpass of order 2 has 4 poles in total.
               Higher = sharper cut-off, but more ringing and more edge effects.
    zero_phase True  -> filter forward then backward (sosfiltfilt): no delay and no
                        phase distortion, so peaks stay where they really are.
                        Only possible on a recording you already have in full
                        (offline), because it uses the future samples.
               False -> filter forward only (sosfilt): works sample by sample, as a
                        real-time device must, but delays and reshapes the pulse.
    """
    x = np.asarray(x, dtype=float)
    nyquist = fs / 2.0
    if not (0 < low < high < nyquist):
        raise ValueError(
            f"Need 0 < low < high < fs/2. Got low={low}, high={high}, fs/2={nyquist}."
        )

    # Design the filter. "sos" = second-order sections: the filter is split into small
    # 2nd-order pieces, which stays numerically stable at low cutoffs like 0.5 Hz
    # (the plain b, a form can blow up there).
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")

    if zero_phase:
        # Running forward AND backward applies the filter twice, so the effective
        # order doubles and the gain at each cut-off edge is about -6 dB, not -3 dB.
        return sosfiltfilt(sos, x)
    return sosfilt(sos, x)


def remove_baseline(x: np.ndarray, fs: float, window_s: float = 1.5) -> np.ndarray:
    """Subtract a slowly varying baseline: a moving median over `window_s` seconds.

    The median follows the slow drift but ignores the short pulses, so subtracting it
    leaves the pulses. The window must be longer than one heartbeat, otherwise the
    baseline follows the pulses too and eats them. It does NOT remove high-frequency noise.
    """
    x = np.asarray(x, dtype=float)
    size = max(3, int(round(window_s * fs)) | 1)   # odd number of samples
    return x - median_filter(x, size=size, mode="nearest")
