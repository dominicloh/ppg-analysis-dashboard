"""Filters. YOUR PART: implement the functions below.

Read docs/01-filters.md first. Run `pytest tests/test_filters.py` as you go:
tests are skipped until a function stops raising NotImplementedError.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import bessel, butter, cheby1, iirnotch, sosfilt, sosfiltfilt, tf2sos


DESIGNS = {
    "butter": "Butterworth",
    "cheby1": "Chebyshev I",
    "bessel": "Bessel",
}


def design_sos(fs: float, low: float, high: float, order: int = 2,
               design: str = "butter", ripple_db: float = 1.0) -> np.ndarray:
    """Design a bandpass as second-order sections (SOS).

    The three families trade passband flatness, sharpness and pulse shape:
      butter  maximally flat in the passband, moderate sharpness. A safe default.
      cheby1  steeper roll-off once the order is 3 or more, in exchange for passband
              ripple of up to `ripple_db` dB. Its edge is where the gain leaves that
              ripple band, so its -3 dB point lands slightly outside the number you set
              (about 8.4 Hz for an 8 Hz edge at order 4). At order 2 it is no sharper.
      bessel  gentlest roll-off and the least flat passband, but it delays all
              frequencies by nearly the same amount (flat group delay), so a causal
              (real-time) Bessel distorts the pulse shape least.
    """
    if design not in DESIGNS:
        raise ValueError(f"Unknown design {design!r}. Choose from {list(DESIGNS)}.")
    nyquist = fs / 2.0
    if not (0 < low < high < nyquist):
        raise ValueError(
            f"Need 0 < low < high < fs/2. Got low={low}, high={high}, fs/2={nyquist}."
        )
    band = [low, high]
    if design == "butter":
        return butter(order, band, btype="bandpass", fs=fs, output="sos")
    if design == "cheby1":
        return cheby1(order, ripple_db, band, btype="bandpass", fs=fs, output="sos")
    return bessel(order, band, btype="bandpass", fs=fs, output="sos", norm="phase")


def bandpass(x: np.ndarray, fs: float, low: float, high: float,
             order: int = 2, zero_phase: bool = True,
             design: str = "butter", ripple_db: float = 1.0) -> np.ndarray:
    """Bandpass: keeps frequencies between `low` and `high` (Hz).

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
    design     "butter", "cheby1" or "bessel" (see design_sos).
    ripple_db  passband ripple for cheby1 only.
    """
    x = np.asarray(x, dtype=float)
    # "sos" = second-order sections: the filter is split into small 2nd-order pieces,
    # which stays numerically stable at low cutoffs like 0.5 Hz.
    sos = design_sos(fs, low, high, order, design, ripple_db)

    if zero_phase:
        # Running forward AND backward applies the filter twice, so the effective
        # order doubles and the gain at each cut-off edge is about -6 dB, not -3 dB.
        # It also cancels the phase differences, which removes most of what makes
        # Bessel special. Bessel matters most when zero_phase is False.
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


def notch(x, fs, freq=50.0, q=30.0, zero_phase=True):
    """Remove one narrow frequency (e.g. 50 Hz mains) and leave everything else alone.

    q sets how narrow the notch is: bandwidth = freq / q. A higher q cuts a thinner slice
    (less damage to the ECG, but a hum that drifts slightly in frequency slips past).
    """
    if not 0 < freq < fs / 2:
        raise ValueError(f"notch frequency must satisfy 0 < freq < {fs / 2:g} Hz")
    sos = tf2sos(*iirnotch(freq, q, fs))
    return sosfiltfilt(sos, x) if zero_phase else sosfilt(sos, x)
