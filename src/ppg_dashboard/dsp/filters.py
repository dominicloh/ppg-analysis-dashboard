"""Filters. YOUR PART: implement the functions below.

Read docs/01-filters.md first. Run `pytest tests/test_filters.py` as you go:
tests are skipped until a function stops raising NotImplementedError.
"""
import numpy as np


def bandpass(x: np.ndarray, fs: float, low: float, high: float,
             order: int = 2, zero_phase: bool = True) -> np.ndarray:
    """Butterworth bandpass.

    Hints:
      - scipy.signal.butter(..., btype="bandpass", fs=fs, output="sos")
        (use SOS form: it stays numerically stable at low cutoffs like 0.5 Hz)
      - zero_phase=True  -> scipy.signal.sosfiltfilt  (no phase distortion, not causal)
        zero_phase=False -> scipy.signal.sosfilt      (causal, delays and distorts the pulse)
      - Why do the cutoffs need to be below fs/2? What happens if they are not?
    """
    raise NotImplementedError


def remove_baseline(x: np.ndarray, fs: float, window_s: float = 1.5) -> np.ndarray:
    """Subtract a slowly varying baseline (an alternative to a high-pass filter).

    Hints:
      - One option: subtract a moving median or moving average of about one heartbeat or longer
      - Too short a window eats the pulse itself. Try 0.5 s vs 1.5 s on a synthetic signal.
    """
    raise NotImplementedError
