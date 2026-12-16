"""Beat detection. YOUR PART: implement detect_peaks."""
import numpy as np


def detect_peaks(x: np.ndarray, fs: float,
                 min_hr_bpm: float = 40.0, max_hr_bpm: float = 180.0) -> np.ndarray:
    """Return sample indices of systolic peaks.

    Hints:
      - scipy.signal.find_peaks(x, distance=..., prominence=...)
      - distance: no two beats can be closer than 60 / max_hr_bpm seconds (convert to samples)
      - prominence: how far a peak stands out from its surroundings. Start with a fraction
        of the signal's spread (e.g. 0.3 * np.std(x)) and see what breaks.
    """
    raise NotImplementedError


def heart_rate_bpm(peak_idx: np.ndarray, fs: float) -> float:
    """Mean heart rate from peak sample indices.

    Think about: mean of intervals vs median of intervals. Which survives one missed beat?
    """
    raise NotImplementedError
