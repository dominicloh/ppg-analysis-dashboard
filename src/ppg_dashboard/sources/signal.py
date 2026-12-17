"""The one shape every signal takes, wherever it came from."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Signal:
    samples: np.ndarray
    fs: float
    name: str = "signal"
    modality: str = "ppg"     # later: "ecg"

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.samples)) / self.fs

    @property
    def duration(self) -> float:
        return len(self.samples) / self.fs
