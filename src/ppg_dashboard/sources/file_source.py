"""Load a signal from a table (CSV). The API source will return the same Signal later."""
import pandas as pd

from .signal import Signal


def numeric_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def signal_from_dataframe(df: pd.DataFrame, column, fs: float,
                          name: str = "uploaded", modality: str = "ppg") -> Signal:
    if column not in df.columns:
        raise ValueError(f"Column {column!r} not found.")
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) < 2 * fs:
        raise ValueError(f"Too short: {len(values)} samples is under 2 s at {fs} Hz.")
    return Signal(values, float(fs), name, modality)
