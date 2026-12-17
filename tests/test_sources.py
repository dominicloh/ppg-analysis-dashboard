import numpy as np
import pandas as pd
import pytest

from ppg_dashboard.sources.file_source import numeric_columns, signal_from_dataframe


def test_loads_numeric_column():
    df = pd.DataFrame({"label": ["a"] * 600, "ppg": np.arange(600.0)})
    assert numeric_columns(df) == ["ppg"]
    sig = signal_from_dataframe(df, "ppg", fs=250)
    assert len(sig.samples) == 600 and sig.duration == pytest.approx(2.4)


def test_rejects_too_short_and_missing_column():
    df = pd.DataFrame({"ppg": np.arange(100.0)})
    with pytest.raises(ValueError):
        signal_from_dataframe(df, "ppg", fs=250)
    with pytest.raises(ValueError):
        signal_from_dataframe(df, "nope", fs=250)
