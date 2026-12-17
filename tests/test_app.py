from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def test_app_runs_on_synthetic_default():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.columns) >= 4


def test_app_survives_extreme_settings():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[1].set_value("None").run()           # filter method
    assert not at.exception
    at.sidebar.radio[1].set_value("Baseline removal").run()
    assert not at.exception


def test_app_each_filter_design_runs():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for label in ("Chebyshev I", "Bessel", "Butterworth"):
        at.sidebar.selectbox[0].set_value(label).run()
        assert not at.exception, label
