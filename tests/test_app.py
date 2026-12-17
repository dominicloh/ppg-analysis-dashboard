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


PAGES = '''
import sys
sys.path.insert(0, r"{app}")
sys.path.insert(0, r"{src}")
from views import {page}
{page}.render()
'''


def _page_test(page):
    root = Path(APP).parents[1]
    code = PAGES.format(app=root / "app", src=root / "src", page=page)
    return AppTest.from_string(code, default_timeout=60)


def test_ecg_page_runs_on_synthetic_default():
    at = _page_test("ecg").run()
    assert not at.exception
    assert len(at.columns) >= 4
    assert "ECG" in at.title[0].value


def test_ecg_page_filters_designs_and_extremes():
    at = _page_test("ecg").run()
    for label in ("Chebyshev I", "Bessel", "Butterworth"):
        at.sidebar.selectbox[0].set_value(label).run()
        assert not at.exception, label
    at.sidebar.radio[1].set_value("None").run()
    assert not at.exception
    at.sidebar.radio[1].set_value("Bandpass").run()
    at.sidebar.checkbox[2].set_value(False).run()          # notch off
    assert not at.exception


def test_ecg_page_with_heavy_artefacts_does_not_crash():
    at = _page_test("ecg").run()
    for key, v in (("ecg_spikes", 6), ("ecg_emg", 0.3), ("ecg_noise", 0.3)):
        at.sidebar.slider(key=key).set_value(v).run()
        assert not at.exception, key
    at.sidebar.checkbox(key="ecg_inv").set_value(True).run()
    assert not at.exception


def test_navigation_entrypoint_has_both_pages():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "PPG" in at.title[0].value
