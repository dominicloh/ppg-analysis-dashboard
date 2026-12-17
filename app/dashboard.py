"""Signal analysis dashboard. Run with:  streamlit run app/dashboard.py

Two pages (PPG and ECG), toggled from the navigation at the top of the page.
Everything is processed in memory. Uploaded files are not saved anywhere.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))                    # common.py, views/
sys.path.insert(0, str(APP_DIR.parent / "src"))     # ppg_dashboard package

import streamlit as st

from common import inject_css
from views import ecg, ppg

st.set_page_config(page_title="Signal Analysis", layout="wide")
inject_css()

pages = [
    st.Page(ppg.render, title="PPG", url_path="ppg", default=True),
    st.Page(ecg.render, title="ECG", url_path="ecg"),
]
try:
    page = st.navigation(pages, position="top")
except TypeError:                                   # older Streamlit: no top navigation
    page = st.navigation(pages)
page.run()
