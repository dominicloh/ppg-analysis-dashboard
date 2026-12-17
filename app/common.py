"""Pieces shared by the PPG and ECG pages: look and feel, cards, plots, CSV loading."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.signal import sosfreqz, welch

from ppg_dashboard.dsp.filters import design_sos
from ppg_dashboard.sources.file_source import numeric_columns, signal_from_dataframe

TRIM_S = 1.0          # seconds at each end ignored in the numbers (filter edge effects)
INK, MUTED, ACCENT = "#1f1f1f", "#9a948b", "#c2410c"

CSS = """<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.card {background:#fff; border:1px solid #e7e2da; border-radius:14px; padding:18px 22px;}
.card .label {font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:#9a948b;}
.card .value {font-size:2.6rem; font-weight:600; line-height:1.15; color:#1f1f1f;}
.card .unit {font-size:.9rem; color:#9a948b; margin-left:.35rem;}
.card .note {font-size:.8rem; color:#9a948b;}
</style>"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def card(label, value, unit="", note=""):
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}<span class="unit">{unit}</span></div>'
            f'<div class="note">{note}</div></div>')


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:           # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def load_csv_signal(key, modality, default_fs=250.0):
    """Sidebar CSV upload -> Signal. Stops the page (with a message) if nothing usable yet."""
    up = st.sidebar.file_uploader("CSV file", type="csv", key=f"{key}_file")
    fs_in = st.sidebar.number_input("Sampling rate (Hz)", 10.0, 2000.0, default_fs, key=f"{key}_fs")
    if up is None:
        st.info("Upload a CSV with one column of samples, or switch to Synthetic.")
        st.stop()
    df = pd.read_csv(up)
    cols = numeric_columns(df)
    if not cols:
        st.error("No numeric columns found.")
        st.stop()
    col = st.sidebar.selectbox("Column", cols, key=f"{key}_col")
    try:
        return signal_from_dataframe(df, col, fs_in, name=up.name, modality=modality)
    except ValueError as e:
        st.error(str(e))
        st.stop()


def score_beats(det_t, true_t, duration, tol_s):
    """Precision and recall of detected beat times vs true ones, ignoring the edge bands."""
    tb = true_t[(true_t >= TRIM_S) & (true_t <= duration - TRIM_S)]
    hits = sum(bool(np.any(np.abs(det_t - b) <= tol_s)) for b in tb)
    return hits / max(len(det_t), 1), hits / max(len(tb), 1)


def waveform_figure(t, x, y, idx, duration, proc_title, truth_clean=None, truth_name="Ideal (synthetic)"):
    fs = 1.0 / (t[1] - t[0])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Raw", proc_title))
    fig.add_trace(go.Scatter(x=t, y=x, mode="lines", line=dict(color=MUTED, width=1.2),
                             name="Raw"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=INK, width=1.5),
                             name="Processed"), row=2, col=1)
    fig.add_trace(go.Scatter(x=idx / fs, y=y[idx], mode="markers",
                             marker=dict(color=ACCENT, size=8), name="Detected beats"),
                  row=2, col=1)
    if truth_clean is not None:
        fig.add_trace(go.Scatter(x=t, y=truth_clean, mode="lines",
                                 line=dict(color=ACCENT, width=1, dash="dot"),
                                 name=truth_name), row=1, col=1)
    for r in (1, 2):
        fig.add_vrect(x0=0, x1=TRIM_S, fillcolor="#e7e2da", opacity=0.5, line_width=0, row=r, col=1)
        fig.add_vrect(x0=duration - TRIM_S, x1=duration, fillcolor="#e7e2da",
                      opacity=0.5, line_width=0, row=r, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.15))
    return fig


def spectrum_figure(x, y, fs, band=None, max_f=60.0):
    nper = min(1024, len(x))
    f_r, p_r = welch(x - np.mean(x), fs=fs, nperseg=nper)
    f_p, p_p = welch(y - np.mean(y), fs=fs, nperseg=nper)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f_r, y=p_r, mode="lines", line=dict(color=MUTED), name="Raw"))
    fig.add_trace(go.Scatter(x=f_p, y=p_p, mode="lines", line=dict(color=INK), name="Processed"))
    if band:
        fig.add_vrect(x0=band[0], x1=band[1], fillcolor=ACCENT, opacity=0.08, line_width=0,
                      annotation_text="kept band", annotation_position="top left")
    fig.update_yaxes(type="log", title_text="Power")
    fig.update_xaxes(range=[0, min(max_f, fs / 2)], title_text="Frequency (Hz)")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", title="Spectrum",
                      legend=dict(orientation="h", y=-0.3))
    return fig


def response_figure(fs, low, high, order, design, ripple, zero_phase, design_label, max_f=30.0):
    sos = design_sos(fs, low, high, order, design, ripple)
    w, h = sosfreqz(sos, worN=4096, fs=fs)
    gain_db = 20 * np.log10(np.abs(h) + 1e-12)
    if zero_phase:
        gain_db = 2 * gain_db       # forward and backward: the filter is applied twice
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w, y=gain_db, mode="lines", line=dict(color=ACCENT, width=2),
                             name=design_label))
    fig.add_hline(y=-3, line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text="-3 dB", annotation_position="top right")
    fig.add_vline(x=low, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_vline(x=high, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_yaxes(range=[-60, 6], title_text="Gain (dB)")
    fig.update_xaxes(range=[0, min(max_f, fs / 2)], title_text="Frequency (Hz)")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)",
                      title="Filter response" + (" (zero-phase: applied twice)" if zero_phase else ""))
    return fig
