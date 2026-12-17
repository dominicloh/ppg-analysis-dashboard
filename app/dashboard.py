"""PPG analysis dashboard (v0). Run with:  streamlit run app/dashboard.py

Everything is processed in memory. Uploaded files are not saved anywhere.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.signal import sosfreqz, welch

from ppg_dashboard.dsp.filters import DESIGNS, bandpass, design_sos, remove_baseline
from ppg_dashboard.dsp.peaks import detect_peaks, heart_rate_bpm
from ppg_dashboard.dsp.synthetic import make_ppg
from ppg_dashboard.sources.file_source import numeric_columns, signal_from_dataframe
from ppg_dashboard.sources.signal import Signal

TRIM_S = 1.0          # seconds at each end ignored in the numbers (filter edge effects)
INK, MUTED, ACCENT = "#1f1f1f", "#9a948b", "#c2410c"

st.set_page_config(page_title="PPG Analysis", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    .card {background:#fff; border:1px solid #e7e2da; border-radius:14px; padding:18px 22px;}
    .card .label {font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:#9a948b;}
    .card .value {font-size:2.6rem; font-weight:600; line-height:1.15; color:#1f1f1f;}
    .card .unit {font-size:.9rem; color:#9a948b; margin-left:.35rem;}
    .card .note {font-size:.8rem; color:#9a948b;}
    </style>""",
    unsafe_allow_html=True,
)


def card(label, value, unit="", note=""):
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}<span class="unit">{unit}</span></div>'
            f'<div class="note">{note}</div></div>')


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:           # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------- sidebar: source
st.sidebar.header("Signal")
source = st.sidebar.radio("Source", ["Synthetic", "Upload CSV"], horizontal=True)
truth = None
if source == "Synthetic":
    hr_true = st.sidebar.slider("Heart rate (bpm)", 40, 150, 72)
    drift = st.sidebar.slider("Baseline drift", 0.0, 2.0, 1.0, 0.1)
    noise = st.sidebar.slider("Noise", 0.0, 0.3, 0.05, 0.01)
    mains = st.sidebar.slider("50 Hz mains", 0.0, 0.5, 0.1, 0.05)
    spikes = st.sidebar.slider("Spikes", 0, 6, 2)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 0)
    truth = make_ppg(duration=15, fs=250, hr_bpm=hr_true, drift_amp=drift, noise_std=noise,
                     mains_amp=mains, n_spikes=spikes, seed=int(seed))
    sig = Signal(truth.signal, truth.fs, "synthetic")
else:
    up = st.sidebar.file_uploader("CSV file", type="csv")
    fs_in = st.sidebar.number_input("Sampling rate (Hz)", 10.0, 2000.0, 250.0)
    if up is None:
        st.info("Upload a CSV with one column of samples, or switch to Synthetic.")
        st.stop()
    df = pd.read_csv(up)
    cols = numeric_columns(df)
    if not cols:
        st.error("No numeric columns found.")
        st.stop()
    col = st.sidebar.selectbox("Column", cols)
    try:
        sig = signal_from_dataframe(df, col, fs_in, name=up.name)
    except ValueError as e:
        st.error(str(e))
        st.stop()

x, fs, t = sig.samples, sig.fs, sig.t

# ---------------------------------------------------------------- sidebar: filter
st.sidebar.header("Filter")
method = st.sidebar.radio("Method", ["Bandpass", "Baseline removal", "None"])
low, high = 0.5, 8.0
if method == "Bandpass":
    design_label = st.sidebar.selectbox("Design", list(DESIGNS.values()))
    design = next(k for k, v in DESIGNS.items() if v == design_label)
    ripple = 1.0
    if design == "cheby1":
        ripple = st.sidebar.slider("Passband ripple (dB)", 0.1, 3.0, 1.0, 0.1)
    low = st.sidebar.slider("Low cutoff (Hz)", 0.1, 2.0, 0.5, 0.05)
    high = st.sidebar.slider("High cutoff (Hz)", 3.0, 20.0, 8.0, 0.5)
    order = st.sidebar.slider("Order", 1, 6, 2)
    zero_phase = st.sidebar.checkbox("Zero-phase (offline)", value=True)
    if not (0 < low < high < fs / 2):
        st.error(f"Cutoffs must satisfy 0 < low < high < {fs / 2:g} Hz.")
        st.stop()
    y = bandpass(x, fs, low, high, order=order, zero_phase=zero_phase,
                 design=design, ripple_db=ripple)
elif method == "Baseline removal":
    win = st.sidebar.slider("Window (s)", 0.3, 3.0, 1.5, 0.1)
    y = remove_baseline(x, fs, window_s=win)
else:
    y = x - np.mean(x)

st.sidebar.header("Beat detection")
prom = st.sidebar.slider("Prominence (x std)", 0.1, 1.5, 0.3, 0.05)
max_hr = st.sidebar.slider("Max heart rate (bpm)", 100, 220, 180, 5)

# ---------------------------------------------------------------- analysis
idx = detect_peaks(y, fs, max_hr_bpm=max_hr, prominence_std=prom)
inside = (idx / fs >= TRIM_S) & (idx / fs <= sig.duration - TRIM_S)
idx_v = idx[inside]
n_beats = len(idx_v)
intervals_ms = np.diff(idx_v) / fs * 1000.0 if n_beats >= 2 else np.array([])

hr = heart_rate_bpm(idx_v, fs) if n_beats >= 4 else float("nan")
warning = None
if n_beats < 4:
    warning = f"Only {n_beats} beats found in the usable window: no heart-rate estimate."
elif np.std(intervals_ms) / np.mean(intervals_ms) > 0.25:
    warning = ("Beat intervals are very irregular. This may be a signal problem, not the "
               "heart: treat the heart rate as unreliable.")
    # Placeholder rule: a proper signal-quality engine comes later.

lo_p, hi_p = np.percentile(y[int(TRIM_S * fs): -int(TRIM_S * fs)], [5, 95])

# ---------------------------------------------------------------- layout
st.title("PPG signal analysis")
filter_desc = f"{design_label} bandpass" if method == "Bandpass" else method
st.caption(f"{sig.name} · {len(x)} samples · {fs:g} Hz · {sig.duration:.1f} s · "
           f"filter: {filter_desc}")
if warning:
    st.warning(warning)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(card("Estimated heart rate", "—" if np.isnan(hr) else f"{hr:.0f}", "bpm",
                 "No reliable estimate" if np.isnan(hr) else "Median beat interval"),
            unsafe_allow_html=True)
c2.markdown(card("Pulse interval",
                 "—" if not len(intervals_ms) else f"{np.median(intervals_ms):.0f}", "ms",
                 "Median time between beats"), unsafe_allow_html=True)
c3.markdown(card("Beats counted", str(n_beats), "", f"Ignoring first and last {TRIM_S:g} s"),
            unsafe_allow_html=True)
c4.markdown(card("Signal swing", f"{hi_p - lo_p:.2f}", "",
                 "5th to 95th percentile, filtered"), unsafe_allow_html=True)

if truth is not None:
    tb = truth.beat_times[(truth.beat_times >= TRIM_S) & (truth.beat_times <= sig.duration - TRIM_S)]
    det_t = idx_v / fs
    hits = sum(bool(np.any(np.abs(det_t - b) <= 0.06)) for b in tb)
    prec = hits / max(len(det_t), 1)
    rec = hits / max(len(tb), 1)
    err = "—" if np.isnan(hr) else f"{hr - truth.hr_bpm:+.1f} bpm"
    st.caption(f"Synthetic truth: heart rate {truth.hr_bpm:.1f} bpm · error {err} · "
               f"beat precision {prec:.0%} · recall {rec:.0%} (±60 ms)")

# waveform
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("Raw", f"Processed ({filter_desc.lower()}) with detected beats"))
fig.add_trace(go.Scatter(x=t, y=x, mode="lines", line=dict(color=MUTED, width=1.2),
                         name="Raw"), row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=INK, width=1.5),
                         name="Processed"), row=2, col=1)
fig.add_trace(go.Scatter(x=idx / fs, y=y[idx], mode="markers",
                         marker=dict(color=ACCENT, size=8), name="Detected beats"),
              row=2, col=1)
if truth is not None:
    fig.add_trace(go.Scatter(x=t, y=truth.clean, mode="lines",
                             line=dict(color=ACCENT, width=1, dash="dot"),
                             name="Ideal (synthetic)"), row=1, col=1)
for r in (1, 2):
    fig.add_vrect(x0=0, x1=TRIM_S, fillcolor="#e7e2da", opacity=0.5, line_width=0, row=r, col=1)
    fig.add_vrect(x0=sig.duration - TRIM_S, x1=sig.duration, fillcolor="#e7e2da",
                  opacity=0.5, line_width=0, row=r, col=1)
fig.update_xaxes(title_text="Time (s)", row=2, col=1)
fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                  paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.15))
show(fig)
st.caption("Grey bands: filter edge effects, ignored in the numbers above. "
           "Zoom by dragging on a plot; double-click to reset.")

# spectrum
nper = min(1024, len(x))
f_r, p_r = welch(x - np.mean(x), fs=fs, nperseg=nper)
f_p, p_p = welch(y - np.mean(y), fs=fs, nperseg=nper)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=f_r, y=p_r, mode="lines", line=dict(color=MUTED), name="Raw"))
fig2.add_trace(go.Scatter(x=f_p, y=p_p, mode="lines", line=dict(color=INK), name="Processed"))
if method == "Bandpass":
    fig2.add_vrect(x0=low, x1=high, fillcolor=ACCENT, opacity=0.08, line_width=0,
                   annotation_text="kept band", annotation_position="top left")
fig2.update_yaxes(type="log", title_text="Power")
fig2.update_xaxes(range=[0, min(60, fs / 2)], title_text="Frequency (Hz)")
fig2.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                   paper_bgcolor="rgba(0,0,0,0)", title="Spectrum",
                   legend=dict(orientation="h", y=-0.3))
show(fig2)

# filter response
if method == "Bandpass":
    sos = design_sos(fs, low, high, order, design, ripple)
    w, h = sosfreqz(sos, worN=4096, fs=fs)
    gain_db = 20 * np.log10(np.abs(h) + 1e-12)
    if zero_phase:
        gain_db = 2 * gain_db       # forward and backward: the filter is applied twice
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=w, y=gain_db, mode="lines", line=dict(color=ACCENT, width=2),
                              name=design_label))
    fig3.add_hline(y=-3, line=dict(color=MUTED, width=1, dash="dot"),
                   annotation_text="-3 dB", annotation_position="top right")
    fig3.add_vline(x=low, line=dict(color=MUTED, width=1, dash="dot"))
    fig3.add_vline(x=high, line=dict(color=MUTED, width=1, dash="dot"))
    fig3.update_yaxes(range=[-60, 6], title_text="Gain (dB)")
    fig3.update_xaxes(range=[0, min(30, fs / 2)], title_text="Frequency (Hz)")
    fig3.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                       paper_bgcolor="rgba(0,0,0,0)",
                       title="Filter response" + (" (zero-phase: applied twice)" if zero_phase else ""))
    show(fig3)
    st.caption("Dotted vertical lines are your cutoffs. Compare how steeply each design falls "
               "away outside them, and how flat the gain is between them.")
