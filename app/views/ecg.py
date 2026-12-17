"""ECG page."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (ACCENT, INK, MUTED, TRIM_S, card, load_csv_signal, response_figure,
                    score_beats, show, spectrum_figure, waveform_figure)
from ppg_dashboard.dsp.ecg import detect_r_peaks
from ppg_dashboard.dsp.filters import DESIGNS, bandpass, notch
from ppg_dashboard.dsp.hrv import intervals_ms as rr_from_idx
from ppg_dashboard.dsp.hrv import rmssd, sdnn
from ppg_dashboard.dsp.peaks import heart_rate_bpm
from ppg_dashboard.dsp.synthetic_ecg import make_ecg
from ppg_dashboard.sources.signal import Signal


def render():
    # ------------------------------------------------------------ sidebar: source
    st.sidebar.header("Signal")
    source = st.sidebar.radio("Source", ["Synthetic", "Upload CSV"], horizontal=True, key="ecg_source")
    truth = None
    if source == "Synthetic":
        hr_true = st.sidebar.slider("Heart rate (bpm)", 40, 180, 72, key="ecg_hr")
        r_amp = st.sidebar.slider("R-wave height", 0.2, 2.0, 1.0, 0.1, key="ecg_ramp")
        drift = st.sidebar.slider("Baseline drift", 0.0, 2.0, 1.0, 0.1, key="ecg_drift")
        mains = st.sidebar.slider("50 Hz mains", 0.0, 0.5, 0.15, 0.05, key="ecg_mains")
        noise = st.sidebar.slider("White noise", 0.0, 0.3, 0.03, 0.01, key="ecg_noise")
        emg = st.sidebar.slider("Muscle (EMG) noise", 0.0, 0.3, 0.0, 0.01, key="ecg_emg")
        spikes = st.sidebar.slider("Spikes", 0, 6, 0, key="ecg_spikes")
        inverted = st.sidebar.checkbox("Upside-down lead", value=False, key="ecg_inv")
        seed = st.sidebar.number_input("Random seed", 0, 9999, 0, key="ecg_seed")
        truth = make_ecg(duration=15, fs=250, hr_bpm=hr_true, r_amp=r_amp, drift_amp=drift,
                         mains_amp=mains, noise_std=noise, emg_std=emg, n_spikes=spikes,
                         inverted=inverted, seed=int(seed))
        sig = Signal(truth.signal, truth.fs, "synthetic", modality="ecg")
    else:
        sig = load_csv_signal("ecg", "ecg")

    x, fs, t = sig.samples, sig.fs, sig.t

    # ------------------------------------------------------------ sidebar: filter
    st.sidebar.header("Filter")
    method = st.sidebar.radio("Method", ["Bandpass", "None"], key="ecg_method")
    low, high = 0.5, 40.0
    y = x - np.mean(x)
    use_notch = False
    if method == "Bandpass":
        design_label = st.sidebar.selectbox("Design", list(DESIGNS.values()), key="ecg_design")
        design = next(k for k, v in DESIGNS.items() if v == design_label)
        ripple = 1.0
        if design == "cheby1":
            ripple = st.sidebar.slider("Passband ripple (dB)", 0.1, 3.0, 1.0, 0.1, key="ecg_ripple")
        low = st.sidebar.slider("Low cutoff (Hz)", 0.05, 2.0, 0.5, 0.05, key="ecg_low")
        high = st.sidebar.slider("High cutoff (Hz)", 20.0, 100.0, 40.0, 1.0, key="ecg_high")
        order = st.sidebar.slider("Order", 1, 6, 2, key="ecg_order")
        zero_phase = st.sidebar.checkbox("Zero-phase (offline)", value=True, key="ecg_zp")
        use_notch = st.sidebar.checkbox("50 Hz notch", value=True, key="ecg_notch")
        if not (0 < low < high < fs / 2):
            st.error(f"Cutoffs must satisfy 0 < low < high < {fs / 2:g} Hz.")
            st.stop()
        y = bandpass(x, fs, low, high, order=order, zero_phase=zero_phase,
                     design=design, ripple_db=ripple)
        if use_notch:
            y = notch(y, fs, 50.0, zero_phase=zero_phase)

    st.sidebar.header("R-peak detection")
    thr = st.sidebar.slider("Threshold (fraction of typical QRS)", 0.1, 0.9, 0.35, 0.05, key="ecg_thr")
    max_hr = st.sidebar.slider("Max heart rate (bpm)", 100, 240, 200, 5, key="ecg_maxhr")

    # ------------------------------------------------------------ analysis
    idx, feat, threshold = detect_r_peaks(y, fs, max_hr_bpm=max_hr, threshold_frac=thr,
                                          return_details=True)
    inside = (idx / fs >= TRIM_S) & (idx / fs <= sig.duration - TRIM_S)
    idx_v = idx[inside]
    n_beats = len(idx_v)
    rr = rr_from_idx(idx_v, fs) if n_beats >= 2 else np.array([])

    hr = heart_rate_bpm(idx_v, fs) if n_beats >= 4 else float("nan")
    warning = None
    if n_beats < 4:
        warning = f"Only {n_beats} R peaks found in the usable window: no heart-rate estimate."
    elif np.std(rr) / np.mean(rr) > 0.25:
        warning = ("R-R intervals are very irregular. This may be a detector or signal problem "
                   "(missed or extra beats), not the heart: treat the numbers as unreliable.")
        # Placeholder rule: a proper signal-quality engine comes later.

    # ------------------------------------------------------------ layout
    st.title("ECG signal analysis")
    filter_desc = f"{design_label} bandpass" + (" + notch" if use_notch else "") \
        if method == "Bandpass" else method
    st.caption(f"{sig.name} · {len(x)} samples · {fs:g} Hz · {sig.duration:.1f} s · "
               f"filter: {filter_desc}")
    if warning:
        st.warning(warning)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("Estimated heart rate", "—" if np.isnan(hr) else f"{hr:.0f}", "bpm",
                     "No reliable estimate" if np.isnan(hr) else "Median R-R interval"),
                unsafe_allow_html=True)
    c2.markdown(card("R-R interval", "—" if not len(rr) else f"{np.median(rr):.0f}", "ms",
                     "Median time between R peaks"), unsafe_allow_html=True)
    c3.markdown(card("R peaks counted", str(n_beats), "", f"Ignoring first and last {TRIM_S:g} s"),
                unsafe_allow_html=True)
    rm = rmssd(rr)
    c4.markdown(card("RMSSD", "—" if np.isnan(rm) else f"{rm:.0f}", "ms",
                     "Ultra-short (15 s): indicative only"), unsafe_allow_html=True)

    if truth is not None:
        prec, rec = score_beats(idx_v / fs, truth.beat_times, sig.duration, 0.05)
        err = "—" if np.isnan(hr) else f"{hr - truth.hr_bpm:+.1f} bpm"
        st.caption(f"Synthetic truth: heart rate {truth.hr_bpm:.1f} bpm · error {err} · "
                   f"R-peak precision {prec:.0%} · recall {rec:.0%} (±50 ms)")

    show(waveform_figure(t, x, y, idx, sig.duration,
                         f"Processed ({filter_desc.lower()}) with detected R peaks",
                         truth.clean if truth is not None else None))
    st.caption("Grey bands: filter edge effects, ignored in the numbers above. "
               "Zoom by dragging on a plot; double-click to reset.")

    # what the detector saw + R-R intervals
    left, right = st.columns(2)
    fig_q = go.Figure()
    fig_q.add_trace(go.Scatter(x=t, y=feat, mode="lines", line=dict(color=INK, width=1.3),
                               name="QRS energy"))
    if not np.isnan(threshold):
        fig_q.add_hline(y=threshold, line=dict(color=ACCENT, width=1, dash="dash"),
                        annotation_text="threshold", annotation_position="top right")
    fig_q.add_trace(go.Scatter(x=idx / fs, y=feat[idx], mode="markers",
                               marker=dict(color=ACCENT, size=7), name="R peaks"))
    fig_q.update_xaxes(title_text="Time (s)")
    fig_q.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                        paper_bgcolor="rgba(0,0,0,0)", title="What the detector sees",
                        legend=dict(orientation="h", y=-0.3))
    with left:
        show(fig_q)
        st.caption("The filtered ECG is bandpassed to 5-15 Hz, differentiated, squared and "
                   "smoothed. Bumps above the dashed threshold count as heartbeats.")

    fig_rr = go.Figure()
    if len(rr):
        fig_rr.add_trace(go.Scatter(x=idx_v[1:] / fs, y=rr, mode="lines+markers",
                                    line=dict(color=INK, width=1.3),
                                    marker=dict(color=ACCENT, size=7), name="R-R"))
    fig_rr.update_xaxes(title_text="Time (s)")
    fig_rr.update_yaxes(title_text="R-R interval (ms)")
    fig_rr.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                         paper_bgcolor="rgba(0,0,0,0)", title="R-R intervals", showlegend=False)
    with right:
        show(fig_rr)
        s = sdnn(rr)
        st.caption("SDNN " + ("—" if np.isnan(s) else f"{s:.0f} ms") +
                   ". A missed or extra beat shows up as a sudden jump to about 2x or 0.5x.")

    show(spectrum_figure(x, y, fs, band=(low, high) if method == "Bandpass" else None,
                         max_f=100.0))

    if method == "Bandpass":
        show(response_figure(fs, low, high, order, design, ripple, zero_phase, design_label,
                             max_f=100.0))
        st.caption("Dotted vertical lines are your cutoffs. The 50 Hz notch is applied on top "
                   "of this and is not drawn here.")
