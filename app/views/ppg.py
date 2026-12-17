"""PPG page."""
import numpy as np
import streamlit as st

from common import (TRIM_S, card, load_csv_signal, response_figure, score_beats, show,
                    spectrum_figure, waveform_figure)
from ppg_dashboard.dsp.filters import DESIGNS, bandpass, remove_baseline
from ppg_dashboard.dsp.peaks import detect_peaks, heart_rate_bpm
from ppg_dashboard.dsp.synthetic import make_ppg
from ppg_dashboard.sources.signal import Signal


def render():
    # ------------------------------------------------------------ sidebar: source
    st.sidebar.header("Signal")
    source = st.sidebar.radio("Source", ["Synthetic", "Upload CSV"], horizontal=True, key="ppg_source")
    truth = None
    if source == "Synthetic":
        hr_true = st.sidebar.slider("Heart rate (bpm)", 40, 150, 72, key="ppg_hr")
        drift = st.sidebar.slider("Baseline drift", 0.0, 2.0, 1.0, 0.1, key="ppg_drift")
        noise = st.sidebar.slider("Noise", 0.0, 0.3, 0.05, 0.01, key="ppg_noise")
        mains = st.sidebar.slider("50 Hz mains", 0.0, 0.5, 0.1, 0.05, key="ppg_mains")
        spikes = st.sidebar.slider("Spikes", 0, 6, 2, key="ppg_spikes")
        seed = st.sidebar.number_input("Random seed", 0, 9999, 0, key="ppg_seed")
        truth = make_ppg(duration=15, fs=250, hr_bpm=hr_true, drift_amp=drift, noise_std=noise,
                         mains_amp=mains, n_spikes=spikes, seed=int(seed))
        sig = Signal(truth.signal, truth.fs, "synthetic")
    else:
        sig = load_csv_signal("ppg", "ppg")

    x, fs, t = sig.samples, sig.fs, sig.t

    # ------------------------------------------------------------ sidebar: filter
    st.sidebar.header("Filter")
    method = st.sidebar.radio("Method", ["Bandpass", "Baseline removal", "None"], key="ppg_method")
    low, high = 0.5, 8.0
    if method == "Bandpass":
        design_label = st.sidebar.selectbox("Design", list(DESIGNS.values()), key="ppg_design")
        design = next(k for k, v in DESIGNS.items() if v == design_label)
        ripple = 1.0
        if design == "cheby1":
            ripple = st.sidebar.slider("Passband ripple (dB)", 0.1, 3.0, 1.0, 0.1, key="ppg_ripple")
        low = st.sidebar.slider("Low cutoff (Hz)", 0.1, 2.0, 0.5, 0.05, key="ppg_low")
        high = st.sidebar.slider("High cutoff (Hz)", 3.0, 20.0, 8.0, 0.5, key="ppg_high")
        order = st.sidebar.slider("Order", 1, 6, 2, key="ppg_order")
        zero_phase = st.sidebar.checkbox("Zero-phase (offline)", value=True, key="ppg_zp")
        if not (0 < low < high < fs / 2):
            st.error(f"Cutoffs must satisfy 0 < low < high < {fs / 2:g} Hz.")
            st.stop()
        y = bandpass(x, fs, low, high, order=order, zero_phase=zero_phase,
                     design=design, ripple_db=ripple)
    elif method == "Baseline removal":
        win = st.sidebar.slider("Window (s)", 0.3, 3.0, 1.5, 0.1, key="ppg_win")
        y = remove_baseline(x, fs, window_s=win)
    else:
        y = x - np.mean(x)

    st.sidebar.header("Beat detection")
    prom = st.sidebar.slider("Prominence (x std)", 0.1, 1.5, 0.3, 0.05, key="ppg_prom")
    max_hr = st.sidebar.slider("Max heart rate (bpm)", 100, 220, 180, 5, key="ppg_maxhr")

    # ------------------------------------------------------------ analysis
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

    # ------------------------------------------------------------ layout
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
        prec, rec = score_beats(idx_v / fs, truth.beat_times, sig.duration, 0.06)
        err = "—" if np.isnan(hr) else f"{hr - truth.hr_bpm:+.1f} bpm"
        st.caption(f"Synthetic truth: heart rate {truth.hr_bpm:.1f} bpm · error {err} · "
                   f"beat precision {prec:.0%} · recall {rec:.0%} (±60 ms)")

    show(waveform_figure(t, x, y, idx, sig.duration,
                         f"Processed ({filter_desc.lower()}) with detected beats",
                         truth.clean if truth is not None else None))
    st.caption("Grey bands: filter edge effects, ignored in the numbers above. "
               "Zoom by dragging on a plot; double-click to reset.")

    show(spectrum_figure(x, y, fs, band=(low, high) if method == "Bandpass" else None))

    if method == "Bandpass":
        show(response_figure(fs, low, high, order, design, ripple, zero_phase, design_label))
        st.caption("Dotted vertical lines are your cutoffs. Compare how steeply each design falls "
                   "away outside them, and how flat the gain is between them.")
