# PPG Analysis Dashboard

A local, read-only tool for studying physiological signal quality and extracting
features (heart rate, HRV, breathing rate) from PPG and ECG recordings, using
conventional digital signal processing and rule-based methods.

**Status:** early. The dashboard has two pages, PPG and ECG, toggled from the navigation at the
top. Filtering (bandpass designs, baseline removal, 50 Hz notch), beat or R-peak detection, heart rate
and ultra-short HRV work on synthetic and uploaded signals. No quality scoring or API yet.

## Goals
- Learn and apply filtering and feature extraction on real recordings
- Flag low-quality windows instead of reporting misleading numbers
- Keep the DSP core independent of the UI and the data source

## Run the dashboard
```
pip install -r requirements.txt
streamlit run app/dashboard.py
```
Use the Synthetic source to see how each filter setting behaves on a signal with a known answer,
or upload a CSV (one column of samples) and set its sampling rate. Uploads are processed in
memory and not saved.

## Layout
```
src/ppg_dashboard/
  dsp/          pure signal-processing functions (no UI or network imports)
  sources/      where signals come from (local file first, API later)
  modalities/   per-signal logic (to come)
  evaluation/   metrics and comparison against references
app/            the Streamlit dashboard (dashboard.py = navigation, views/ = PPG and ECG pages)
tests/          unit tests on synthetic signals
notebooks/      exploration (clear outputs before committing)
docs/           notes and decisions
```

## Data and privacy
No scan data, exports or credentials belong in this repository. See `.gitignore`.
Recordings are health data: keep them outside the repo or in the ignored `data/` folder,
with identifiers removed.
