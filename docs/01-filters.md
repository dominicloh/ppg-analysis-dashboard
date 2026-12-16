# Step 1: filters and peak detection on a synthetic signal

Goal: understand each filtering choice by seeing it work on a signal where the right answer is known.

## Setup
```
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest            # 5 pass, the rest are skipped until you implement them
```

## Look first (notebook)
```python
from ppg_dashboard.dsp.synthetic import make_ppg
s = make_ppg(drift_amp=1.0, noise_std=0.05, mains_amp=0.1, n_spikes=2)
```
Plot `s.t` vs `s.signal` and `s.clean`. Then plot the power spectrum (`scipy.signal.welch`).
Where is the heartbeat in frequency? The drift? The 50 Hz mains?

## Implement, in this order
1. `dsp/filters.py: bandpass`
2. `dsp/filters.py: remove_baseline`
3. `dsp/peaks.py: detect_peaks`, then `heart_rate_bpm`

Run `pytest -v` after each. A skipped test means that function is still a stub.

## Questions to answer in your own words (write them in a notes file)
- Why does a 0.5 Hz high-pass remove drift but a 5 Hz one would destroy the pulse?
- Compare `zero_phase=True` and `False`. Plot both over `s.clean`. What changes about the peak position and shape?
- What does the output look like in the first and last second? Why? (edge effects)
- Raise `order` from 2 to 6. What do you gain, and what could go wrong?
- Add `n_spikes=3`. What does the bandpass do to a spike? Is filtering the right tool for it?
- Set `hr_bpm=120`. Do your peak-detection settings still work?

## Not covered yet
Breathing is in the generator (`resp_rate_bpm`), but it lives in the band that the bandpass removes. We come back to that when we build the separate respiratory path.
