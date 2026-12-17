# Step 2: ECG filtering and R-peak detection

Open the ECG page from the navigation at the top of the dashboard. Defaults use a synthetic
ECG with drift, 50 Hz mains and a little noise, so you can see each problem and its fix.

## Try these
1. Turn the filter to **None**. Does the R-peak detector still work? Why? (Look at "What the
   detector sees": it has its own 5-15 Hz bandpass inside.)
2. Set **Low cutoff** to 2 Hz. Watch the T wave and the base of the QRS change shape.
3. Set **High cutoff** to 20 Hz, then 40 Hz. What happens to the sharpness of the R peak?
4. Increase **50 Hz mains** with the notch off, then on. Check the spectrum for the spike at 50 Hz.
5. Add **Muscle (EMG) noise**. Why can no filter remove it without damaging the ECG?
6. Add **Spikes**. Precision drops: a sharp spike looks like a QRS. Which tool should catch
   these: a filter, or a quality check?
7. Tick **Upside-down lead**. The detector still works. Why? (It looks at |signal|.)

## Questions to answer
- Why is the ECG's useful band (about 0.5-40 Hz) wider than the PPG's (0.5-8 Hz)?
- Why does a monitor-style 0.5 Hz high-pass distort the ST segment, and does that matter for
  heart rate only?
- How would zero-phase vs causal filtering change R-peak timing, and so HRV?
- Why is RMSSD from 15 s only indicative?
