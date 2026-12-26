# Anomaly detection

Faults are rare, so there are few examples to learn them from. `fosvirta.anomaly` instead **learns what normal looks
like** from normal data, and raises an alarm when new data does not fit. It works in three steps:

1. **Window features**: cut each sensor stream into overlapping windows and describe each with a few statistics.
2. **A detector** trained on normal windows (PCA or an autoencoder) scores new windows: higher is less normal.
3. **Alarms**: a threshold for sudden faults, and CUSUM for slow drifts.

This page shows the single parts. For a machine whose faults should get names, with a false alarm rate of your choice,
[Faults](faults.md) has a detector that does it all in one object.

```python
import numpy as np
import fosvirta as fv
an = fv.anomaly

def normal_series(T, seed):
    """Three sensors: a vibration, a sensor that follows it, and a slow cycle."""
    r = np.random.default_rng(seed)
    t = np.arange(T) * 0.05
    a = np.sin(2 * np.pi * t + r.uniform(0, 6)) + 0.1 * r.normal(size=T)
    b = 0.8 * a + 0.1 * r.normal(size=T)
    c = np.cos(0.3 * t) + 0.05 * r.normal(size=T)
    return np.column_stack([a, b, c]).astype(np.float32)

wf = an.WindowFeatures(3, window=60, stride=10)        # 3 channels; a window of 60 steps every 10 steps
train = np.concatenate([wf.transform(normal_series(2000, s)) for s in range(20)])
print(train.shape, wf.feature_names(["vibration", "follower", "cycle"])[:3])

det = an.ReconstructionDetector("pca", t2_weight=1.0, t2_combine="max").fit(train)
held_out = np.concatenate([wf.transform(normal_series(2000, 100 + s)) for s in range(5)])
det.calibrate(held_out, q=0.999)                       # threshold: the 99.9% quantile of normal scores
print("threshold:", round(det.threshold, 3))
```

## Window features

`WindowFeatures(channels, window, stride, stats)` computes per channel and window the statistics in `stats`: by
default `mean`, `std`, `min`, `max`, `delta` (last minus first) and `roughness`.

- `transform(series)` turns a whole `(time, channels)` array into one row per window.
- For live streams, `push(id, values)` adds one time step of readings for stream `id` and returns the window's
  features when a window completes (else `None`); `push_many` does it for many streams at once.

## Detectors

`ReconstructionDetector(method)` learns the patterns of normal windows. The score of a new window is how badly the
patterns describe it (the reconstruction error); a fault breaks the patterns.

| `method` | |
|---|---|
| `"pca"` | principal components (`components`, or the fewest explaining `variance`); fast. `t2_weight` adds Hotelling's T², which catches a level drifting out of range within the patterns |
| `"autoencoder"` | a neural network (`hidden`, `bottleneck`, `epochs`), for non-linear patterns |

`calibrate(normal_windows, q)` sets `threshold` so that a share `1 - q` of normal windows exceed it, which sets the
false-alarm rate. Use normal data the detector was not fitted on. `predict` marks the windows whose score is above the threshold.

## A sudden fault

```python
x = normal_series(3000, 99)
x[1500:, 1] = x[1500, 1]                     # the follower sensor gets stuck at step 1500
scores = det.score(wf.transform(x))
alarm = an.Alarm(threshold=det.threshold, smooth=3)     # smoothed over 3 windows
fired = [alarm.update(0, s) for s in scores]
print("alarm at step", np.argmax(fired) * 10 + 60)
```

`Alarm(threshold, smooth)` tracks many streams by `id`: `update(id, score)` returns whether that stream is alarming;
`update_many(ids, scores)` handles a batch.

## Slow drifts: CUSUM

A drift is small at every moment. `Cusum` adds up how far each score is above normal and fires when the total gets
large. `Cusum.fit(normal_scores, k, h)` sets its reference level from normal scores; larger `h` means fewer false alarms
and later detection.

```python
wf_cusum = an.WindowFeatures(3, window=60, stride=60)          # non-overlapping windows suit CUSUM best
normal_scores = np.concatenate([det.score(wf_cusum.transform(normal_series(2000, 700 + s))) for s in range(20)])
cu = an.Cusum.fit(normal_scores, k=1.0, h=6.0)

x = normal_series(3000, 7)
x[1000:, 2] += np.linspace(0, 3, 2000)                          # the cycle sensor drifts from step 1000
found = None
for i, s in enumerate(det.score(wf_cusum.transform(x))):
    if cu.update(0, s) and found is None:
        found = i * 60 + 60
print("drift found at step", found)
```

CUSUM assumes roughly independent scores, so feed it non-overlapping windows. Measured in notebook 06 over 30
normal runs, CUSUM raised 2 false alarms against 10 for the plain threshold, and found the drift about as fast. See
[notebook 06](../examples.md) for the full comparison.

## Measuring a detector

`an.roc_auc(scores, labels)` gives the ROC AUC of scores against known labels (1 = anomaly).

## Saving

`det.save(path)` and `an.ReconstructionDetector.load(path)` store a fitted detector with its threshold.

Next: [Faults](faults.md): name them, respond to them, and inject them to test with.
