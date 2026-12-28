# Tracking moving targets

`fosvirta.track` follows moving things from noisy, late or missing positions: a camera's detections, a GPS receiver, a
radar plot. It tells you where each target is, how fast it goes, where it will be, and how sure that is.

- **Kalman filters for one target or 100,000**, all in one call per time step.
- **Banks of motion models** that find out by themselves which kind of motion a target has.
- **Switching models** (IMM) for targets that change their motion.
- Refuses measurements that cannot be right, and starts again when a target was lost.

```python
import numpy as np
import fosvirta as fv
tr = fv.track

rng = np.random.default_rng(1)
t = np.arange(0, 60, 0.5)
truth = np.column_stack([1.2 * t, 5 + 0.4 * t])                       # a boat on a straight course
seen = truth + rng.normal(0, 2.0, truth.shape)                        # positions with errors of 2 m

boat = tr.KalmanBank(tr.constant_velocity(accel_noise=0.05), noise=2.0)
for k in range(len(t)):
    boat.observe(t[k], seen[k])
print("position", boat.position.round(1), "+-", round(boat.sd, 2), "m; truth", truth[-1])
print("velocity", boat.velocity.round(2), "m/s")

position, velocity, sd = boat.ahead(10.0)                             # ten seconds from now
print("in 10 s at", position.round(1), "+-", round(sd, 1))
```

`observe(time, z)` moves on to that time and takes the measurement. The times need not be regular. `ahead` looks into the
future without moving the filter; give it an array of times to get a whole path.

## Models of motion

| Model | For |
|---|---|
| `constant_velocity(accel_noise)` | things that keep going, with small changes of speed |
| `constant_acceleration(jerk_noise)` | things that speed up and slow down |
| `singer(accel_sd, tau)` | manoeuvres of random size that last about `tau` seconds |
| `random_walk(noise)` | a position that wanders, with no speed to speak of |
| `drift_oscillator(swing_speed, frequency)` | a slow drift with a swing on top: a float in waves, a hanging load |
| `wave_bank()` | a set of ten of these, for waves of unknown height and period |
| `LinearModel(A, H, Q, P0)` | your own |

## When you do not know which model is right

Give the bank several models. Each target gets one filter per model, and the filters that predict its measurements well
gain weight. The estimate is the weighted mean.

Something afloat goes back and forth with every wave. A plain filter takes the swing for a course and predicts nonsense a
few seconds ahead. The wave bank separates the slow drift from the swing:

```python
t = np.arange(0, 120, 0.4)
drift = np.array([0.30, -0.10])
swing = 1.1 * np.sin(0.9 * t)[:, None] * [0.8, 0.6]                   # carried back and forth by the waves
truth = drift * t[:, None] + swing
seen = truth + rng.normal(0, 0.15, truth.shape)

waves = tr.KalmanBank(tr.wave_bank(), noise=0.15)
plain = tr.KalmanBank(tr.constant_velocity(accel_noise=0.3), noise=0.15)
errors = {"wave bank": [], "constant velocity": []}
ahead = 10                                                             # steps: 4 s
for k in range(len(t)):
    waves.observe(t[k], seen[k])
    plain.observe(t[k], seen[k])
    if 100 <= k < len(t) - ahead:
        for name, bank in (("wave bank", waves), ("constant velocity", plain)):
            errors[name].append(np.linalg.norm(bank.ahead(ahead * 0.4)[0] - truth[k + ahead]))
print("error 4 s ahead:", {k: f"{np.mean(v):.2f} m" for k, v in errors.items()})
print("drift", waves.drift.round(2), "m/s; the most likely model:", waves.models[int(np.argmax(waves.weights))].name)
```

`drift` is the slow part of the velocity, `velocity` all of it. `forgetting` (default 0.97) is the share of past evidence
kept at each measurement, so that the weights can follow a slow change.

## Targets that change their motion

With `switch_time`, the mean number of seconds a target keeps one kind of motion, the bank becomes an *interacting
multiple model* filter: it expects changes and reacts to them within a few measurements.

```python
t = np.arange(0, 80, 0.5)
course = np.where(t < 40, 0.0, np.clip((t - 40) / 8, 0, 1) * np.pi / 2)       # straight, a turn, straight again
truth = np.cumsum(np.column_stack([np.cos(course), np.sin(course)]) * 6 * 0.5, axis=0)
seen = truth + rng.normal(0, 3.0, truth.shape)
calm, wild = tr.constant_velocity(0.05, speed_sd=6), tr.constant_velocity(2.0, speed_sd=6)

result = {}
for name, bank in {"calm": tr.KalmanBank(calm, noise=3.0, gate=0), "wild": tr.KalmanBank(wild, noise=3.0),
                   "both, switching": tr.KalmanBank([calm, wild], noise=3.0, switch_time=[20, 5])}.items():
    e = np.linalg.norm(bank.run(t, seen)["position"] - truth, axis=1)
    result[name] = f"straight {e[30:80].mean():.2f} m, in the turn {e[82:100].mean():.2f} m"
print(result)
```

## Many targets at once

`n` targets share one call. Rows without a measurement are `NaN`. Every target's result is the same, to the last bit,
whether it is alone or among thousands, and on any number of threads.

```python
n = 2000
start, speed = rng.uniform(-500, 500, (n, 2)), rng.normal(0, 3, (n, 2))
fleet = tr.KalmanBank(tr.constant_velocity(0.1, speed_sd=3), n=n, noise=1.5, max_age=20)
times = np.arange(40) * 1.0
z = start + speed * times[:, None, None] + rng.normal(0, 1.5, (40, n, 2))
z[rng.random((40, n)) < 0.3] = np.nan                                  # three in ten are missed
out = fleet.run(times, z)                                             # a whole series in one call
error = np.linalg.norm(out["position"][-1] - (start + speed * times[-1]), axis=1)
print("mean error", round(float(np.nanmean(error)), 2), "m; accepted", f"{out['accepted'].mean():.0%}", "; lost", int(out["lost"][-1].sum()))
```

`run` gives the same numbers as a loop over `observe` and is much faster. Its result holds `position`, `velocity`, `sd`,
`accepted` and `lost`; name others in `out=`, for instance `out=["drift", "weights"]`.

## Wrong measurements and lost targets

- `gate`: a measurement further than this many standard deviations from the prediction is refused (`observe` returns
  `False` for it). `gate_min` is a distance below which nothing is refused.
- `max_age`: after so many seconds without an accepted measurement the target counts as `lost`, and the next measurement
  starts it anew.
- `noise`: one value, or one per measurement in `observe(..., noise=)`, for sensors that get worse with distance.

```python
buoy = tr.KalmanBank(tr.constant_velocity(0.05), noise=0.5, max_age=10)
for k in range(20):
    buoy.observe(k, [0.2 * k, 0.0])
print("a reflection 30 m away is accepted:", buoy.observe(20, [34.0, 0.0]))
print("lost after 5 s:", buoy.lost, end="; ")
buoy.observe(35, None)                                                # nothing seen, time goes on
print("after 15 s more:", buoy.lost, "; seen again:", buoy.observe(36, [30.0, 5.0]), buoy.position)
```

## Which detection belongs to whom?

A detector finds boxes in every picture, but it does not say which box is the same person as a moment ago. `ObjectTracker` gives every object a number and keeps it
through gaps, crossings and weak detections:

```python
rng = np.random.default_rng(3)
start, speed = rng.uniform(0, 900, (12, 2)), rng.uniform(-6, 6, (12, 2))
objects = tr.ObjectTracker()
numbers = []
for k in range(60):
    middle = start + k * speed + rng.normal(0, 1.5, (12, 2))
    boxes = np.concatenate([middle - [20, 45], middle + [20, 45]], axis=1)      # x1, y1, x2, y2
    seen = rng.random(12) > 0.1                                                 # one in ten is missed
    ids = np.full(12, -1)
    ids[seen] = objects.update(boxes[seen], scores=rng.uniform(0.4, 1, seen.sum()))
    numbers.append(ids)
numbers = np.array(numbers)
print("numbers per object:", [len(np.unique(column[column >= 0])) for column in numbers.T])
```

`update` returns the number of each detection, -1 for one it does not trust yet. Weak detections continue tracks but start none (as in ByteTrack); the direction of motion counts, and after a gap
the filter is led along the way in between (as in OC-SORT). Pass `features=` (a vector per detection from a network) and looks count as well. With `boxes=False` it follows points in the
plane or in space (`axes=3`): aircraft, boats, drones.

`tr.assign(cost, limit)` is the piece underneath: the cheapest way to pair rows with columns. `tr.number_score(truth, given)` says how well the numbers were kept (IDF1 and the number of changes).

| | |
|---|---|
| 60 objects in a picture | 0.05 to 0.07 ms |
| Pairing 1000 with 1000 at random costs | 30 ms; SciPy 41 ms |
| Pairing 1000 with 3000 | 7 ms; SciPy 19 ms |

## Your own model

A model describes one axis in continuous time: `x' = A x` plus noise of covariance `Q` per second, measured as `z = H x`.
The library works out the exact step for any time between measurements (`tr.discretize` gives you the matrices).

This one measures position *and* velocity, as many GPS receivers do:

```python
gps = tr.LinearModel(A=[[0, 1], [0, 0]], H=[[1, 0], [0, 1]], Q=np.diag([0, 0.02]), P0=np.diag([25, 4]), speed_state=1, name="gps")
car = tr.KalmanBank(gps, noise=[2.0, 0.1])                            # 2 m, 0.1 m/s
for k in range(30):
    car.observe(k, [[10.0 * k + rng.normal(0, 2), 0.0], [10.0 + rng.normal(0, 0.1), 0.0]])   # rows: position, velocity
print(car.position.round(1), car.velocity.round(2), round(car.sd, 2))
```

`log_likelihood` adds up how well the measurements were predicted: compare settings with it on recorded data, and keep
the highest.

Next: [Anomaly detection](anomaly.md), or [searching for a target](sim.md#searching-for-a-lost-target) that has not been seen at all.
