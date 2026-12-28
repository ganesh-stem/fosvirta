# fosvirta.track

Tracking moving targets: Kalman filters for many targets at once, banks of motion models (including switching ones), and ready-made models of motion. Many objects at once with numbers that stay, and the cheapest way to pair two lists.

```python
from fosvirta import track
```

| name | summary |
|---|---|
| [`KalmanBank`](#kalmanbank) | n targets, each followed by one Kalman filter per model; the filters' weights follow how well each predicted the measurements. |
| [`LinearModel`](#linearmodel) | One kind of motion along an axis, in continuous time: x' = A x + noise of covariance Q per second; measured z = H x + noise. |
| [`ObjectTracker`](#objecttracker) | Gives every detection of a picture or scan the number of its object, and follows the objects through misses and crossings. |
| [`assign`](#assign) | Who belongs to whom: the pairs (rows, columns) with the smallest total cost, each row and column used once at most (the assignment problem). |
| [`constant_acceleration`](#constant_acceleration) | Keeps its acceleration, which wanders by jerk_noise (m/s^2 per square root of a second). |
| [`constant_velocity`](#constant_velocity) | Moves on with its velocity, which wanders by accel_noise (m/s per square root of a second). |
| [`discretize`](#discretize) | x' = A x + noise of covariance Q per second, over a step of dt seconds: (F, Qd) with x &lt;- F x + noise of covariance Qd. |
| [`drift_oscillator`](#drift_oscillator) | A slow drift with a swing on top (a float in waves, a hanging load): the swing's rms speed (m/s), its angular frequency (rad/s) and damping ratio; the drift... |
| [`number_score`](#number_score) | How good numbers are: for every detection its true object and the one it was given (-1: none). |
| [`random_walk`](#random_walk) | A position that wanders by noise (m per square root of a second); no velocity. |
| [`singer`](#singer) | Manoeuvres of random size (accel_sd, m/s^2) that last about tau seconds (Singer's model). |
| [`wave_bank`](#wave_bank) | Models for something that floats in waves of unknown height and period: one nearly calm, and one per pair of a swing speed and a frequency. |

## KalmanBank

```python
KalmanBank(models: object, n: int | None = None, axes: int = 2, noise: object = 0.1, forgetting: float = 0.97, switch_time: object | None = None, gate: float = 4.0, gate_min: object = 0.0, max_age: float | None = None, threads: int = 0) -> None
```

n targets, each followed by one Kalman filter per model; the filters' weights follow how well each predicted the measurements. One model: a plain Kalman filter. n=None: one target, and arrays have no axis for targets. noise: sd of a measured value. forgetting: the share of past evidence the weights keep at each measurement (1: all). switch_time: mean seconds a target keeps a model (one value or one per model) makes it an interacting multiple model (IMM) filter, for targets that change their motion; None: each target has one kind of motion. gate: refuse a measurement further than this many sd from the prediction (0: take all), but never one closer than gate_min. max_age: seconds without an accepted measurement after which a target counts as lost and the next one starts it anew (None: never).

**Attributes**

| name | type | description |
|---|---|---|
| `age` |  | Seconds since the last accepted measurement (inf: never seen). |
| `drift` |  | The slow part of the velocity (models without one: all of it). |
| `log_likelihood` |  | Of all accepted measurements: compare settings with it. |
| `lost` |  | Never seen, or not for longer than max_age. |
| `models` |  | The models, in the order of the weights. |
| `position` |  | n x axes; NaN before the first measurement. |
| `sd` |  | Spread of the position, per axis. |
| `time` |  | Where the clock stands: the last observe() or predict(). |
| `velocity` |  | n x axes, per second. |
| `weights` |  | n x models: how far each model is believed. |

### KalmanBank.ahead

```python
ahead(seconds: object) -> tuple
```

(position, velocity, sd) that many seconds from now, without moving the bank. An array of times adds a first axis.

### KalmanBank.copy

```python
copy() -> fosvirta.track.KalmanBank
```

### KalmanBank.observe

```python
observe(t: float, z: object | None, noise: object | None = None) -> object
```

Go to time t (never back) and take the measurements z, n x axes (n x nz x axes when a model measures several things), NaN where there is none (None: nowhere). A target starts at its first position. Returns which were accepted. noise: the sd of these measurements.

### KalmanBank.predict

```python
predict(dt: float) -> None
```

Let dt seconds pass.

### KalmanBank.reset

```python
reset(target: int | None = None) -> None
```

Forget one target, or all (and the time).

### KalmanBank.run

```python
run(times: object, z: object, out: object | None = None) -> object
```

observe() for a whole series at once (z: times x n x axes), much faster than one call per time. Returns a dict of arrays, one row per time: position, velocity, sd, accepted and lost, or those named in `out` (also drift and weights).

### KalmanBank.start

```python
start(position: object, velocity: object | None = None, target: int = 0) -> None
```

Start a target at a known position (and velocity).

### KalmanBank.state

```python
state(model: int = 0) -> tuple
```

(states, covariance) of one model's filters: n x nx x axes and n x nx x nx.

### KalmanBank.update

```python
update(z: object, noise: object | None = None) -> object
```

Take measurements now. Several sensors at one time: one call each, so that the gate judges them apart.

## LinearModel

```python
LinearModel(A: object, H: object, Q: object, P0: object, base: int = 0, speed_state: int = -1, drift: object | None = None, name: str = 'custom') -> None
```

One kind of motion along an axis, in continuous time: x' = A x + noise of covariance Q per second; measured z = H x + noise. A, Q, P0: nx x nx, H: nx values, or nz x nx to measure several things (row 0 reads the position). P0: covariance of the states before the first measurement; the state `base` is set by the first position instead. speed_state: the state a start velocity sets (-1: none). drift: nx values that read the slow part of the velocity (None: all of it).

**Attributes**

| name | type | description |
|---|---|---|
| `A` |  | The motion: x' = A x + noise. |
| `H` |  | What is measured: z = H x + noise. |
| `P0` |  | Covariance of the states before the first measurement. |
| `Q` |  | Covariance of the noise, per second. |
| `name` |  | What the model is called. |
| `nx` |  | States per axis. |
| `nz` |  | Measured values per axis. |

## ObjectTracker

```python
ObjectTracker(boxes: bool = True, axes: int = 2, high: float = 0.5, low: float = 0.1, start: float = 0.6, confirm: int = 2, keep: float = 30.0, min_overlap: float = 0.2, min_overlap_low: float = 0.5, gate: float = 4.0, direction: float = 0.2, appearance: float = 0.5, noise: object | None = None, agility: object | None = None, speed: object | None = None, mix_scores: bool = True) -> None
```

Gives every detection of a picture or scan the number of its object, and follows the objects through misses and crossings. boxes=True: rows of x1, y1, x2, y2 matched by their overlap; False: points with `axes` numbers matched by their distance. high, low: detections from `high` on are matched first and may start objects (from `start` on), weaker ones down to `low` only continue objects; confirm: detections until an object gets a number; keep: how long it is remembered unseen. noise: spread of a detection (boxes: share of the height), agility: how much the speed changes per unit of time, speed: typical speed of new objects (None: a guess); gate: points further away than this many standard deviations don't match. direction, appearance: weights of the direction of movement and of the features.

**Attributes**

| name | type | description |
|---|---|---|
| `ids` |  | The objects followed now, in the order of the other properties; also those that are out of sight. |
| `missing` |  | Time since each was last seen: 0 for those in the last picture. |
| `positions` |  | Where they are: boxes x1, y1, x2, y2, or points. |
| `scores` |  | Of their last detections. |
| `velocities` |  | Per unit of time (boxes: of the middle). |

### ObjectTracker.reset

```python
reset() -> None
```

### ObjectTracker.update

```python
update(detections: object, scores: object | None = None, classes: object | None = None, features: object | None = None, dt: float = 1.0) -> object
```

The next picture's detections, dt after the last one's; call it for empty pictures too. scores: how sure each is; classes: only equal ones match; features: a row of numbers for how each looks (from any network). Returns the number of each detection's object, -1 for none.

## assign

```python
assign(cost: object, limit: object | None = None) -> tuple
```

Who belongs to whom: the pairs (rows, columns) with the smallest total cost, each row and column used once at most (the assignment problem). limit: a pair that costs this much or more is not made, and leaving out a pair costs `limit`; without one as many pairs are made as fit. Infinite costs are never chosen.

## constant_acceleration

```python
constant_acceleration(jerk_noise: float, speed_sd: float = 1.0, accel_sd: float = 1.0) -> fosvirta.track.LinearModel
```

Keeps its acceleration, which wanders by jerk_noise (m/s^2 per square root of a second).

## constant_velocity

```python
constant_velocity(accel_noise: float, speed_sd: float = 1.0) -> fosvirta.track.LinearModel
```

Moves on with its velocity, which wanders by accel_noise (m/s per square root of a second). speed_sd: spread of the speed at the start.

## discretize

```python
discretize(A: object, Q: object, dt: float) -> tuple
```

x' = A x + noise of covariance Q per second, over a step of dt seconds: (F, Qd) with x &lt;- F x + noise of covariance Qd.

## drift_oscillator

```python
drift_oscillator(swing_speed: float, frequency: float, drift_noise: float = 0.02, damping: float = 0.22, speed_sd: float = 0.35) -> fosvirta.track.LinearModel
```

A slow drift with a swing on top (a float in waves, a hanging load): the swing's rms speed (m/s), its angular frequency (rad/s) and damping ratio; the drift velocity wanders by drift_noise.

## number_score

```python
number_score(truth: object, given: object) -> tuple
```

How good numbers are: for every detection its true object and the one it was given (-1: none). Returns (IDF1: the share of right numbers, how often an object changed its number).

## random_walk

```python
random_walk(noise: float) -> fosvirta.track.LinearModel
```

A position that wanders by noise (m per square root of a second); no velocity.

## singer

```python
singer(accel_sd: float, tau: float, speed_sd: float = 1.0) -> fosvirta.track.LinearModel
```

Manoeuvres of random size (accel_sd, m/s^2) that last about tau seconds (Singer's model).

## wave_bank

```python
wave_bank(swing_speeds: Sequence[float] = [0.15, 0.45, 1.0], frequencies: Sequence[float] = [0.6, 0.85, 1.25], drift_noise: float = 0.02, damping: float = 0.22, speed_sd: float = 0.35) -> list[fosvirta.track.LinearModel]
```

Models for something that floats in waves of unknown height and period: one nearly calm, and one per pair of a swing speed and a frequency.
