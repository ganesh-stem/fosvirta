# fosvirta.track

Tracking moving targets: Kalman filters for many targets at once, banks of motion models (including switching ones), and ready-made models of motion.

```python
from fosvirta import track
```

| name | summary |
|---|---|
| [`KalmanBank`](#kalmanbank) | n targets, each followed by one Kalman filter per model; the filters' weights follow how well each predicted the measurements. |
| [`LinearModel`](#linearmodel) | One kind of motion along an axis, in continuous time: x' = A x + noise of covariance Q per second; measured z = H x + noise. |
| [`constant_acceleration`](#constant_acceleration) | Keeps its acceleration, which wanders by jerk_noise (m/s^2 per square root of a second). |
| [`constant_velocity`](#constant_velocity) | Moves on with its velocity, which wanders by accel_noise (m/s per square root of a second). |
| [`discretize`](#discretize) | x' = A x + noise of covariance Q per second, over a step of dt seconds: (F, Qd) with x &lt;- F x + noise of covariance Qd. |
| [`drift_oscillator`](#drift_oscillator) | A slow drift with a swing on top (a float in waves, a hanging load): the swing's rms speed (m/s), its angular frequency (rad/s) and damping ratio; the drift... |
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
