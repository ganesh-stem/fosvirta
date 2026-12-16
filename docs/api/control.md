# fosvirta.control

Control: PID controllers and a complementary attitude filter.

```python
from fosvirta import control
```

| name | summary |
|---|---|
| [`ComplementaryFilter`](#complementaryfilter) | Roll and pitch (radians) from gyro rates and an accelerometer: alpha of the gyro-integrated angle plus 1 - alpha of the accelerometer's (smooth like the... |
| [`PID`](#pid) | PID(kp, ki, kd, out_min, out_max, i_limit, d_filter, channels): update(setpoint, measurement, dt) -> output (a float for one channel and scalar inputs, else... |

## ComplementaryFilter

```python
ComplementaryFilter(alpha: float = 0.98, channels: int = 1) -> None
```

Roll and pitch (radians) from gyro rates and an accelerometer: alpha of the gyro-integrated angle plus 1 - alpha of the accelerometer's (smooth like the gyro, no drift like the accelerometer).

**Attributes**

| name | type | description |
|---|---|---|
| `pitch` | `object` | Current pitch estimate (radians). |
| `roll` | `object` | Current roll estimate (radians). |

### ComplementaryFilter.reset

```python
reset() -> None
```

### ComplementaryFilter.update

```python
update(gyro: object, accel: object, dt: float) -> object
```

One step: returns (roll, pitch).

## PID

```python
PID(kp: float = 1.0, ki: float = 0.0, kd: float = 0.0, out_min: object | None = None, out_max: object | None = None, i_limit: object | None = None, d_filter: float = 0.0, channels: int = 1) -> None
```

PID(kp, ki, kd, out_min, out_max, i_limit, d_filter, channels): update(setpoint, measurement, dt) -> output (a float for one channel and scalar inputs, else an array). The integral term (ki \* sum err \* dt) is clamped to +-i_limit; the derivative uses -d(measurement)/dt (no kick on setpoint changes), low-pass filtered with time constant d_filter seconds when > 0.

**Attributes**

| name | type | description |
|---|---|---|
| `channels` | `int` | Number of channels. |
| `d_filter` | `float` | Smoothing of the derivative term (0 = none). |
| `i_limit` | `float` | Largest absolute value of the integral term. |
| `integral` | `object` | The accumulated integral term, per channel. |
| `kd` | `float` | Derivative gain. |
| `ki` | `float` | Integral gain. |
| `kp` | `float` | Proportional gain. |
| `out_max` | `float` | Largest output. |
| `out_min` | `float` | Smallest output. |

### PID.reset

```python
reset(channel: object | None = None) -> None
```

Forget the integral and the last measurement (of one channel, or all).

### PID.update

```python
update(setpoint: object, measurement: object, dt: float) -> object
```
