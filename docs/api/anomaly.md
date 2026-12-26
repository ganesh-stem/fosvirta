# fosvirta.anomaly

Anomaly and fault detection on sensor streams: window features, detectors and alarms; residuals between what a machine measures and what it should, alarm lines for a wanted number of false alarms per hour, faults found and named, and planned responses.

```python
from fosvirta import anomaly
```

| name | summary |
|---|---|
| [`Alarm`](#alarm) | Per stream: the mean of the last `smooth` scores; alarming once it has been above the threshold for `hold` scores in a row, until it is not. |
| [`Cusum`](#cusum) | CUSUM change detection per stream: finds small persistent shifts (a slow drift, a creeping score) that no single reading shows. |
| [`FaultDetector`](#faultdetector) | Watches the readings of machines (best: residuals, ResidualMonitor), raises an alarm when they stop looking normal and names the fault. |
| [`FaultWatch`](#faultwatch) | Live: FaultDetector.watch(n) gives one. |
| [`ReconstructionDetector`](#reconstructiondetector) | Trained on normal rows only; score(x) is the mean squared reconstruction error in standardized units (high: unlike anything seen in training). |
| [`ResidualMonitor`](#residualmonitor) | What machines measure against what a model says they should, as numbers that stay near 0 while all is well: feed them to FaultDetector. |
| [`ResidualSignal`](#residualsignal) | How one signal is compared with what is expected (ResidualMonitor). |
| [`Response`](#response) | What to do about one fault (ResponsePlan): action; how many seconds it takes; quiet: seconds after it before the readings count again; after `tries` times,... |
| [`ResponsePlan`](#responseplan) | What to do when an alarm goes off, for n machines (None: one). |
| [`WindowFeatures`](#windowfeatures) | Every `stride` steps, the last `window` steps of a stream become one row of statistics per channel (mean, std, min, max, delta = last - first, roughness =... |
| [`alarm_line`](#alarm_line) | The line that normal scores stay above for `hold` readings in a row only per_hour times an hour. |
| [`roc_auc`](#roc_auc) | Area under the ROC curve: the chance an anomalous row (label 1) scores above a normal one (0). |

## Alarm

```python
Alarm(threshold: float, smooth: int = 3, hold: int = 1) -> None
```

Per stream: the mean of the last `smooth` scores; alarming once it has been above the threshold for `hold` scores in a row, until it is not. (alarm_line finds the threshold for a wanted number of false alarms per hour.)

**Attributes**

| name | type | description |
|---|---|---|
| `threshold` | `float` | The score above which an alarm fires. |

### Alarm.alarming

```python
alarming(id: int) -> bool
```

### Alarm.level

```python
level(id: int) -> float
```

### Alarm.reset

```python
reset(id: int) -> None
```

### Alarm.update

```python
update(id: int, score: float) -> bool
```

Add a score of stream id; returns whether it alarms now.

### Alarm.update_many

```python
update_many(ids: object, scores: object) -> object
```

## Cusum

```python
Cusum(target: float, slack: float, threshold: float, two_sided: bool = False) -> None
```

CUSUM change detection per stream: finds small persistent shifts (a slow drift, a creeping score) that no single reading shows. level = max(0, level + value - target - slack) (and downward too with two_sided); alarming while level > threshold. Cusum.fit(normal_values) sets target = mean, slack = k sd, threshold = h sd.

**Attributes**

| name | type | description |
|---|---|---|
| `slack` | `float` | The allowance k subtracted from each score before it is added up. |
| `target` | `float` | The normal level the scores are compared with. |
| `threshold` | `float` | The score above which an alarm fires. |
| `two_sided` | `bool` | Whether drifts in both directions are detected. |

### Cusum.alarming

```python
alarming(id: int) -> bool
```

### Cusum.fit

```python
fit(normal_values: object, k: float = 0.5, h: float = 5.0, two_sided: bool = False) -> fosvirta.anomaly.Cusum
```

### Cusum.level

```python
level(id: int) -> float
```

### Cusum.reset

```python
reset(id: int) -> None
```

### Cusum.update

```python
update(id: int, value: float) -> bool
```

Add a value of stream id; returns whether it alarms now.

### Cusum.update_many

```python
update_many(ids: object, values: object) -> object
```

## FaultDetector

```python
FaultDetector(signals: Sequence[str], window: int = 15, hold: int = 4, lasting: int = 5, clip: float = 12.0, patterns: object | None = 'pca', stride: int = 0, num_threads: int = 0) -> None
```

Watches the readings of machines (best: residuals, ResidualMonitor), raises an alarm when they stop looking normal and names the fault. fit(normal), calibrate(other normal, rate, per_hour), optionally learn_names(runs, faults, starts), then run(series) or watch().step(reading). The score looks back over `window` readings; it is the largest of: each signal's mean (level), its mean over `lasting` windows (small shifts that stay), its change from reading to reading (rough: too much, still: too little), and the reconstruction error of the whole window (patterns), each divided by its line. An alarm: `hold` readings in a row above 1. patterns: 'pca', None (only the limits of the signals) or a ReconstructionDetector whose options are used. NaN is a reading that is missing: it raises no alarm. 0 is a reading: a signal that stays at 0 looks like a frozen sensor. To leave out a signal, or one check of it: switch_off().

**Attributes**

| name | type | description |
|---|---|---|
| `hold` |  | Readings in a row with a score above 1 that make an alarm. |
| `limits` |  | dict of arrays, per signal in standard deviations: level (how far the mean over a window may lie from normal), lasting (the same over the longer window), rough and still (the mean change from reading to reading, at most and at least). It is a copy: change it, then assign it. A kind that is not in the dict keeps its limits. To switch a check off, switch_off() is easier than a limit that is never reached (inf; still: 0). |
| `mean` |  | The normal mean of each signal. |
| `names` |  | The faults it has learned to name. |
| `pattern_line` |  | The limit of the score that says whether the signals move together as usual. |
| `sd` |  | The normal standard deviation of each signal. |
| `signals` |  | Names of the signals. |
| `signs` |  | The signals that each learned fault shows in. |
| `switched_off` |  | dict of the signals of which something is switched off: the names of those checks. |
| `window` |  | Readings that the score looks back over. |

### FaultDetector.calibrate

```python
calibrate(normal: object, rate: float, per_hour: float = 0.1) -> fosvirta.anomaly.FaultDetector
```

Set the lines from OTHER normal readings, `rate` a second, so that false alarms come about per_hour times an hour and machine: one line for every limit, all moved by one factor so that together they give this rate.

### FaultDetector.fit

```python
fit(normal: object) -> fosvirta.anomaly.FaultDetector
```

Learn from normal readings: (readings, signals), (readings, machines, signals), or a list of such arrays of any length. NaN: a reading that is missing.

### FaultDetector.learn_names

```python
learn_names(runs: object, faults: Sequence[str], starts: object, signs: object | None = None) -> dict
```

Learn to name faults from runs with one known fault each: its name per machine, and the reading at which it starts. Learns from the window after each run's first alarm. When the signal furthest from normal is not one that the likeliest fault shows in, the name is 'unknown'; those signals are learned, or given as signs={fault: [signals]}. Returns how many runs of each fault raised an alarm.

### FaultDetector.load

```python
load(path: str) -> fosvirta.anomaly.FaultDetector
```

### FaultDetector.run

```python
run(series: object) -> dict
```

Every reading of a series (readings, signals) or (readings, machines, signals): dict of score (above 1: over the line; NaN until a window is full), alarm, and per machine first (the reading of its first alarm, -1: none), name ('unknown': none of the learned faults), check (the one that raised it: level, lasting, rough, still or patterns), signal (furthest from normal; for patterns the one that does not go with the others), how (what is wrong with it: high, low, rough, still, or only apart from the others) and probability.

### FaultDetector.save

```python
save(path: str) -> None
```

### FaultDetector.switch_off

```python
switch_off(signals: object, checks: object | None = None) -> fosvirta.anomaly.FaultDetector
```

These checks of these signals (a name or a list of them) raise no alarm any more: 'level' (the mean of a window), 'lasting' (the mean of several), 'rough' (changes too much), 'still' (changes too little: frozen), 'patterns' (moves with the other signals as usual). checks=None: all of them, as if the signal were not there. Before calibrate(), the checks that are left share the whole rate of false alarms; after it, there are fewer than asked for. Watches made before keep what they had.

### FaultDetector.switch_on

```python
switch_on(signals: object, checks: object | None = None) -> fosvirta.anomaly.FaultDetector
```

The opposite of switch_off, with the limits that they had. calibrate() again to have the rate of false alarms right.

### FaultDetector.watch

```python
watch(n: int | None = None) -> fosvirta.anomaly.FaultWatch
```

A FaultWatch of n machines (None: one, without an axis for it), with the detector as it is now.

## FaultWatch

Live: FaultDetector.watch(n) gives one. step(reading) after each reading; the same results as FaultDetector.run.

**Attributes**

| name | type | description |
|---|---|---|
| `alarm` |  | Whether an alarm is on. |
| `check` |  | Which check raised it, by the name that FaultDetector.switch_off takes: level, lasting, rough, still or patterns. |
| `how` |  | What is wrong with it: high, low, rough or still; apart: nothing by itself, it only does not go with the others. |
| `name` |  | Of the last alarm that began (None: there was none). |
| `probability` |  | Of the likeliest known fault. |
| `score` |  | Above 1: over the line. NaN until a window is full. |
| `signal` |  | The signal furthest from normal when it began (an alarm of the patterns: the one that does not go with the others). |
| `started` |  | Whether one began with the last reading. |

### FaultWatch.forget

```python
forget(machine: int | None = None) -> None
```

As if its readings so far had been missing (it was repaired): the next ones count at once.

### FaultWatch.reset

```python
reset(machine: int | None = None) -> None
```

One machine (None: all) starts again: no score until its window is full.

### FaultWatch.step

```python
step(reading: object, ignored: object | None = None) -> object
```

One reading of every machine. NaN: it is missing. (0 is a reading: a signal that stays at 0 looks like a frozen sensor.) ignored: signals that do not count, whatever their reading is and whatever they said before: their names, or a mask (signals,) or (machines, signals). Returns where an alarm began with it.

## ReconstructionDetector

```python
ReconstructionDetector(method: str = 'pca', components: int = 0, variance: float = 0.9, t2_weight: float = 0.0, t2_combine: str = 'sum', hidden: Sequence[int] = [32], bottleneck: int = 8, epochs: int = 60, batch_size: int = 64, lr: float = 0.001, seed: int = 0, num_threads: int = 0) -> None
```

Trained on normal rows only; score(x) is the mean squared reconstruction error in standardized units (high: unlike anything seen in training). method 'pca' (components, or the fewest explaining `variance`) or 'autoencoder' (hidden widths, a bottleneck, Adam on the MSE). pca with t2_weight > 0 also adds Hotelling's T^2 (how far out along the components a row lies: catches a level drifting out of range, which the reconstruction error cannot see); t2_combine 'max' scores the larger of the two, each over its training 99th percentile (an alarm when either is unusual).

**Attributes**

| name | type | description |
|---|---|---|
| `fitted` | `bool` | True once the detector has been fitted. |
| `n_components` | `int` | Number of components the detector keeps. |
| `n_features` | `int` | Number of features per row. |
| `threshold` | `float` | The score above which an alarm fires. |

### ReconstructionDetector.calibrate

```python
calibrate(x: object, q: float = 0.99) -> float
```

Set the threshold to the q-quantile of the scores of these held-out normal rows; returns it.

### ReconstructionDetector.fit

```python
fit(x: object) -> fosvirta.anomaly.ReconstructionDetector
```

Fit on rows of normal behaviour (rows x features).

### ReconstructionDetector.load

```python
load(path: str) -> fosvirta.anomaly.ReconstructionDetector
```

### ReconstructionDetector.predict

```python
predict(x: object) -> object
```

score > threshold per row.

### ReconstructionDetector.reconstruct

```python
reconstruct(x: object) -> object
```

The rebuilt rows, in the original units.

### ReconstructionDetector.save

```python
save(path: str) -> None
```

### ReconstructionDetector.score

```python
score(x: object) -> object
```

Anomaly score per row.

## ResidualMonitor

```python
ResidualMonitor(signals: object, n: int | None = None) -> None
```

What machines measure against what a model says they should, as numbers that stay near 0 while all is well: feed them to FaultDetector. signals: a list of ResidualSignal, (name, kind) or names (level). n machines at once; n=None: one, without an axis for it. A reading that is NaN is missing: the signal keeps its last residual and the next reading is compared over the whole gap.

**Attributes**

| name | type | description |
|---|---|---|
| `names` |  | Names of the signals. |

### ResidualMonitor.reset

```python
reset(machine: int | None = None) -> None
```

### ResidualMonitor.run

```python
run(measured: object, expected: object, dt: float, num_threads: int = 0) -> object
```

The same over recorded series (readings first), from a fresh start.

### ResidualMonitor.step

```python
step(measured: object, expected: object, dt: float) -> object
```

One reading of every machine, dt seconds after the last: the residuals. The first reading of a signal gives 0 (level: its difference).

## ResidualSignal

```python
ResidualSignal(name: str, kind: str = 'level', forget: float = 8.0, wrap: float = 0.0) -> None
```

How one signal is compared with what is expected (ResidualMonitor). kind: 'level' measured - expected; 'change' how much faster it changes than expected, per second; 'drift' its movement that an expected RATE does not explain, summed with a slow leak; 'integral' the leaky sum of (measured - expected) dt; 'silence' seconds since the last reading. forget: s in which drift and integral lose 63 % of an old error. wrap: a full turn (2 pi, 360) for angles.

**Attributes**

| name | type | description |
|---|---|---|
| `forget` |  | Seconds in which drift and integral lose 63 % of an old error. |
| `kind` |  | How it is compared: 'level', 'change', 'drift', 'integral' or 'silence'. |
| `name` |  | What the signal is called. |
| `wrap` |  | The full turn of an angle, 360 or 2 pi (0: not an angle). |

## Response

```python
Response(action: str, seconds: float = 0.0, quiet: float = 1.0, tries: int | None = None, then: str = '', ignore: Sequence[str] = [], stop: bool = False) -> None
```

What to do about one fault (ResponsePlan): action; how many seconds it takes; quiet: seconds after it before the readings count again; after `tries` times, `then` instead; ignore: signals that no longer count from now on; stop: later alarms of the machine are not answered (after `then`, if there is one).

**Attributes**

| name | type | description |
|---|---|---|
| `action` |  | What to do. |
| `ignore` |  | Signals that no longer count from then on. |
| `quiet` |  | Seconds after it before the readings count again. |
| `seconds` |  | How long it takes. |
| `stop` |  | Whether the last action ends the answers to this machine's alarms. |
| `then` |  | What comes after that many tries (empty: the same again). |
| `tries` |  | How often it is tried before `then`. |

## ResponsePlan

```python
ResponsePlan(responses: dict, detector: fosvirta.anomaly.FaultDetector, n: int | None = None) -> None
```

What to do when an alarm goes off, for n machines (None: one). responses: {fault: action, Response or dict of its arguments}; 'unknown' answers alarms that have no name, '\*' every one without a response of its own. detector: the FaultDetector whose names and signals are meant. While an action runs, and for its quiet time afterwards, the machine's alarms are not answered. Then the watch forgets what it saw until then: if the fault is still there, a new alarm begins and is answered. Signals that no longer count (`ignored`) are left out by the watch from then on: give it the readings as they are.

**Attributes**

| name | type | description |
|---|---|---|
| `action` |  | Under way (None: nothing). |
| `began` |  | Begun with the last reading (None: nothing). |
| `done` |  | Whose time ended with this reading. |
| `ignored` |  | Signals whose next reading does not count (step() has told the watch). |
| `stopped` |  | Whether its alarms are no longer answered (Response.stop). |

### ResponsePlan.reset

```python
reset(machine: int | None = None) -> None
```

### ResponsePlan.step

```python
step(dt: float, watch: fosvirta.anomaly.FaultWatch) -> object
```

After every FaultWatch.step, dt seconds after the last: the action that begins now, per machine (None: none). Tells the watch which signals no longer count.

## WindowFeatures

```python
WindowFeatures(channels: int, window: int = 60, stride: int = 10, stats: Sequence[str] = ['mean', 'std', 'min', 'max', 'delta', 'roughness']) -> None
```

Every `stride` steps, the last `window` steps of a stream become one row of statistics per channel (mean, std, min, max, delta = last - first, roughness = mean |change per step|).

**Attributes**

| name | type | description |
|---|---|---|
| `channels` | `int` | Number of channels. |
| `feature_count` | `int` | Number of features produced per window. |

### WindowFeatures.clear

```python
clear() -> None
```

### WindowFeatures.feature_names

```python
feature_names(channel_names: Sequence[str] = []) -> list[str]
```

### WindowFeatures.push

```python
push(id: int, values: object) -> object
```

One step of stream `id`: the window's features when one completed, else None.

### WindowFeatures.push_many

```python
push_many(ids: object, values: object) -> tuple
```

One step of several streams (ids, values rows x channels): (ids whose window completed, their feature rows).

### WindowFeatures.reset

```python
reset(id: int) -> None
```

Forget a stream (an episode ended, a sensor restarted).

### WindowFeatures.transform

```python
transform(series: object) -> object
```

Every window of one series (steps x channels) at once: the rows push() would give.

## alarm_line

```python
alarm_line(scores: object, rate: float, per_hour: float, hold: int = 1, peaks: int = 200) -> float
```

The line that normal scores stay above for `hold` readings in a row only per_hour times an hour. scores: (readings,) or (readings, machines), `rate` readings a second, or a list of 1-D arrays of any length. With enough hours it is counted; with fewer it is read off a tail fitted to the `peaks` highest separate peaks.

## roc_auc

```python
roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float
```

Area under the ROC curve: the chance an anomalous row (label 1) scores above a normal one (0).
