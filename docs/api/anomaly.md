# fosvirta.anomaly

Anomaly detection on sensor streams: window features, detectors and alarms.

```python
from fosvirta import anomaly
```

| name | summary |
|---|---|
| [`Alarm`](#alarm) | Per stream: the mean of the last `smooth` scores; alarming while it is above the threshold. |
| [`Cusum`](#cusum) | CUSUM change detection per stream: finds small persistent shifts (a slow drift, a creeping score) that no single reading shows. |
| [`ReconstructionDetector`](#reconstructiondetector) | Trained on normal rows only; score(x) is the mean squared reconstruction error in standardized units (high: unlike anything seen in training). |
| [`WindowFeatures`](#windowfeatures) | Every `stride` steps, the last `window` steps of a stream become one row of statistics per channel (mean, std, min, max, delta = last - first, roughness =... |
| [`roc_auc`](#roc_auc) | Area under the ROC curve: the chance an anomalous row (label 1) scores above a normal one (0). |

## Alarm

```python
Alarm(threshold: float, smooth: int = 3) -> None
```

Per stream: the mean of the last `smooth` scores; alarming while it is above the threshold.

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

## roc_auc

```python
roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float
```

Area under the ROC curve: the chance an anomalous row (label 1) scores above a normal one (0).
