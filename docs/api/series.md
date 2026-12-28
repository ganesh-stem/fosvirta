# fosvirta.series

Time series: forecasts, what repeats and what is odd (matrix profile), change points, and warped distances.

```python
from fosvirta import series
```

| name | summary |
|---|---|
| [`Forecast`](#forecast) | What series.forecast gives. |
| [`MatrixProfile`](#matrixprofile) | What series.matrix_profile found. |
| [`change_points`](#change_points) | Where a series (or rows of several columns that change together) changes: the places at which new parts begin. |
| [`dtw`](#dtw) | How far two series (or each row of a from each row of b) are apart when one may run ahead of or behind the other by up to `band`: a share of the length, a... |
| [`dtw_nearest`](#dtw_nearest) | The `count` rows of `among` nearest to each query by dtw, exact: (distances, rows). |
| [`forecast`](#forecast) | What comes next in a series (or in each row of a table of series), and how sure that is: exponential smoothing with a level, a trend that may level off, and... |
| [`matrix_profile`](#matrix_profile) | For every window of `window` values the most similar other window of the series (or of `other`), after each is brought to mean 0 and sd 1. |

## Forecast

What series.forecast gives. For one series the arrays have one axis, for several one row each.

**Attributes**

| name | type | description |
|---|---|---|
| `fitted` |  | One step ahead within the series. |
| `mean` |  | The forecast. |
| `models` |  | Of every series: which parts it has and how fast they follow the errors. |
| `sd` |  | Its standard error: grows with every step. |

### Forecast.between

```python
between(share: float = 0.9) -> tuple
```

(low, high): the true values lie between them with that chance.

## MatrixProfile

What series.matrix_profile found.

**Attributes**

| name | type | description |
|---|---|---|
| `distance` |  | For every window how far the most similar other one is (inf: left out). |
| `nearest` |  | Where that one starts (-1: none). |
| `window` | `int` |  |

### MatrixProfile.discords

```python
discords(count: int = 1, apart: int | None = None) -> object
```

Where the windows start that are farthest from everything else: what never happened before.

### MatrixProfile.motifs

```python
motifs(count: int = 1, apart: int | None = None) -> list
```

The most similar pairs of windows as (first, second, distance), none closer than `apart` (default: a window) to an earlier one.

## change_points

```python
change_points(x: object, kind: str = 'level', penalty: float | None = None, least: int = 1, scaled: bool = False) -> object
```

Where a series (or rows of several columns that change together) changes: the places at which new parts begin. The best cut there is, by the likelihood less a
`penalty` for each change (default: (numbers per part + 2) \* log(n); larger: fewer changes). kind: 'level' (the mean moves, the noise stays; its sd is measured,
or 1 if scaled), 'spread' (mean and spread may move), 'rate' (counts whose rate moves). least: values in a part.

## dtw

```python
dtw(a: object, b: object, band: object = 0.1, threads: int = 0) -> object
```

How far two series (or each row of a from each row of b) are apart when one may run ahead of or behind the other by up to `band`: a share of the length, a whole
number of steps, or None for any. The root of the summed squares along the best way.

## dtw_nearest

```python
dtw_nearest(queries: object, among: object, band: object = 0.1, count: int = 1, threads: int = 0) -> tuple
```

The `count` rows of `among` nearest to each query by dtw, exact: (distances, rows).

## forecast

```python
forecast(x: object, steps: int, season: int | None = None, trend: str | None = None, must_season: bool = False, threads: int = 0) -> fosvirta.series.Forecast
```

What comes next in a series (or in each row of a table of series), and how sure that is: exponential smoothing with a level, a trend that may level off, and a season.
Which of these a series has is chosen by itself. season: the steps after which the pattern repeats (12 for months). For series that grow by shares, forecast their logarithm.

## matrix_profile

```python
matrix_profile(x: object, window: int, other: object | None = None, apart: int | None = None, threads: int = 0) -> fosvirta.series.MatrixProfile
```

For every window of `window` values the most similar other window of the series (or of `other`), after each is brought to mean 0 and sd 1. Windows that start fewer
than `apart` steps from each other are not compared (default: a quarter of the window and one). Exact. NaN and windows that do not move are left out.
