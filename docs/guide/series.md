# Time series

`fosvirta.series` looks into long series of numbers: what comes next, what repeats, what never happened before, when something
changed, and which series are alike.

```python
import numpy as np
import fosvirta as fv
series = fv.series
rng = np.random.default_rng(0)
```

## What comes next

`forecast` continues a series and says how sure it is. It finds out by itself whether the series has a trend, whether the trend
levels off, and whether there is a season.

```python
months = np.arange(96)
sold = 200 + 1.5 * months + 30 * np.sin(2 * np.pi * months / 12) + rng.normal(0, 6, 96)
f = series.forecast(sold[:84], 12, season=12)
low, high = f.between(0.9)
print("next year", f.mean.round(), "\ntruth    ", sold[84:].round())
print("inside the 90% range:", int(((sold[84:] > low) & (sold[84:] < high)).sum()), "of 12; parts:", f.models[0]["trend"], "trend, season", f.models[0]["season"])
```

Give it a table with one row per series and it forecasts them all at once: 2,000 series of 120 months take 0.4 s. For
series that grow by shares, such as sales or passengers, forecast the logarithm.

On series whose law is known its errors are within 1 to 2.5% of the best possible, and the 90% ranges hold 88 to 89% of the
values: they don't count that the smoothing factors themselves are only estimated.

## What repeats, and what is unlike all the rest

`matrix_profile` compares every window of a series with every other one. A small distance means that this shape comes again elsewhere; the
largest distances are the oddest places.

```python
x = np.cumsum(rng.normal(size=20000)) * 0.05 + 0.5 * rng.normal(size=20000)
shape = 4 * np.sin(np.linspace(0, 3 * np.pi, 200)) * np.hanning(200)
x[3000:3200] += shape
x[15000:15200] += shape                                                                  # the same shape twice
p = series.matrix_profile(x, window=200)
first, second, distance = p.motifs(1)[0]
print("the same shape near", first, "and", second)

beat = np.exp(-((np.arange(100) - 30) / 4) ** 2) + 0.3 * np.exp(-((np.arange(100) - 55) / 10) ** 2)
heart = np.tile(beat, 120) + rng.normal(0, 0.05, 12000)
heart[7000:7100] += 0.4 * np.exp(-((np.arange(100) - 75) / 6) ** 2)                      # one beat is not like the others
print("the oddest place:", series.matrix_profile(heart, window=100).discords(1))
```

Every pair of windows is compared exactly: 100,000 windows take half a second. With `other=` the windows are looked for in another series.

## When something changed

`change_points` cuts a series where its level, its spread or its rate changes. How many cuts are worth it is decided by a penalty; the
default finds nothing in noise.

```python
y = np.concatenate([rng.normal(0, 1, 500), rng.normal(1.5, 1, 500), rng.normal(0.2, 1, 500)])
print("the level changes at", series.change_points(y))
z = np.concatenate([rng.normal(0, 1, 700), rng.normal(0, 2, 700)])
print("the spread changes at", series.change_points(z, kind="spread"))
calls = np.concatenate([rng.poisson(3, 800), rng.poisson(5, 800)])
print("the rate changes at", series.change_points(calls, kind="rate"))
```

The cuts are the best there are, not a guess: on short series they agree with trying all possibilities. A million values with 378 changes take 0.13 s.
A table with several columns is cut where they change together.

## Which series are alike

Two series may show the same thing at different speed. `dtw` stretches and squeezes one until it fits the other; `band` limits how
far. `dtw_nearest` finds the most similar rows of a table.

```python
t = np.linspace(0, 1, 200)
bump = lambda at: np.exp(-((t - at) / 0.05) ** 2)
print("the same bump a little later:", round(series.dtw(bump(0.5), bump(0.54)), 3), " without stretching:", round(float(np.linalg.norm(bump(0.5) - bump(0.54))), 3))
table = np.array([bump(a) for a in np.linspace(0.2, 0.8, 500)]) + rng.normal(0, 0.05, (500, 200))
distance, row = series.dtw_nearest(bump(0.33), table, count=3)
print("nearest rows", row, "distances", distance.round(2))
```

## Which kind of series is it?

For sorting whole series into classes (a machine's vibration, a heartbeat, a gesture) `ml.MiniRocket` turns each series into 9,996 numbers, and a
ridge classifier does the rest: see [Machine learning](ml.md#sorting-time-series).

## How fast

| What | Time | Compared with |
|---|---|---|
| Matrix profile, 100,000 windows of 100 | 0.5 s | stumpy 4.9 s |
| Change points, 20,000 values | 2.7 ms | ruptures 207 ms |
| A million warped distances of 200 values | 0.13 s | |
| One warped distance of 200 values, one thread | 0.7 µs | aeon 27 µs |
| Choosing a forecast's parts and fitting them, one thread | 1.4 ms a series | statsforecast 33 ms |

Measured on a laptop with 12 threads. The results are the same as those of the packages, except for the forecasts: there the errors were 1% larger than
statsforecast's on 100 made-up series.
