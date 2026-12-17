# 3D scans and change detection

`fosvirta.sim` can build a 3D map from range scans and measure what moved between two scans of the same place (a rock
face, a stockpile, a building site, a seabed): it aligns the scans, measures the distance between their surfaces,
says which changes are bigger than the measurement noise, groups them into objects and follows blocks and slow creep.
Points are always rows of `(x, y, z)`.

## A 3D map from range scans

`VoxelMap` is a sparse occupancy map. Three filters keep out false hits: an intensity filter (a snowflake's echo is much
dimmer than a surface's), a repetition filter (`confirm`: a voxel counts only once points land in it in that many different
scans) and free-space updates (with the sensor position, every ray clears the voxels it passes through, so what moved
away is erased):

```python
import numpy as np
import fosvirta as fv
sim = fv.sim

rng = np.random.default_rng(0)
wall = np.array([[10.0, y, z] for y in np.arange(-4, 4.01, 0.25) for z in np.arange(-4, 4.01, 0.25)])
vm = sim.VoxelMap(voxel=0.5, confirm=3)
for _ in range(3):
    snow = rng.uniform([2, -4, -4], [8, 4, 4], (20, 3))        # different in every scan
    vm.add_scan(np.vstack([wall, snow]))
occupied = vm.occupied                                         # voxel centres
print(len(occupied), "occupied voxels, all on the wall:", bool((occupied[:, 0] > 9).all()))
```

`is_occupied(points)`, `probability(points)` and `raycast(origin, directions, max_range)` query the map.

## Two scans of one face

The two surveys below are made of 40,000 points each; between them a block of the face, 1 m x 2 m, moved out by 0.3 m,
and the second survey is registered a little off (turned by 1 degree and shifted by about 10 cm):

```python
def survey(seed, lift=None):
    rng = np.random.default_rng(seed)
    g = np.arange(0, 10, 0.05)
    x, y = np.meshgrid(g, g, indexing="ij")
    x = x.ravel() + rng.uniform(-0.025, 0.025, x.size)
    y = y.ravel() + rng.uniform(-0.025, 0.025, y.size)
    z = 0.5 * np.sin(0.8 * x) * np.cos(0.6 * y) + 0.2 * np.sin(0.3 * x + 0.2 * y) + 0.01 * rng.standard_normal(x.size)
    if lift:
        x0, x1, y0, y1, dz = lift
        z = z + dz * ((x >= x0) & (x < x1) & (y >= y0) & (y < y1))
    return np.c_[x, y, z]

before = survey(1)
after = survey(2, lift=(4, 5, 4, 6, 0.3))
c, s = np.cos(0.017), np.sin(0.017)
turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
after_off = after @ turn.T + [0.1, -0.05, 0.04]
```

## Aligning the scans: ICP

`icp(source, target)` finds the rigid motion that takes one scan onto the other: point-to-plane ICP, from coarse to fine
voxel sizes, with a Tukey robust kernel so that the part that really moved does not drag the fit. It returns a dict with
a 4x4 `transformation`, the `fitness` (the share of source points that found a partner) and the `rmse`:

```python
r = sim.icp(after_off, before)
aligned = sim.apply_transform(r["transformation"], after_off)
print(f"fitness {r['fitness']:.2f}, rmse {r['rmse']:.3f} m, residual offset {np.abs(aligned - after).max():.3f} m")
```

## Measuring change: M3C2

M3C2 measures the distance between two surfaces along the surface normal, at chosen **core points**, so it is not thrown
by rough or sloping ground the way a point-to-point distance is. At each core point it fits a normal on the first scan, takes
the points of each scan inside a cylinder along it, and compares their mean (or median) positions. Give the sensor's
`viewpoint` so that all normals face it; that fixes the sign of the distances.

```python
core = sim.voxel_downsample(before, 0.2)                       # one core point per 0.2 m voxel
core = core[(core[:, 0] > 1) & (core[:, 0] < 9) & (core[:, 1] > 1) & (core[:, 1] < 9)]
res = sim.m3c2(before, aligned, core, viewpoint=[5, 5, 60], sigma_rand=[0.01, 0.01])
moved = res.significant_ep.astype(bool)
big = moved & (np.abs(res.distance) > 0.1)
print(f"{len(core)} core points: {moved.sum()} above the level of detection, {big.sum()} of them by more than 10 cm "
      f"(mean {res.distance[big].mean():.2f} m)")
```

A difference only counts as change when it is bigger than the **level of detection** (95%). The result holds two:
`lod` (classic: from the spread of the points in each cylinder and the registration error) and `lod_ep` (from the
measurement errors you give as `sigma_rand`, the random error per point, and `sigma_sys`, the systematic error of each scan
along the normal, so random error averages out over the points and registration error does not). `significant` and
`significant_ep` mark the core points above each. At 95%, about 1 in 20 unchanged points is flagged by chance, which is what
the level means. `res.with_levels(...)` recomputes the levels with other errors, `res.stable_spread()` estimates the
registration error from the unchanged surface, and `res.measurable(max_spread)` marks the core points where each
cylinder holds a single surface (at a step edge it holds two, and the mean then means nothing).

## Change objects and volumes

`change_objects` groups the significant core points into objects, loss and gain apart. The volume is the 2.5D volume
between the two surfaces: the object's points are laid on a grid across its mean normal, and each cell keeps its deepest change.

```python
for o in sim.change_objects(res, core_spacing=0.2, min_points=10):
    print(f"sign {o['sign']:+d}: {len(o['index'])} core points, area {o['area']:.2f} m2, "
          f"mean distance {o['mean_distance']:+.2f} m, volume {o['volume']:.2f} m3")
```

## How far did a block move?

`track_regions` registers the patch of the first scan around each centre onto the second scan and reports how far the
patch moved and how much it turned, which shows a block leaning out before it falls. It handles many centres in parallel
and returns `None` where a patch holds too few points.

```python
g = np.arange(3.5, 6.5, 0.04)
gx, gy = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
keep = np.hypot(gx - 5, gy - 5) <= 1.4
bx, by = gx[keep], gy[keep]
bz = 0.45 * np.exp(-((bx - 5) ** 2 + (by - 5) ** 2) / 0.5) + 0.15 * np.sin(6 * bx) * np.cos(5 * by)
block = np.c_[bx, by, bz]                                      # a mound
c, s = np.cos(np.radians(4)), np.sin(np.radians(4))
turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
slid = (block - [5, 5, 0]) @ turn.T + [5, 5, 0] + [0.12, -0.05, 0.03]    # it slid and turned 4 degrees
out = sim.track_regions(block, slid, [[5, 5, 0.3], [50, 50, 0]], radius=1.2, search_factor=1.4,
                        max_distance=0.4, robust_k=0.1, normal_radius=0.2)
print(f"moved {out[0]['distance']:.3f} m, turned {out[0]['rotation_deg']:.1f} degrees; empty patch: {out[1]}")
```

## Slow creep over many surveys

Movement that stays below the level of detection of any one pair of surveys can still show over a series. `kalman_series`
runs a constant-velocity Kalman filter and smoother at every core point over the M3C2 distances of each epoch to epoch 0
(`times`, then arrays of shape `(epochs, points)` for the distances and their variances; NaN where a survey has no data). It
returns the smoothed displacement and velocity with their standard deviations:

```python
days = np.arange(8.0) * 7
velocity = np.array([0.0, 0.002, 0.010])                       # m per day at three points
dist = velocity * days[:, None] + rng.normal(0, 0.01, (8, 3))
var = np.full((8, 3), 0.01 ** 2)
k = sim.kalman_series(days, dist, var, q=1e-9)
print("velocity (m/day):", k["velocity"][-1].round(4), "+-", k["velocity_sd"][-1].round(4))
```

`q` is the noise on the acceleration; a smaller value trusts a steady rate more.
