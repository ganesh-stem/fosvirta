# fosvirta.sim

Simulation and scans: grids and 3-D box worlds, ray casting (LiDAR), local maps, collision tests, map generators, path planners (A*, RRT*, BIT*, FMT*), collision avoidance between agents, pickup tours, a particle-filter search map, a 3-D voxel map, and the comparison of 3-D scans (ICP alignment, M3C2 distances, change objects, block tracking, Kalman series).

```python
from fosvirta import sim
```

| name | summary |
|---|---|
| [`BoxWorld`](#boxworld) | A 3D world of axis-aligned boxes (rows of x0, y0, z0, x1, y1, z1) with a bounding-volume hierarchy: range sensors, sphere collisions and clearances for many... |
| [`Grid`](#grid) | An occupancy map: Grid(array of shape (height, width), nonzero = solid) or Grid(width, height). |
| [`M3C2Result`](#m3c2result) | M3C2 distances at the core points with levels of detection (see fosvirta.sim.m3c2). |
| [`SearchMap`](#searchmap) | Where a lost or moving target probably is: a weighted particle cloud (Bayesian search, as SAROPS), 2D or 3D. |
| [`VoxelMap`](#voxelmap) | A sparse 3D occupancy map from range scans (LiDAR, depth cameras) that keeps out false hits and moving objects: min_intensity drops faint echoes (snow,... |
| [`apply_transform`](#apply_transform) | Points moved by a 4x4 rigid transform. |
| [`avoid`](#avoid) | Collision avoidance for many agents at once (ships, drones, robots, crowds, game units): returns new velocities (n, 2) close to the preferred ones that keep... |
| [`caves`](#caves) | Organic caves (cellular automaton): random fill, then smoothing. |
| [`change_objects`](#change_objects) | Clusters of significant change (loss and gain apart), each a dict: sign, index (core points), centroid, area, mean_distance and volume (2.5D swept volume:... |
| [`colregs_situation`](#colregs_situation) | The rules-of-the-road situation with another vessel: 0 clear, 1 head-on, 2 give-way (it is on our starboard side), 3 stand-on, 4 overtaking. |
| [`descend`](#descend) | Paths from many start cells down a distance_field to its goals (one Dijkstra, any number of starts). |
| [`discs_free`](#discs_free) | For each (x, y): True if a disc of radius r there overlaps no solid cell. |
| [`distance_field`](#distance_field) | Travel distance from every cell to the nearest goal cell (rows of x, y), shape (height, width); inf on solid or unreachable cells. |
| [`estimate_normals`](#estimate_normals) | Surface normals at the queries (default: the points) by a plane fit of the points within `radius` (the nearest max_neighbors if more). |
| [`find_paths`](#find_paths) | Shortest paths (A\*, optimal) for many (start, goal) cell pairs at once, in parallel. |
| [`free_points`](#free_points) | n random spawn points (rows of x, y) where a disc of radius r is free, at least min_spacing apart. |
| [`icp`](#icp) | Point-to-plane ICP taking `source` onto `target`, coarse to fine over the voxel sizes (pairs within 3 x voxel, Tukey kernel 1.5 x voxel or robust_k, so... |
| [`intercept_time`](#intercept_time) | Time for a vehicle at start moving at speed to meet a target at position moving at velocity (inf if it never can). |
| [`kalman_series`](#kalman_series) | Constant-velocity Kalman filter and RTS smoother per point over the M3C2 distances of each epoch to epoch 0 (Winiwarter et al. |
| [`line_of_sight`](#line_of_sight) | True if the straight line between the two points crosses no solid cell. |
| [`local_map`](#local_map) | Occupancy patches (n, cells, cells) covering +-extent around each pose (map-aligned, or turning with the heading). |
| [`m3c2`](#m3c2) | M3C2 distances from scan points1 to scan points2 at the core points (Lague, Brodu & Leroux 2013). |
| [`maze`](#maze) | A maze of cols x rows corridor cells, (cols \* (corridor + wall) + wall) cells wide. |
| [`move`](#move) | Moves many agents one step. |
| [`nearest_neighbors`](#nearest_neighbors) | Each point's k nearest other points within max_dist, nearest first: (indices (n, k), -1 where fewer; distances (n, k), inf there). |
| [`overlapping_pairs`](#overlapping_pairs) | Pairs (i, j), i &lt; j, of discs that overlap (one radius, or one per point): an (m, 2) array, sorted. |
| [`path_valid`](#path_valid) | Whether a whole path is collision-free for a robot of `radius`. |
| [`plan_path`](#plan_path) | A collision-free path for a robot of `radius` from start to goal within the bounds lo / hi. |
| [`plan_pickups`](#plan_pickups) | The best order to collect moving targets (2D or 3D): each leg intercepts the target at full speed; a tour's value is the sum of value \* exp(-arrival / tau)... |
| [`random_obstacles`](#random_obstacles) | A walled map with `count` random rectangles (sides min_size..max_size cells). |
| [`ray_fan`](#ray_fan) | Unit ray directions (horizontal \* vertical, 3) in the agent's frame: `horizontal` over h_fov radians around +x (2 pi: evenly all around), `vertical` rows... |
| [`raycast`](#raycast) | Range sensors for many poses (rows of x, y, heading in radians); angles relative to the heading, in radians. |
| [`regions`](#regions) | Connected free areas (4-neighbour moves): (labels of shape (height, width), -1 on solid cells; count). |
| [`rooms`](#rooms) | Up to max_rooms non-overlapping rooms joined by corridors `corridor` cells wide (all reachable), carved out of solid rock. |
| [`shortcut_path`](#shortcut_path) | Shortcut a path: join random pairs of its points directly when the edge is free. |
| [`track_regions`](#track_regions) | Rigid motion of the rock around each centre between two scans: ICP of the patch of points1 within `radius` onto the patch of points2 within radius x... |
| [`visible_pairs`](#visible_pairs) | Who sees whom: pairs (i, j), sorted, where agent j is within max_range of agent i, inside i's field of view (fov: the full angle in radians around its... |
| [`voxel_downsample`](#voxel_downsample) | One centroid per occupied voxel of edge `voxel` (rows of x, y, z), ordered by voxel: core points for m3c2. |

## BoxWorld

```python
BoxWorld(boxes: object, leaf_size: int = 4) -> None
```

A 3D world of axis-aligned boxes (rows of x0, y0, z0, x1, y1, z1) with a bounding-volume hierarchy: range sensors, sphere collisions and clearances for many agents at once.

**Attributes**

| name | type | description |
|---|---|---|
| `boxes` | `object` | The boxes, one row (x0, y0, z0, x1, y1, z1) each. |

### BoxWorld.clearance

```python
clearance(points: object, max_distance: float, threads: int = 0) -> object
```

Distance from each point to the nearest box (0 inside), at most max_distance.

### BoxWorld.raycast

```python
raycast(origins: object, directions: object, max_range: float, yaw: object | None = None, ground: object | None = None, return_hits: bool = False, threads: int = 0) -> object
```

Distances (n, R) from each origin along each direction to the first box (or the ground plane z = ground), max_range when nothing is closer. yaw (n radians): turn the directions with each agent's heading (directions in the agent's frame: x ahead, y left, z up). return_hits: also the box index hit (-1: ground or nothing).

### BoxWorld.sphere_hits

```python
sphere_hits(centers: object, radius: float, threads: int = 0) -> object
```

The index of a box each sphere touches (-1: none).

## Grid

```python
Grid(cells_or_width: object, height: object | None = None) -> None
```

An occupancy map: Grid(array of shape (height, width), nonzero = solid) or Grid(width, height).

**Attributes**

| name | type | description |
|---|---|---|
| `cells` |  | A copy of the cells, shape (height, width). |
| `height` | `int` | Height in cells. |
| `width` | `int` | Width in cells. |

### Grid.disc_free

```python
disc_free(x: float, y: float, r: float) -> bool
```

True if a disc of radius r at (x, y) overlaps no solid cell.

### Grid.fill_rect

```python
fill_rect(x: int, y: int, w: int, h: int, value: int = 1) -> None
```

Set the cells of a rectangle (clipped to the map).

## M3C2Result

M3C2 distances at the core points with levels of detection (see fosvirta.sim.m3c2).

**Attributes**

| name | type | description |
|---|---|---|
| `core` | `object` |  |
| `distance` |  | Scan 2 minus scan 1 along the normal; NaN where a cylinder had too few points. |
| `lod` |  | Classic level of detection (95%). |
| `lod_ep` |  | EP-style level of detection (95%). |
| `n1` | `object` |  |
| `n2` | `object` |  |
| `normal` | `object` |  |
| `s1` | `object` |  |
| `s2` | `object` |  |
| `se_factor` | `float` |  |
| `significant` |  | \|distance\| above the classic level of detection (as uint8). |
| `significant_ep` |  | \|distance\| above the EP-style level of detection (as uint8). |

### M3C2Result.measurable

```python
measurable(max_spread: float = 0.15) -> object
```

1 where the cylinders hold a single surface in each scan (spread below max_spread), as uint8.

### M3C2Result.stable_spread

```python
stable_spread(cap: float = 0.1) -> float
```

1.4826 x the median absolute deviation of the distances under `cap`: the spread of the registration error on unchanged surface.

### M3C2Result.with_levels

```python
with_levels(sigma_rand: Sequence[float] = [0.005, 0.005], sigma_sys: Sequence[float] = [0.0, 0.0], registration_error: float = 0.0) -> fosvirta.sim.M3C2Result
```

The same distances with the levels of detection recomputed: classic 1.96 (sqrt(s1^2/n1 + s2^2/n2) + registration_error); EP 1.96 sqrt(max(s1^2, sr1^2)/n1 + max(s2^2, sr2^2)/n2 + ss1^2 + ss2^2).

## SearchMap

```python
SearchMap(n: int, dims: int = 2, seed: int = 0, threads: int = 0) -> None
```

Where a lost or moving target probably is: a weighted particle cloud (Bayesian search, as SAROPS), 2D or 3D. Start it with init_gaussian / init_box / set_points; advance(dt) moves the particles (own velocity, a common drift, random spread; a map keeps them out of walls); observe_miss(poses, ...) after a look that found nothing multiplies each weight by (1 - its detection probability); observe_hit(position, sd) after a sighting. p_unfound is the probability the target is still unfound; look_value / look_values say how likely a planned look is to find it; density() gives a probability map. Detection: p0 \* exp(-(d / range)^2 / 2) up to max_range (default 3 range), inside the field of view fov (2D), with line of sight on the map. Poses are rows of (position, heading). Same seed, same results on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `covariance` | `object` |  |
| `effective_size` | `float` |  |
| `mean` | `object` |  |
| `p_unfound` | `float` |  |
| `points` | `object` |  |
| `velocities` | `object` |  |
| `weights` |  | Each particle's probability (sums to p_unfound). |

### SearchMap.advance

```python
advance(dt: float, drift: object | None = None, diffusion: float = 0.0, extra: object | None = None) -> None
```

Move the particles dt seconds: own velocity + drift (a common current or wind) + extra (one velocity per particle, e.g. a field you evaluated) + random spread diffusion \* sqrt(dt) per axis.

### SearchMap.clear_map

```python
clear_map() -> None
```

### SearchMap.density

```python
density(width: int, height: int, cell: float = 1.0, origin: object | None = None) -> object
```

Probability per cell of a width x height grid, shape (height, width): a map of where to look.

### SearchMap.init_box

```python
init_box(lo: object, hi: object) -> None
```

Particles spread evenly over the box [lo, hi].

### SearchMap.init_gaussian

```python
init_gaussian(mean: object, sd: object) -> None
```

Particles around mean with spread sd (one value or one per axis).

### SearchMap.look_value

```python
look_value(poses: object, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> float
```

The probability that one look by all these searchers finds the target.

### SearchMap.look_values

```python
look_values(poses: object, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> object
```

For each candidate pose (one searcher each), the probability a look from there finds the target: pick the best.

### SearchMap.observe_hit

```python
observe_hit(position: object, sd: float) -> None
```

A sighting at position with error sd: weights times its likelihood, then renormalised (p_unfound = 1).

### SearchMap.observe_miss

```python
observe_miss(poses: object, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> None
```

A look by every searcher in poses that found nothing: each weight times (1 - the chance a searcher saw it).

### SearchMap.observe_miss_pod

```python
observe_miss_pod(pod: object) -> None
```

A miss with each particle's detection probability given (your own sensor model).

### SearchMap.resample

```python
resample(threshold: float = 0.5, jitter: float = 0.0) -> bool
```

Resample (systematic) when the effective sample size is below threshold \* n; jitter new particles. Keeps p_unfound.

### SearchMap.set_map

```python
set_map(grid: fosvirta.sim.Grid, cell: float = 1.0, origin: object | None = None) -> None
```

Walls: particles stay out of solid cells and sensors need line of sight.

### SearchMap.set_points

```python
set_points(points: object) -> None
```

Particles at the given points (n x dims), equal weights.

### SearchMap.set_velocities

```python
set_velocities(mean: object, sd: object | None = None) -> None
```

The target's own drift: around mean with spread sd per axis, or one velocity per particle (n x dims).

## VoxelMap

```python
VoxelMap(voxel: float = 0.5, confirm: int = 1, min_intensity: float = 0.0, p_hit: float = 0.7, p_miss: float = 0.4, clamp_min: float = 0.12, clamp_max: float = 0.97, occupied: float = 0.5, max_range: float = 0.0, threads: int = 0) -> None
```

A sparse 3D occupancy map from range scans (LiDAR, depth cameras) that keeps out false hits and moving objects: min_intensity drops faint echoes (snow, dust); confirm makes a voxel count only once points land in it in that many different scans; with the sensor's position, rays mark the voxels they cross as free (OctoMap log-odds: p_hit, p_miss, clamped to [clamp_min, clamp_max]), so what moves away is erased. A voxel is occupied when confirmed and, with free-space updates, its probability is above `occupied`. Same map on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `occupied` |  | Centres of the occupied voxels (k, 3). |
| `occupied_count` | `int` |  |
| `scans` | `int` |  |

### VoxelMap.add_scan

```python
add_scan(points: object, intensity: object | None = None, origin: object | None = None) -> int
```

Add one scan (points n x 3; optional intensities; optional sensor position for free-space updates). Returns how many voxels became occupied.

### VoxelMap.clear

```python
clear() -> None
```

### VoxelMap.is_occupied

```python
is_occupied(points: object) -> object
```

### VoxelMap.probability

```python
probability(points: object) -> object
```

Probability of occupancy of each point's voxel (0.5 where never seen).

### VoxelMap.raycast

```python
raycast(origins: object, directions: object, max_range: float) -> object
```

Distance along each ray to the first occupied voxel (at most max_range).

## apply_transform

```python
apply_transform(T: object, points: object) -> object
```

Points moved by a 4x4 rigid transform.

## avoid

```python
avoid(positions: object, velocities: object, preferred: object, radii: object, obstacles: object | None = None, grid: fosvirta.sim.Grid | None = None, cell: float = 1.0, origin: object | None = None, horizon: float = 5.0, margin: float = 1.0, headings: int = 36, speeds: Sequence[float] = [1.0, 0.75, 0.5, 0.25], max_speed: float = 0.0, reciprocal: bool = True, colregs: bool = False, slow_penalty: float = 0.5, ttc_weight: float = 1.0, range: float = 0.0, max_neighbors: int = 10, threads: int = 0) -> object
```

Collision avoidance for many agents at once (ships, drones, robots, crowds, game units): returns new velocities (n, 2) close to the preferred ones that keep every agent clear of the others, of moving obstacles (rows of x, y, vx, vy, radius) and of walls (grid) for `horizon` seconds. Sampled velocity obstacles: `headings` directions at the `speeds` fractions of the preferred speed (or of max_speed); the safe one closest to the preferred wins (slow_penalty per unit of speed given up); when none is safe, the one with the smallest |v - preferred| + ttc_weight / time-to-collision (RVO). reciprocal: agents share the avoiding (no oscillation). colregs: the rules of the road for vessels (head-on: port to port; crossing from starboard: pass astern). radii: one value or one per agent; margin scales them.

## caves

```python
caves(width: int, height: int, seed: int = 0, fill: float = 0.45, steps: int = 5, connected: bool = True) -> fosvirta.sim.Grid
```

Organic caves (cellular automaton): random fill, then smoothing. connected=True keeps only the largest open area.

## change_objects

```python
change_objects(result: fosvirta.sim.M3C2Result, core_spacing: float, eps: float | None = None, min_points: int = 6, use_ep: bool = True, max_spread: float = 0.0) -> list
```

Clusters of significant change (loss and gain apart), each a dict: sign, index (core points), centroid, area, mean_distance and volume (2.5D swept volume: one depth per cell of the core spacing). eps defaults to 2.2 x core_spacing; max_spread > 0 keeps measurable points only.

## colregs_situation

```python
colregs_situation(x: float, y: float, heading: float, other_x: float, other_y: float, other_vx: float, other_vy: float) -> int
```

The rules-of-the-road situation with another vessel: 0 clear, 1 head-on, 2 give-way (it is on our starboard side), 3 stand-on, 4 overtaking.

## descend

```python
descend(grid: fosvirta.sim.Grid, field: object, starts: object, diagonal: bool = True, threads: int = 0) -> object
```

Paths from many start cells down a distance_field to its goals (one Dijkstra, any number of starts). Returns (paths, lengths) like find_paths.

## discs_free

```python
discs_free(grid: fosvirta.sim.Grid, points: object, r: float, threads: int = 0) -> object
```

For each (x, y): True if a disc of radius r there overlaps no solid cell.

## distance_field

```python
distance_field(grid: fosvirta.sim.Grid, goals: object, diagonal: bool = True) -> object
```

Travel distance from every cell to the nearest goal cell (rows of x, y), shape (height, width); inf on solid or unreachable cells. Steps cost 1, diagonals sqrt(2) and never cut corners (diagonal=False: 4 directions only). One call serves any number of agents: read field[y, x] at each agent's cell.

## estimate_normals

```python
estimate_normals(points: object, queries: object | None = None, radius: float = 0.5, max_neighbors: int = 30, viewpoint: object | None = None, threads: int = 0) -> object
```

Surface normals at the queries (default: the points) by a plane fit of the points within `radius` (the nearest max_neighbors if more). NaN where fewer than 3 are in range. With a viewpoint the normals face it.

## find_paths

```python
find_paths(grid: fosvirta.sim.Grid, starts: object, goals: object, diagonal: bool = True, threads: int = 0) -> object
```

Shortest paths (A\*, optimal) for many (start, goal) cell pairs at once, in parallel. Returns (paths, lengths): each path a (k, 2) array of cells from start to goal, or None when unreachable (length inf).

## free_points

```python
free_points(grid: fosvirta.sim.Grid, n: int, r: float = 0.0, seed: int = 0, min_spacing: float = 0.0) -> object
```

n random spawn points (rows of x, y) where a disc of radius r is free, at least min_spacing apart.

## icp

```python
icp(source: object, target: object, init: object | None = None, voxels: Sequence[float] = [0.25, 0.12, 0.06], robust_k: float | None = None, max_iter: int = 60, threads: int = 0) -> dict
```

Point-to-plane ICP taking `source` onto `target`, coarse to fine over the voxel sizes (pairs within 3 x voxel, Tukey kernel 1.5 x voxel or robust_k, so moved blocks do not pull the fit). Returns dict(transformation (4x4), fitness, rmse, iterations).

## intercept_time

```python
intercept_time(start: object, position: object, velocity: object, speed: float) -> float
```

Time for a vehicle at start moving at speed to meet a target at position moving at velocity (inf if it never can).

## kalman_series

```python
kalman_series(times: object, distances: object, variances: object, q: float = 1e-06, prior_displacement_variance: float = 1.0, prior_velocity_variance: float = 1.0, threads: int = 0) -> dict
```

Constant-velocity Kalman filter and RTS smoother per point over the M3C2 distances of each epoch to epoch 0 (Winiwarter et al. 2023): times (epochs), distances and variances (epochs, points; NaN = no data), q the acceleration noise (m^2 per time^3). Returns dict of (epochs, points) arrays: displacement, velocity and their standard deviations.

## line_of_sight

```python
line_of_sight(grid: fosvirta.sim.Grid, x0: float, y0: float, x1: float, y1: float) -> bool
```

True if the straight line between the two points crosses no solid cell.

## local_map

```python
local_map(grid: fosvirta.sim.Grid, poses: object, cells: int, extent: float, heading_aligned: bool = False, circles: object | None = None, threads: int = 0) -> object
```

Occupancy patches (n, cells, cells) covering +-extent around each pose (map-aligned, or turning with the heading).

## m3c2

```python
m3c2(points1: object, points2: object, core: object, normal_scale: float = 0.5, proj_scale: float = 0.25, max_depth: float = 1.0, registration_error: float = 0.0, viewpoint: object | None = None, sigma_rand: Sequence[float] = [0.005, 0.005], sigma_sys: Sequence[float] = [0.0, 0.0], min_points: int = 4, normal_max: int = 400, stat: str = 'mean', normals: object | None = None, threads: int = 0) -> fosvirta.sim.M3C2Result
```

M3C2 distances from scan points1 to scan points2 at the core points (Lague, Brodu & Leroux 2013). At each core point a normal is fitted on scan 1 within normal_scale / 2; the points of each scan inside a cylinder of diameter proj_scale and half-length max_depth along it give a mean (or median) position along the normal; the distance is their difference. Levels of detection (95%) are classic and EP-style (Winiwarter et al. 2021). Give the sensor's `viewpoint` so that all normals face it (the sign of the distances), or `normals` of your own.

## maze

```python
maze(cols: int, rows: int, seed: int = 0, corridor: int = 1, wall: int = 1, loops: float = 0.0) -> fosvirta.sim.Grid
```

A maze of cols x rows corridor cells, (cols \* (corridor + wall) + wall) cells wide. loops = 0: exactly one route between any two places; loops in (0, 1]: that share of the remaining inner walls is opened too.

## move

```python
move(poses: object, actions: object, model: str = 'unicycle', grid: object | None = None, dt: float = 0.10000000149011612, max_speed: float = 1.0, max_turn: float = 1.0, axle: float = 0.5, max_steer: float = 0.6000000238418579, radius: float = 0.0, slide: bool = True, threads: int = 0) -> tuple
```

Moves many agents one step. poses: rows of (x, y, heading); actions: rows of 2 values in [-1, 1] (clamped):
  unicycle   (speed, turn): speed \* max_speed, turn \* max_turn rad/s
  diff_drive (left, right) wheel speeds \* max_speed, wheels `axle` apart
  bicycle    (speed, steering) like a car: steering \* max_steer, wheel base `axle`
  holonomic  (vx, vy) in map axes \* max_speed; heading follows the motion
With a grid, bodies (discs of `radius`) never enter solid cells and slide along walls (slide=True). Returns (new poses, status): status 0 = moved freely, 1 = slid along a wall, 2 = stopped by a wall.

## nearest_neighbors

```python
nearest_neighbors(points: object, k: int, max_dist: float = inf, threads: int = 0) -> tuple
```

Each point's k nearest other points within max_dist, nearest first: (indices (n, k), -1 where fewer; distances (n, k), inf there).

## overlapping_pairs

```python
overlapping_pairs(points: object, radius: object, threads: int = 0) -> object
```

Pairs (i, j), i &lt; j, of discs that overlap (one radius, or one per point): an (m, 2) array, sorted.

## path_valid

```python
path_valid(world: object, path: object, lo: object, hi: object, radius: float = 0.0, cell: float = 1.0, origin: object | None = None, resolution: float = 0.0) -> bool
```

Whether a whole path is collision-free for a robot of `radius`.

## plan_path

```python
plan_path(world: object, start: object, goal: object, lo: object, hi: object, planner: str = 'bit_star', radius: float = 0.0, time_limit: float = 1.0, max_samples: int = 5000, seed: int = 0, goal_bias: float = 0.05, step: float = 0.0, rewire_factor: float = 1.1, informed: bool = True, batch: int = 100, stop_at_first: bool = False, cell: float = 1.0, origin: object | None = None, resolution: float = 0.0) -> dict
```

A collision-free path for a robot of `radius` from start to goal within the bounds lo / hi. world: a Grid (2D), a BoxWorld (3D) or a function of points (n, d) returning which are free. planner: 'rrt_star' (Karaman-Frazzoli, OMPL defaults, informed), 'fmt_star' (fast marching tree over max_samples samples) or 'bit_star' (batch informed trees). Stops at time_limit seconds or max_samples. Returns a dict: solved, path (k, d), cost, first_cost, first_time, seconds, vertices, samples, collision_checks.

## plan_pickups

```python
plan_pickups(start: object, speed: float, positions: object, velocities: object | None = None, values: object | None = None, deadlines: object | None = None, time_limit: float = inf, capacity: int = 2147483647, tau: float = 0.0, service_time: float = 0.0, urgent_bonus: float = 0.0, urgent_within: float = 0.0, max_items: int = 10, threads: int = 0) -> dict
```

The best order to collect moving targets (2D or 3D): each leg intercepts the target at full speed; a tour's value is the sum of value \* exp(-arrival / tau) (tau 0: no discount) over pickups made before their deadline (+urgent_bonus within urgent_within of it), ending by time_limit with at most capacity pickups and service_time at each. Exact branch-and-bound over the max_items earliest intercepts (up to 16), each first pickup in parallel. Returns a dict: order (target indices), times (arrivals), points (meeting points), value, tours_tried.

## random_obstacles

```python
random_obstacles(width: int, height: int, count: int = 10, min_size: int = 2, max_size: int = 6, seed: int = 0) -> fosvirta.sim.Grid
```

A walled map with `count` random rectangles (sides min_size..max_size cells). The same seed gives the same map.

## ray_fan

```python
ray_fan(horizontal: int, vertical: int = 1, h_fov: float = 6.283185307179586, v_fov: float = 0.0) -> object
```

Unit ray directions (horizontal \* vertical, 3) in the agent's frame: `horizontal` over h_fov radians around +x (2 pi: evenly all around), `vertical` rows over v_fov radians of pitch around the horizon.

## raycast

```python
raycast(grid: fosvirta.sim.Grid, poses: object, angles: object, max_range: float, circles: object | None = None, threads: int = 0) -> object
```

Range sensors for many poses (rows of x, y, heading in radians); angles relative to the heading, in radians. Returns (n, len(angles)) distances to the first solid cell or circle (rows of x, y, radius; a circle containing the origin is ignored), at most max_range. Exact grid traversal, parallel over poses.

## regions

```python
regions(grid: fosvirta.sim.Grid) -> tuple
```

Connected free areas (4-neighbour moves): (labels of shape (height, width), -1 on solid cells; count).

## rooms

```python
rooms(width: int, height: int, max_rooms: int = 10, min_size: int = 3, max_size: int = 8, seed: int = 0, corridor: int = 1) -> fosvirta.sim.Grid
```

Up to max_rooms non-overlapping rooms joined by corridors `corridor` cells wide (all reachable), carved out of solid rock. A robot of radius r passes when corridor > 2 r.

## shortcut_path

```python
shortcut_path(world: object, path: object, lo: object, hi: object, radius: float = 0.0, iterations: int = 200, seed: int = 0, cell: float = 1.0, origin: object | None = None, resolution: float = 0.0) -> object
```

Shortcut a path: join random pairs of its points directly when the edge is free. Returns the shorter path.

## track_regions

```python
track_regions(points1: object, points2: object, centres: object, radius: float = 0.5, search_factor: float = 1.6, max_distance: float = 0.15, robust_k: float = 0.05, normal_radius: float = 0.15, max_iter: int = 80, min_points: int = 30, threads: int = 0) -> list
```

Rigid motion of the rock around each centre between two scans: ICP of the patch of points1 within `radius` onto the patch of points2 within radius x search_factor. A dict per centre (translation of the patch centroid, distance, rotation_deg, fitness, T), None where a patch has fewer than min_points.

## visible_pairs

```python
visible_pairs(poses: object, max_range: float, fov: float = 6.2831854820251465, grid: object | None = None, threads: int = 0) -> object
```

Who sees whom: pairs (i, j), sorted, where agent j is within max_range of agent i, inside i's field of view (fov: the full angle in radians around its heading) and, with a grid, in line of sight.

## voxel_downsample

```python
voxel_downsample(points: object, voxel: float) -> object
```

One centroid per occupied voxel of edge `voxel` (rows of x, y, z), ordered by voxel: core points for m3c2.
