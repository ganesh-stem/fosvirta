# fosvirta.nav

Navigation without GPS: height maps and radar altimeters, a position from the ground below, an inertial filter for all sensors, Kalman filters for your own models, cameras, speed from optical flow, visual-inertial odometry, finding a place on a picture map, laser odometry, pose graphs, and where to land.

```python
from fosvirta import nav
```

| name | summary |
|---|---|
| [`Camera`](#camera) | A camera on a vehicle. |
| [`EKF`](#ekf) | An extended (or unscented) Kalman filter for a motion and sensors of your own: any function of the state. |
| [`GroundMap`](#groundmap) | A picture of the ground from above on a Terrain: picture[row, column] in any units of brightness, `cell` metres per pixel (None: the terrain's samples), the... |
| [`InertialFilter`](#inertialfilter) | Position, velocity and attitude from a gyro and accelerometer and whatever other sensors there are (an error-state extended Kalman filter). |
| [`LandingMap`](#landingmap) | What nav.landing_map found: arrays as large as the map. |
| [`PointMap`](#pointmap) | A map of points (from a laser scanner, a depth camera, radar) in cells of `cell` metres that grows as needed. |
| [`PoseGraph`](#posegraph) | Poses joined by measured steps, and by places that were seen again: solve() finds the most likely poses. |
| [`ProfileMatch`](#profilematch) | Where a measured profile of the ground fits a map (see match_profile). |
| [`RadarAltimeter`](#radaraltimeter) | What a radar or laser altimeter reads above a terrain. |
| [`ScanOdometry`](#scanodometry) | The path of a vehicle from its laser scans alone, one after the other: each is matched to a map of the last ones, with a reach that follows how well the... |
| [`Terrain`](#terrain) | A height map: heights[row, column] in metres, samples `cell` metres apart, the first at origin = (x, y); x grows with the column, y with the row. |
| [`TerrainFilter`](#terrainfilter) | Finds and follows a position by the height of the ground below, reading by reading: many guesses, each weighted by how well the map fits there (a particle... |
| [`between`](#between) | The step from one pose to another as the first one sees it: (position, attitude). |
| [`euler`](#euler) | (roll, pitch, yaw) of attitudes, rad: the inverse of quaternion(). |
| [`flow_velocity`](#flow_velocity) | Speed over the ground from optical flow: points in one picture and in the next, dt seconds later (rows of u, v; NaN: lost). |
| [`follow`](#follow) | The pose after a step seen from the first one: undoes between(). |
| [`imu_noise`](#imu_noise) | Readings of a real inertial sensor from those of a perfect one: noise (rad/s and m/s^2 per square root of Hz), biases drawn at the start that wander (per... |
| [`imu_readings`](#imu_readings) | What a perfect inertial sensor reads on a path given every dt seconds (n + 1 positions and attitudes): (gyro, accelerometer), n x 3 each, in rad/s and m/s^2... |
| [`landing_map`](#landing_map) | Where a lander can come down safely, from a map of heights (rows x cols, `cell` metres apart, or a Terrain): under every place the slope of the plane it... |
| [`make_terrain`](#make_terrain) | Rough ground from a seed: hills of `relief` metres (rms), the longest `longest` metres long (None: half the map), roughness from 0.5 (jagged) to 1 (smooth);... |
| [`match_profile`](#match_profile) | Finds a flight path on a height map from the heights of the ground below it (terrain contour matching): track, rows of x, y as the vehicle believes it flew;... |
| [`matrix`](#matrix) | The 3 x 3 matrices of attitudes: matrix(q) @ v turns a vector of the body into the world. |
| [`quaternion`](#quaternion) | The attitude (w, x, y, z) of a body turned by yaw about z (up), then pitch about its y axis, then roll about its x axis (rad). |
| [`solve_pose`](#solve_pose) | The vehicle's pose from points of the world and the pixels the camera saw them at (NaN: not seen), from a guess of it; wrong matches are found and left out. |
| [`thin`](#thin) | One point per cell of a grid: the rows that stay. |
| [`turned`](#turned) | Attitudes after a turn about the body's own axes: a vector as long as the angle (gyro reading times seconds). |

## Camera

```python
Camera(width: int, height: int, focal: object | None = None, fov: float | None = None, center: object | None = None, distortion: object | None = None, mount: object = 'down', position: object = (0.0, 0.0, 0.0)) -> None
```

A camera on a vehicle. width, height: of its pictures in pixels; focal: the focal length in pixels (one number or (fx, fy)), or fov: the angle in rad the width covers; center: where its axis meets the picture (None: the middle); distortion: (k1, k2, p1, p2) of the usual lens model (OpenCV's order). mount: how it sits in the body: 'down' (the picture's top towards the body's x), 'forward', 'up', a 3 x 3 matrix with the camera's axes (right, down, ahead) as columns, or a quaternion; position: where in the body, m.

**Attributes**

| name | type | description |
|---|---|---|
| `center` |  | Where the axis meets the picture. |
| `focal` |  | (fx, fy) in pixels. |
| `height` |  | Rows. |
| `mount` |  | The camera's axes as columns in the body. |
| `position` |  | Its place in the body. |
| `width` |  | Pixels per row. |

### Camera.center_of

```python
center_of(position: object, attitude: object) -> object
```

Where the camera itself is, for a vehicle there.

### Camera.project

```python
project(points: object, position: object, attitude: object, margin: float = 0.0) -> object
```

Where points of the world (rows of x, y, z) appear in the picture when the vehicle is there: rows of u, v; NaN: out of sight (or closer than `margin` to the edge).

### Camera.rays

```python
rays(pixels: object, attitude: object) -> object
```

The directions in the world (length 1) in which pixels look, for a vehicle with this attitude.

## EKF

```python
EKF(x: object, P: object, angles: Sequence[int] = [], unscented: bool = False, steps: object | None = None, gate: float = 0.0, num_threads: int = 0) -> None
```

An extended (or unscented) Kalman filter for a motion and sensors of your own: any function of the state. x: the state (nx values, or n x nx for n filters at once), P: its covariance (nx x nx, or n of them; or nx variances). angles: numbers of the states that are angles in rad. unscented=True: send points through the functions instead of taking slopes, better where they bend. steps: for the slopes, one per state (None: from the uncertainty). gate: refuse measurements less likely than one that many sd off (0: take all).

The functions get many states at once and must work on the last axis: x[..., 0] is the first state of all of them.

**Attributes**

| name | type | description |
|---|---|---|
| `P` |  | Its covariance. |
| `log_likelihood` |  | Of all measurements used: compare models and noises with it. |
| `sd` |  | The square roots of its diagonal. |
| `x` |  | The estimate. |

### EKF.predict

```python
predict(motion: object, Q: object) -> None
```

One step in time: motion(x) returns the states after it. Q: covariance of the noise it adds (a matrix, or variances).

### EKF.update

```python
update(z: object, sensor: object, R: object, angles: Sequence[int] = [], gate: float | None = None) -> object
```

A measurement z (NaN: that value is missing): sensor(x) returns what would be read in each state. R: covariance of its noise (a matrix, or variances). angles: numbers of the values that are angles. Returns (used, surprise): whether it was used, and its squared distance from what was expected in units of the expected spread.

## GroundMap

```python
GroundMap(terrain: fosvirta.nav.Terrain, picture: object, cell: float | None = None, origin: tuple[float, float] | None = None) -> None
```

A picture of the ground from above on a Terrain: picture[row, column] in any units of brightness, `cell` metres per pixel (None: the terrain's samples), the first pixel at `origin` (None: the terrain's); x grows with the column, y with the row. view() draws what a camera would see, match() finds where a camera is.

### GroundMap.match

```python
match(picture: object, camera: fosvirta.nav.Camera, position: object, attitude: object, position_sd: float = 30.0, attitude_sd: float = 0.01, landmarks: int = 60, window: int = 24, min_score: float = 0.6, noise: float = 0.7, finest: int = 1, bgr: bool = False, num_threads: int = 0) -> dict
```

Where the vehicle was when it took this picture (uint8 or float; grey or colour), from a guess that may be wrong by position_sd metres per axis and attitude_sd rad. The light may differ from the map's. Returns a dict: ok, position, attitude, cov (6 x 6), rms in pixels, and the landmarks: points (world), pixels, scores (1: the same), used. InertialFilter.landmarks(camera, points[used], pixels[used]) fuses them with other sensors.

### GroundMap.view

```python
view(camera: fosvirta.nav.Camera, position: object, attitude: object, distance: bool = False, empty: float = 0.0, num_threads: int = 0) -> object
```

What the camera sees from there: height x width, float32, `empty` where it looks past the map. distance=True: (picture, metres to each pixel's ground).

## InertialFilter

```python
InertialFilter(n: int | None = None, gyro_noise: float = 0.002, accel_noise: float = 0.02, gyro_walk: float = 2e-05, accel_walk: float = 0.0005, gravity: float = 9.81, position_sd: float = 1.0, velocity_sd: float = 0.5, tilt_sd: float = 0.05, heading_sd: float = 0.2, gyro_bias_sd: float = 0.01, accel_bias_sd: float = 0.1, height_bias_sd: float = 0.0, height_bias_walk: float = 0.02, gate: float = 5.0, window: int = 11, pixel_noise: float = 1.0, min_track: int = 3, max_features: int = 60, min_parallax: float = 0.003, num_threads: int = 0) -> None
```

Position, velocity and attitude from a gyro and accelerometer and whatever other sensors there are (an error-state extended Kalman filter). Call predict() with the inertial readings and a method per sensor when it has something to say, in the order in which it happens. n=None: one vehicle; a number: that many at once, and arrays get a first axis for them.

gyro_noise, accel_noise: rad/s and m/s^2 per square root of Hz; gyro_walk, accel_walk: how fast their biases wander, per square root of a second (the defaults suit a small MEMS sensor). gravity: m/s^2. position_sd ... accel_bias_sd: how wrong the start may be. height_bias_sd: > 0 to estimate a barometer's offset, which wanders by height_bias_walk. gate: refuse measurements less likely than one that many sd off (0: take all). For camera features (frame()): window, how many pictures are kept; pixel_noise in px; min_track, pictures a feature must be seen in; max_features used per picture; min_parallax, rad.

**Attributes**

| name | type | description |
|---|---|---|
| `R` |  | Attitude as a matrix, body to world. |
| `accel_bias` |  | The accelerometer's error, m/s^2. |
| `cov` |  | Covariance (15 x 15) of position, velocity, turn about the world's axes, gyro bias, accelerometer bias. |
| `gyro_bias` |  | What the gyro reads at rest, rad/s. |
| `height_bias` |  | The barometer's offset, m. |
| `p` |  | Position, m. |
| `points` |  | The places of the features the last frame() used (of the first vehicle), rows of x, y, z. |
| `q` |  | Attitude (w, x, y, z). |
| `sd` |  | The square roots of its diagonal: how sure each number is. |
| `surprise` |  | Of the last measurement: its squared distance from what was expected, in units of the expected spread (about its number of components when all is well). |
| `time` |  | Seconds since the start. |
| `v` |  | Velocity along the world's axes, m/s. |

### InertialFilter.attitude_fix

```python
attitude_fix(z: object, sd: object) -> object
```

A measured attitude (a star tracker), sd in rad about each axis.

### InertialFilter.body_velocity

```python
body_velocity(z: object, sd: object, axes: object | None = None) -> object
```

A measured velocity along the body's axes (wheels, optical flow, Doppler), or along the directions `axes` in the body, rows of x, y, z (the beams of a landing radar; NaN: no echo).

### InertialFilter.copy

```python
copy() -> fosvirta.nav.InertialFilter
```

A second filter in the same state.

### InertialFilter.direction

```python
direction(seen: object, world: object, sd: object) -> object
```

A direction known in the world and seen in the body (magnetic field, sun, a star), of any length; sd in rad.

### InertialFilter.frame

```python
frame(camera: fosvirta.nav.Camera, ids: object, pixels: object) -> object
```

A picture was taken now: the features followed in it, their numbers (the same feature keeps its number) and pixels (rows of u, v). Their places need not be known: the filter uses how they moved from picture to picture (visual-inertial odometry). image.PointTracker finds and follows them. Returns how many features corrected the state.

### InertialFilter.heading

```python
heading(z: object, sd: object) -> object
```

A measured heading of the body's x axis, rad from +x towards +y.

### InertialFilter.height

```python
height(z: object, sd: object) -> object
```

A measured height above the world's zero (barometer). With height_bias_sd > 0 its offset is estimated as well.

### InertialFilter.landmarks

```python
landmarks(camera: fosvirta.nav.Camera, points: object, pixels: object, sd: float = 1.0) -> object
```

Points of the world (rows of x, y, z) and where the camera saw them (rows of u, v; NaN: not seen), sd in pixels. Each is judged on its own; returns which were used.

### InertialFilter.position

```python
position(z: object, sd: object, lever: object | None = None) -> object
```

A measured position (satellites, a visual fix), sd in metres (one number or one per axis). lever: where in the body it was measured. Returns whether it was used (NaN and what cannot be are not).

### InertialFilter.predict

```python
predict(gyro: object, accel: object, dt: float) -> None
```

The vehicle moved: gyro (rad/s) and accelerometer (m/s^2; what it feels: +gravity upwards at rest), one reading or many (times x 3), each held for dt seconds. All readings between two other measurements in one call is fastest.

### InertialFilter.range

```python
range(z: object, sd: object, beam: object | None = None, lever: object | None = None, terrain: fosvirta.nav.Terrain | None = None, ground: float = 0.0) -> object
```

An altimeter's reading along `beam` in the body (None: straight down) to a Terrain, or to level ground at the height `ground`. Over a terrain it also corrects the position: the filter must roughly know where it is (TerrainFilter finds out).

### InertialFilter.start

```python
start(position: object | None = None, velocity: object | None = None, attitude: object | None = None, gyro_bias: object | None = None, accel_bias: object | None = None) -> None
```

Where it starts (None: 0, level). Forgets everything before; the uncertainty becomes that of the options.

### InertialFilter.start_still

```python
start_still(gyro: object, accel: object, position: object | None = None, heading: object = 0.0) -> None
```

Starts a vehicle that stands still: the tilt from the accelerometer, the gyro's bias from the gyro (both times x 3), the heading as given (rad, from +x towards +y).

### InertialFilter.still

```python
still(gyro: object | None = None, sd_speed: object = 0.01, sd_turn: object = 0.002) -> object
```

The vehicle stands still now: its velocity is 0 and the gyro (if given) reads nothing but its bias.

### InertialFilter.velocity

```python
velocity(z: object, sd: object) -> object
```

A measured velocity along the world's axes, m/s.

## LandingMap

What nav.landing_map found: arrays as large as the map.

**Attributes**

| name | type | description |
|---|---|---|
| `chance` |  | The chance of coming down on safe ground when aiming here. |
| `room` |  | m to the nearest place that is not safe. |
| `safe` | `object` |  |
| `slope` |  | rad, of the plane under a lander that stands here; NaN near the border and at missing heights. |
| `step` |  | m: the highest rock or deepest hole against that plane (infinite where it is too steep anyway). |

### LandingMap.sites

```python
sites(count: int = 1, apart: float = 0.0, enough: float | None = None, near: object | None = None, far_cost: float = 0.0) -> list
```

The best places, best first, at least `apart` metres from each other, as dicts: x, y, row, col, chance, room, slope, step. By the chance, then by the room up to
`enough` metres (default: ten cells), less far_cost per metre from `near` (x, y).

## PointMap

```python
PointMap(cell: float = 1.0, most: int = 20) -> None
```

A map of points (from a laser scanner, a depth camera, radar) in cells of `cell` metres that grows as needed. match() finds the pose at which a scan fits it: every point is pulled to the plane, the line or the nearest point the map has there. most: points kept per cell, up to 24.

**Attributes**

| name | type | description |
|---|---|---|
| `cells` | `int` |  |
| `points` |  | Rows of x, y, z. |

### PointMap.add

```python
add(points: object, position: object | None = None, attitude: object | None = None) -> None
```

Points in the world, or a scan taken at a pose. Points closer to one already there than its share of the cell are left out.

### PointMap.keep_near

```python
keep_near(center: object, range: float) -> None
```

Forgets everything further away.

### PointMap.match

```python
match(scan: object, position: object, attitude: object = (1.0, 0.0, 0.0, 0.0), reach: float = 1.0, soft: float = 0.3, noise: float = 0.02, iterations: int = 50, stop: float = 0.0001, flat: bool = False, num_threads: int = 0) -> dict
```

Where a scan (rows in the body's axes) was taken, from a first guess. reach: how far a point may be from the map (at most a cell); soft: points this far off count a quarter; noise: of a point; flat: only x, y and heading. Returns a dict: ok, position, attitude, cov (position and turn, 6 x 6, from the points' noise alone), rms (m), share of the points that found something, iterations.

## PoseGraph

```python
PoseGraph() -> None
```

Poses joined by measured steps, and by places that were seen again: solve() finds the most likely poses. Joins with close=True may be wrong (two places that look alike): those that don't fit the rest lose their say.

**Attributes**

| name | type | description |
|---|---|---|
| `attitudes` | `object` |  |
| `positions` | `object` |  |
| `spread` |  | How sure each pose is after solve(): standard deviations along and about its own axes, m and rad. |
| `trust` |  | Of every join, in their order: 1, or less for a close one that does not fit (0: ignored). |

### PoseGraph.add

```python
add(position: object, attitude: object) -> object
```

One pose or many, with a first guess of where they are. Returns their numbers.

### PoseGraph.hold

```python
hold(pose: int) -> None
```

Keeps a pose where it is (the first one if nothing is held).

### PoseGraph.join

```python
join(first: object, second: object, position: object, attitude: object, sd: object = (0.1, 0.01), info: object | None = None, close: bool = False) -> None
```

A measured step from pose `first` to pose `second` as the first one sees it (see between), or many at once. sd: its spread, (metres, radians) or six values; info: the inverse covariance (position, turn) instead. close: a place seen again, which may be a mistake.

### PoseGraph.solve

```python
solve(iterations: int = 100, stop: float = 1e-08, doubt: float = 10.0, num_threads: int = 0) -> dict
```

doubt: a join with close=True loses its say once its squared error, in units of its spread, passes this (0: all are believed). Returns a dict: ok, first_error, error (half the weighted squares), iterations.

## ProfileMatch

Where a measured profile of the ground fits a map (see match_profile).

**Attributes**

| name | type | description |
|---|---|---|
| `cov` |  | Covariance of the shift, m^2 (infinite over flat ground). |
| `doubt` |  | How likely the second place is against the first, 0 to 1: near 0, no other place fits. |
| `found` |  | Whether any shift keeps the whole track on the map. |
| `height_error` |  | Measured heights minus the map's, m. |
| `misfit` |  | The rms of every shift tried (rows along y), if asked for with surface=True. |
| `rms` |  | What is left between the measured heights and the map, m. |
| `scale` |  | The best of `scales`. |
| `second_rms` |  | The rms at the best place elsewhere. |
| `shift` |  | (dx, dy) in metres: add it to the track to be on the map. |
| `shifts` |  | (dx of the columns, dy of the rows) of `misfit`. |
| `turn` |  | The best of `turns`, rad. |

## RadarAltimeter

```python
RadarAltimeter(beams: object | None = None, beam_width: float = 0.0, rays: int = 37, noise: float = 0.0, noise_share: float = 0.0, speed_noise: float = 0.0, resolution: float = 0.0, min_range: float = 0.0, max_range: float = 10000.0, dropout: float = 0.0, max_incidence: float = 1.5, seed: int = 0, num_threads: int = 0) -> None
```

What a radar or laser altimeter reads above a terrain. beams: rows of directions in the body (default: straight down). beam_width: full angle in rad; a wide beam reads the first echo in its cone, 0 is a thin ray (a laser). noise: sd in metres, noise_share: in parts of the range; speed_noise: m/s; resolution: readings are multiples of it; dropout: the chance that a reading is missing; max_incidence: beyond this angle to the ground's normal no echo comes back. Missing readings are NaN.

### RadarAltimeter.read

```python
read(terrain: fosvirta.nav.Terrain, position: object, attitude: object, velocity: object | None = None) -> object
```

Ranges in metres for one vehicle or many (rows), one per beam; with a velocity (world) also the speed at which each beam's ground comes closer: (ranges, speeds). Every call draws new noise.

### RadarAltimeter.reset

```python
reset(seed: int = 0) -> None
```

Start the noise anew.

## ScanOdometry

```python
ScanOdometry(cell: float = 1.0, min_range: float = 0.5, max_range: float = 100.0, most: int = 20, first_reach: float = 2.0, least_motion: float = 0.1, noise: float = 0.02, flat: bool = False, num_threads: int = 0) -> None
```

The path of a vehicle from its laser scans alone, one after the other: each is matched to a map of the last ones, with a reach that follows how well the motion was foreseen. cell: of the map, about a hundredth of the range; first_reach: how far off the first guess may be; flat: a scanner that lies level, on flat ground (rows of x, y will do).

**Attributes**

| name | type | description |
|---|---|---|
| `attitude` | `object` |  |
| `map` |  | A copy of the PointMap as it is now. |
| `position` | `object` |  |
| `spread` |  | How far off the expected motion has been, m. |

### ScanOdometry.start

```python
start(position: object, attitude: object = (1.0, 0.0, 0.0, 0.0)) -> None
```

### ScanOdometry.update

```python
update(scan: object, times: object | None = None, step: object | None = None) -> dict
```

The next scan, rows in the sensor's axes. times: when each point was measured, 0 at the start of the scan and 1 at its end: the scan is then straightened for the motion during it. step: the motion since the last scan as another sensor has it, (position, attitude) as between() gives it; otherwise the last step is expected again. Returns what PointMap.match does; the pose is that of the end of the scan.

## Terrain

```python
Terrain(heights: object, cell: float, origin: tuple[float, float] = (0.0, 0.0)) -> None
```

A height map: heights[row, column] in metres, samples `cell` metres apart, the first at origin = (x, y); x grows with the column, y with the row. Bilinear in between, NaN outside.

**Attributes**

| name | type | description |
|---|---|---|
| `cell` |  | Metres between samples. |
| `heights` |  | A copy of the height map. |
| `highest` |  | The highest height. |
| `lowest` |  | The lowest height. |
| `origin` |  | (x, y) of heights[0, 0]. |
| `shape` |  | (rows, columns). |

### Terrain.height

```python
height(x: object, y: object) -> object
```

The ground's height at x, y: numbers or arrays.

### Terrain.ray

```python
ray(origin: object, direction: object, max_range: float = 1000000.0, num_threads: int = 0) -> object
```

How far rays go until they meet the ground, in metres (NaN: they do not). Rows of x, y, z; one origin or one direction for all is fine.

### Terrain.shade

```python
shade(azimuth: float, elevation: float, shadows: bool = False, ambient: float = 0.05, num_threads: int = 0) -> object
```

The light on a dull ground, 0 to 1, one value per sample: the sun at `azimuth` degrees from +x towards +y and `elevation` degrees up. A picture of the ground for GroundMap.

### Terrain.slope

```python
slope(x: object, y: object) -> object
```

(dz/dx, dz/dy) at x, y: one more axis of 2.

## TerrainFilter

```python
TerrainFilter(terrain: fosvirta.nav.Terrain, position: object, sd: object, box: bool = False, particles: int = 20000, height_sd: float = 0.0, height_walk: float = 0.0, drift_sd: float = 0.0, wander: float = 0.5, outliers: float = 0.01, seed: int = 0, num_threads: int = 0) -> None
```

Finds and follows a position by the height of the ground below, reading by reading: many guesses, each weighted by how well the map fits there (a particle filter). position: (x, y) of the first guess, sd: its spread in metres (one number or two), box=True: evenly within +-sd. height_sd: how far the vehicle's own height may be off, height_walk: how fast that changes (m per square root of a second); drift_sd: how wrong its own velocity may be (m/s per axis); wander: other errors of its moves (m per square root of a second); outliers: the share of readings that mean nothing.

**Attributes**

| name | type | description |
|---|---|---|
| `cov` |  | Its covariance, m^2. |
| `drift` |  | How wrong its own velocity is, m/s. |
| `effective` |  | How many of the guesses count. |
| `height_error` |  | How far the vehicle's own height is off, m. |
| `particles` |  | The guesses, rows of x, y. |
| `position` |  | The estimate, (x, y). |
| `weights` |  | How likely each guess is; they sum to 1. |

### TerrainFilter.move

```python
move(step: object, dt: float) -> None
```

The vehicle moved by (dx, dy) metres in dt seconds, by its own reckoning.

### TerrainFilter.observe

```python
observe(ground: float, sd: float) -> float
```

A measured height of the ground (the vehicle's own height minus the altimeter's reading) and its sd. Returns its log-likelihood; NaN is left out.

## between

```python
between(position: object, attitude: object, position2: object, attitude2: object) -> object
```

The step from one pose to another as the first one sees it: (position, attitude). One or many at once.

## euler

```python
euler(attitude: object) -> object
```

(roll, pitch, yaw) of attitudes, rad: the inverse of quaternion().

## flow_velocity

```python
flow_velocity(camera: fosvirta.nav.Camera, before: object, after: object, dt: float, attitude: object, turn: object = (0.0, 0.0, 0.0), height: float | None = None, terrain: fosvirta.nav.Terrain | None = None, position: object | None = None, turn_sd: float | None = 0.001, noise: float = 0.3, cut: float = 4.0, height_share: float = 0.0) -> dict
```

Speed over the ground from optical flow: points in one picture and in the next, dt seconds later (rows of u, v; NaN: lost). attitude: the body's now; turn: how it turned in between, a vector about the body's axes (gyro times dt). The ground: level, `height` metres below the body's origin at the first picture; or a Terrain, with the position then. turn_sd: how wrong the turn may be, rad per axis (gyro noise times the square root of dt): from high up a small turn looks like a speed, and what the points say about it is used as well; None: nothing is known of the turn. noise: sd of a point in pixels; height_share: sd of the height in parts of it. Returns a dict: ok, velocity (world), body (along the body's axes), cov, body_cov, turn (as the points correct it), used, rms in pixels.

## follow

```python
follow(position: object, attitude: object, step: object, turn: object) -> object
```

The pose after a step seen from the first one: undoes between().

## imu_noise

```python
imu_noise(gyro: object, accel: object, dt: float, gyro_noise: float = 0.002, accel_noise: float = 0.02, gyro_walk: float = 2e-05, accel_walk: float = 0.0005, gyro_bias_sd: float = 0.01, accel_bias_sd: float = 0.1, seed: int = 0) -> tuple
```

Readings of a real inertial sensor from those of a perfect one: noise (rad/s and m/s^2 per square root of Hz), biases drawn at the start that wander (per square root of a second). Returns (gyro, accel, gyro_bias, accel_bias). The defaults are the ones InertialFilter expects.

## imu_readings

```python
imu_readings(position: object, attitude: object, dt: float, gravity: float = 9.81) -> tuple
```

What a perfect inertial sensor reads on a path given every dt seconds (n + 1 positions and attitudes): (gyro, accelerometer), n x 3 each, in rad/s and m/s^2 along the body's axes; at rest the accelerometer reads +gravity upwards.

## landing_map

```python
landing_map(heights: object, cell: float | None = None, radius: float = 1.5, max_slope: float = 0.17, max_step: float = 0.3, miss: float = 0.0, origin: object = (0.0, 0.0), threads: int = 0) -> fosvirta.nav.LandingMap
```

Where a lander can come down safely, from a map of heights (rows x cols, `cell` metres apart, or a Terrain): under every place the slope of the plane it would stand on
and the highest rock or deepest hole against it, in a circle of `radius` metres; the room to the nearest place that is not safe; and the chance of hitting safe ground
when the landing misses its aim by `miss` metres (sd per axis). Missing heights (NaN) are not safe.

## make_terrain

```python
make_terrain(rows: int, cols: int, cell: float, relief: float = 30.0, longest: float | None = None, roughness: float = 0.8, craters: float = 0.0, crater_radius: tuple[float, float] = (10.0, 300.0), seed: int = 0, origin: tuple[float, float] = (0.0, 0.0), num_threads: int = 0) -> fosvirta.nav.Terrain
```

Rough ground from a seed: hills of `relief` metres (rms), the longest `longest` metres long (None: half the map), roughness from 0.5 (jagged) to 1 (smooth); craters: how many per square kilometre, with radii between crater_radius[0] and [1] metres, small ones the most.

## match_profile

```python
match_profile(terrain: fosvirta.nav.Terrain, track: object, ground: object, search: object = 500.0, step: float | None = None, turns: Sequence[float] = [0.0], scales: Sequence[float] = [1.0], free_height: bool = True, noise: float = 1.0, apart: float | None = None, surface: bool = False, num_threads: int = 0) -> fosvirta.nav.ProfileMatch
```

Finds a flight path on a height map from the heights of the ground below it (terrain contour matching): track, rows of x, y as the vehicle believes it flew; ground, the measured heights (own height minus altimeter reading; NaN: missing). Tries every shift up to `search` metres (one number or (x, y)) in steps of `step` (None: the map's cell), for each heading error in `turns` (rad, about the last point) and length error in `scales`, and refines the best. free_height: all measured heights may be off by one amount. noise: sd of a measured height, map errors included. Returns a ProfileMatch.

## matrix

```python
matrix(attitude: object) -> object
```

The 3 x 3 matrices of attitudes: matrix(q) @ v turns a vector of the body into the world.

## quaternion

```python
quaternion(roll: object, pitch: object, yaw: object) -> object
```

The attitude (w, x, y, z) of a body turned by yaw about z (up), then pitch about its y axis, then roll about its x axis (rad). Numbers or arrays.

## solve_pose

```python
solve_pose(camera: fosvirta.nav.Camera, points: object, pixels: object, position: object, attitude: object, noise: float = 1.0, cut: float = 3.0, tries: int = 200, position_sd: float | None = None, attitude_sd: float | None = None, seed: int = 0) -> dict
```

The vehicle's pose from points of the world and the pixels the camera saw them at (NaN: not seen), from a guess of it; wrong matches are found and left out. noise: sd of a pixel; cut: points further off than this many sd do not count; tries: random samples used to find the wrong ones (0: trust the guess). position_sd, attitude_sd: how good the guess is (None: only a start). Returns a dict: ok, position, attitude, cov (6 x 6: position, turn about the world's axes), used, rms in pixels.

## thin

```python
thin(points: object, cell: float) -> object
```

One point per cell of a grid: the rows that stay.

## turned

```python
turned(attitude: object, turn: object) -> object
```

Attitudes after a turn about the body's own axes: a vector as long as the angle (gyro reading times seconds).
