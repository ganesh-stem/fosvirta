# Navigation without GPS

`fosvirta.nav` works out where a vehicle is when no satellite tells it: a drone in a canyon, a boat in a fjord, a lander
above another planet. It puts together whatever there is on board: gyroscope and accelerometer, a radar altimeter, a
camera, a laser scanner, a map.

| On board | Use | Position error |
|---|---|---|
| gyroscope and accelerometer | `InertialFilter` | grows fast |
| + camera | `image.PointTracker` and `InertialFilter.frame` (visual-inertial odometry) | grows slowly |
| + camera and height above the ground | `flow_velocity` (speed over the ground from optical flow) | grows slowly |
| + radar altimeter and a height map | `match_profile`, `TerrainFilter`, `InertialFilter.range(terrain=...)` | stays bounded |
| + camera and a picture map | `GroundMap.match` (visual terrain-relative navigation) | stays bounded |
| laser scanner | `ScanOdometry`, `PoseGraph` | grows slowly; places seen again correct it |

Positions are in metres with z up. A body's axes are x forward, y left, z up; attitudes are quaternions (w, x, y, z).

## Radar altimeter and height map

A radar altimeter knows how far down the ground is. The own height minus that is the height of the ground below, and
along a flight these heights make a profile that fits the map in one place only. The idea has steered aircraft since
long before GPS.

```python
import numpy as np
import fosvirta as fv
nav = fv.nav

ground = nav.make_terrain(600, 600, 10.0, relief=60, longest=1000, craters=40, seed=1)   # 6 x 6 km, a height every 10 m
along = np.arange(0, 2000, 20.0)
truth = np.column_stack([1500 + 0.9 * along, 2200 + 0.4 * along, np.full(len(along), 400.0)])
believed = truth[:, :2] + [180.0, -90.0]                                                 # the drone's own reckoning is wrong

radar = nav.RadarAltimeter(noise=0.5, seed=2)
level = np.tile(nav.quaternion(0, 0, 0), (len(truth), 1))
ranges = radar.read(ground, truth, level)                                                # metres down to the ground

fix = nav.match_profile(ground, believed, 400.0 - ranges, search=400, noise=0.5)
print("shift", fix.shift.round(1), "+-", np.sqrt(np.diag(fix.cov)).round(1), "m; the true one is [-180, 90]")
```

`match_profile` tries every shift within `search` metres, and also heading errors (`turns`) and errors in the length of
the way (`scales`) if you give it some. `fix.doubt` says how good the second-best place is: above flat ground nothing is
certain, and it tells you so.

`TerrainFilter` does the same reading by reading. It keeps thousands of guesses and drops those that don't fit the map:

```python
guess = nav.TerrainFilter(ground, believed[0], 150, drift_sd=0.5, height_sd=10, seed=1)
for k in range(len(truth)):
    if k:
        guess.move(truth[k, :2] - truth[k - 1, :2] + [0.3, -0.2], 1.0)                   # own reckoning, which drifts
    guess.observe(400.0 - ranges[k], 0.5)
print("off by", np.linalg.norm(guess.position - truth[-1, :2]).round(1), "m; started", round(float(np.hypot(180, 90))), "m off")
```

Use your own heights with `nav.Terrain(heights, cell, origin)`. It gives heights, slopes, shading and where a ray hits the ground.

## All sensors in one filter

`InertialFilter` is an extended Kalman filter for a whole vehicle: position, velocity, attitude, and the errors of the
gyroscope and the accelerometer. `predict` takes the inertial readings; every other sensor has a method, to be called when
it has something to say. The filter weights each reading by how sure it is and refuses what cannot be right. If the vehicle stands still
before it leaves, `start_still` finds the tilt and the gyroscope's bias.

```python
rate, seconds = 200, 60
s = np.arange(rate * seconds + 1) / rate
path = np.column_stack([2000 + 15 * s, 2500 + 200 * np.sin(0.05 * s), 350 + 10 * np.sin(0.2 * s)])
attitude = nav.quaternion(0.1 * np.sin(0.3 * s), 0.05 * np.cos(0.4 * s), np.arctan(10 * np.cos(0.05 * s) / 15))
gyro, accel = nav.imu_readings(path, attitude, 1 / rate)                                 # what perfect sensors would read
gyro, accel, _, _ = nav.imu_noise(gyro, accel, 1 / rate, gyro_bias_sd=0.0003, accel_bias_sd=0.02, seed=3)     # and real ones
speed = np.gradient(path, 1 / rate, axis=0)

def begin():
    f = nav.InertialFilter(position_sd=1, velocity_sd=0.1, tilt_sd=0.003, heading_sd=0.01, gyro_bias_sd=0.0003, accel_bias_sd=0.02)
    f.start(path[0], speed[0], attitude[0])
    return f

alone, helped = begin(), begin()
for k in range(0, len(gyro), 20):                                                        # ten times a second
    alone.predict(gyro[k:k + 20], accel[k:k + 20], 1 / rate)
    helped.predict(gyro[k:k + 20], accel[k:k + 20], 1 / rate)
    here = path[k + 20]
    helped.range(radar.read(ground, here, attitude[k + 20]), 0.5, terrain=ground)        # the altimeter over the height map
print("after a minute: inertial sensors alone", np.linalg.norm(alone.p - path[-1]).round(1), "m off; with the altimeter",
      np.linalg.norm(helped.p - path[-1]).round(1), "m; it says", np.sqrt(np.trace(helped.cov[:3, :3])).round(1))
```

| Method | Sensor |
|---|---|
| `position`, `velocity` | satellites, a visual fix |
| `body_velocity` | wheels, optical flow, the beams of a landing radar |
| `height`, `range` | barometer (its offset is estimated too), altimeter |
| `direction`, `heading`, `attitude_fix` | magnetometer, sun, stars, compass |
| `landmarks`, `frame` | camera: known points of the world, unknown ones |
| `still` | the vehicle stands still |

`InertialFilter(n)` runs `n` vehicles at once, for simulations. For a motion of your own there is `nav.EKF`: give it functions
of the state, and it works out the slopes by itself.

```python
def swing(x):                                                                            # a pendulum, 20 ms on
    w = x[..., 1] - 0.02 * 9.81 * np.sin(x[..., 0])
    return np.stack([x[..., 0] + 0.02 * w, w], -1)

rng = np.random.default_rng(0)
state, ekf = np.array([1.0, 0.0]), nav.EKF([0.5, 0.0], [0.5, 0.5], angles=[0])
for _ in range(200):
    state = swing(state)
    ekf.predict(swing, [0, 1e-4])
    ekf.update([np.sin(state[0]) + rng.normal(0, 0.05)], lambda x: np.sin(x[..., :1]), 0.05**2)   # only the sideways position is seen
print("angle and speed", state.round(3), "estimated", ekf.x.round(3), "+-", ekf.sd.round(3))
```

## Camera: speed from optical flow, and visual-inertial odometry

`image.PointTracker` finds corners in a picture and follows them from one picture to the next. From how they move, together
with the height above the ground, `flow_velocity` gives the speed. `InertialFilter.frame` needs no height and no map: it uses
how the points moved over many pictures.

The example draws its own pictures: `GroundMap` is a picture of the ground from above, laid over the heights, and `view` draws what a
camera sees from anywhere.

```python
camera = nav.Camera(640, 480, fov=1.2)                                                   # looks straight down
light = 128 + 40 * nav.make_terrain(2000, 2000, 1.0, relief=1, longest=25, roughness=0.6, seed=9).heights   # light and dark ground
hills = nav.make_terrain(400, 400, 5.0, relief=15, longest=600, seed=5)
world = nav.GroundMap(hills, light, cell=1.0)

s = np.arange(20 * rate + 1) / rate
path = np.column_stack([600 + 12 * s, 900 + 60 * np.sin(0.15 * s), 120 + 5 * np.sin(0.3 * s)])
attitude = nav.quaternion(0.05 * np.sin(0.7 * s), 0.05 * np.sin(0.5 * s), np.arctan(9 * np.cos(0.15 * s) / 12))
gyro, accel = nav.imu_readings(path, attitude, 1 / rate)
gyro, accel, _, _ = nav.imu_noise(gyro, accel, 1 / rate, gyro_bias_sd=0.0003, accel_bias_sd=0.02, seed=4)
speed = np.gradient(path, 1 / rate, axis=0)

alone, eyes = begin(), begin()
points, wrong = fv.image.PointTracker(most=120, min_distance=30), []
for k in range(0, len(path), 20):
    if k:
        alone.predict(gyro[k - 20:k], accel[k - 20:k], 1 / rate)
        eyes.predict(gyro[k - 20:k], accel[k - 20:k], 1 / rate)
    photo = np.clip(world.view(camera, path[k], attitude[k]) + rng.normal(0, 2, (480, 640)), 0, 255).astype(np.uint8)
    points.update(photo)
    eyes.frame(camera, points.ids, points.points)                                        # visual-inertial odometry
    if k:
        seen = ~np.isnan(points.before[:, 0])
        flow = nav.flow_velocity(camera, points.before[seen], points.points[seen], 0.1, attitude[k], gyro[k - 20:k].sum(0) / rate,
                                 terrain=hills, position=path[k - 20])
        wrong.append(np.linalg.norm(flow["velocity"] - speed[k - 10]))
print("speed from optical flow: off by", np.median(wrong).round(2), "m/s at", np.linalg.norm(speed, axis=1).mean().round(1), "m/s")
print("after", round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())), "m: inertial sensors alone", np.linalg.norm(alone.p - path[-1]).round(1),
      "m off, with the camera", np.linalg.norm(eyes.p - path[-1]).round(2), "m")
```

Feed the flow to the filter with `f.body_velocity(flow["body"], np.sqrt(np.diag(flow["body_cov"])))`. Over ground that you take for level
(`height=` in place of `terrain=`) the speed is wrong by the share that the hills have in the height.

## Finding the place on a picture map

With a map there is no drift: `GroundMap.match` compares the camera's picture with the map and finds where it was taken. NASA's
Perseverance landed on Mars this way. The guess may be off by tens of metres, and the light may differ.

```python
photo = world.view(camera, path[1500], attitude[1500])
guess = path[1500] + [25.0, -18.0, 6.0]
found = world.match(photo, camera, guess, attitude[1500], position_sd=30)
print("the guess was", np.linalg.norm(guess - path[1500]).round(1), "m off, the match is", np.linalg.norm(found["position"] - path[1500]).round(2),
      "m off, from", int(found["used"].sum()), "landmarks")
eyes.landmarks(camera, found["points"][found["used"]], found["pixels"][found["used"]], 1.0)   # and into the filter
```

If you know points of the world and where they are in the picture, `nav.solve_pose` gives the pose; wrong matches are left out.

## Laser scans

`ScanOdometry` follows a vehicle by its laser scans alone: each scan is laid on a map of the last ones. `times` says when in the
turn of the scanner each point was measured; the scan is then straightened for the motion during it.

```python
n = 60000                                                                                # a street: ground, house fronts with bays
x, side = rng.uniform(-40, 200, n), rng.choice([-1.0, 1.0], n)
fronts = np.column_stack([x, side * (8 + 1.5 * (np.floor(x / 7) % 2)), rng.uniform(0, 9, n)])
ends = np.column_stack([7 * np.floor(x / 7), side * rng.uniform(8, 9.5, n), rng.uniform(0, 9, n)])
street = np.concatenate([fronts, ends, np.column_stack([x, rng.uniform(-8, 8, n), np.zeros(n)])])

def scan(position, attitude):
    q = street + rng.normal(0, 0.01, street.shape) - position
    q = q[np.linalg.norm(q, axis=1) < 40]
    return q[rng.integers(0, len(q), 8000)] @ nav.matrix(attitude)

stops = np.array([[0.8 * i, 1.5 * np.sin(0.04 * i), 1.5] for i in range(150)])
turns = nav.quaternion(0, 0, np.arctan(1.5 * 0.04 * np.cos(0.04 * np.arange(150)) / 0.8))
odometry = nav.ScanOdometry()
odometry.start(stops[0], turns[0])
for p, q in zip(stops, turns):
    odometry.update(scan(p, q))
print("after", round(0.8 * 149), "m the scans are", np.linalg.norm(odometry.position - stops[-1]).round(3), "m off")
```

When a vehicle comes back to a place it knows, `PoseGraph` spreads the error over the whole round. Joins with `close=True` may be mistakes
(two places that look alike); those that don't fit the rest lose their say. Whether one fits is judged by how sure the way in between is:
after a long round with a poor odometer, being back at the start may well come as a surprise.

```python
angle = np.linspace(0, 2 * np.pi, 201)
round_trip = np.column_stack([50 * np.cos(angle), 50 * np.sin(angle), 0 * angle])
facing = nav.quaternion(0 * angle, 0 * angle, angle + np.pi / 2)
graph, at, turned = nav.PoseGraph(), round_trip[0], facing[0]
graph.add(at, turned)
for i in range(200):                                                                     # an odometer with errors
    step, turn = nav.between(round_trip[i], facing[i], round_trip[i + 1], facing[i + 1])
    step, turn = step + rng.normal(0, 0.03, 3), nav.turned(turn, rng.normal(0, 0.005, 3))
    at, turned = nav.follow(at, turned, step, turn)
    graph.add(at, turned)
    graph.join(i, i + 1, step, turn, sd=(0.03, 0.005))
before = np.linalg.norm(graph.positions - round_trip, axis=1).max()
graph.join(200, 0, [0, 0, 0], [1, 0, 0, 0], sd=(0.05, 0.01), close=True)                 # back at the start
graph.join(50, 150, [0, 0, 0], [1, 0, 0, 0], sd=(0.05, 0.01), close=True)                # a mistake
graph.solve()
print("worst place", before.round(2), "m off before,", np.linalg.norm(graph.positions - round_trip, axis=1).max().round(2), "m after; trust in the two",
      graph.trust[-2:].round(3))
```

## Where to land

`landing_map` judges every place of a height map: the slope of the plane a lander would stand on, the highest rock under it, the room to
the nearest danger, and the chance of coming down safely when the landing misses its aim by `miss` metres.

```python
rocks = nav.make_terrain(400, 400, 0.5, relief=1.5, roughness=0.9, craters=60, crater_radius=(2, 30), seed=2)
sites = nav.landing_map(rocks, radius=2, miss=4)
print(f"{sites.safe.mean():.0%} of the ground is safe")
for place in sites.sites(3, apart=30):
    print("aim at", (round(place["x"], 1), round(place["y"], 1)), "chance", round(place["chance"], 3), "room", round(place["room"], 1), "m")
```

## How exact and how fast

Measured on a laptop with 12 threads, in simulated flights with known truth:

| What | Result |
|---|---|
| Visual-inertial odometry, 807 m in 60 s, 640×480 pictures | 10.5 m off; inertial sensors alone 1,007 m |
| The same with the altimeter over a height map | 1.0 m off |
| The same with a look at the picture map every 10 s | 0.2 m off |
| Laser odometry, 117 m, 20,900 points a scan | 0.34 m off, 2.7 ms a scan; KISS-ICP on the same scans 0.96 m and 19 ms |
| One inertial reading in the filter | 0.08 µs |
| Following points and finding new ones in a 640×480 picture | 0.8 ms |
| 1000 points between two 1920×1080 pictures | 2.1 ms; OpenCV 8.8 ms, with the same accuracy |
| Finding the pose on the picture map | 4.8 ms |
| A graph of 10,000 poses with 200 false joins | 3 s; none of the false ones believed |
| Landing map of 2.25 million places | 0.14 s; slope and room alone with SciPy 0.71 s |

## Limits

- All of this was tested on simulated flights, not on recorded ones. Real pictures blur, and real ground changes with the seasons.
- Visual-inertial odometry needs motion. A vehicle that hovers has nothing to compare; tell the filter with `still()`, or use the flow.
- A height map cannot help above level ground, nor a picture map above water. Over smooth hills and with a poor gyroscope the altimeter alone holds the
  position to tens of metres; with a camera on board as well, to a metre.
- `match_profile` and `GroundMap.match` need a guess: tens to hundreds of metres are fine, a whole country is not.
