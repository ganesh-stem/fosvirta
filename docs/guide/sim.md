# Simulation and control

`fosvirta.sim` provides the sensing and planning that simulations of robots, vehicles and game agents need, for many
agents in one call: LiDAR ray casting, local maps, collision tests, path planning and map generators, in 2-D grids and
3-D worlds of boxes. `fosvirta.control` provides PID controllers and an attitude filter.

## Grids

A `Grid` is a 2-D map of cells; nonzero cells are solid, and everything outside the map counts as solid. Make one
from an array, or with a generator:

```python
import numpy as np
import fosvirta as fv
sim = fv.sim

walls = np.zeros((200, 300), np.uint8)       # (height, width)
walls[90:110, 50:250] = 1
grid = sim.Grid(walls)
grid.fill_rect(10, 10, 20, 5)               # x, y, width, height

maze = sim.maze(30, 20, seed=3)             # 30 x 20 corridors -> a 61 x 41 grid
print(maze.width, maze.height, maze.cells.shape)
```

| Generator | Makes |
|---|---|
| `maze(cols, rows, seed, corridor, wall, loops)` | a maze; `loops > 0` removes some walls to add cycles |
| `rooms(width, height, max_rooms)` | rooms joined by corridors |
| `caves(width, height, fill, steps)` | cave-like open areas |
| `random_obstacles(width, height, count)` | rectangles scattered on an open map |

## LiDAR

A **pose** is `(x, y, heading)` in cells and radians. `raycast(grid, poses, angles, max_range)` returns, for every
pose and every angle (relative to the heading), the distance to the first solid cell:

```python
poses = np.array([[20.5, 50.5, 0.0], [150.5, 150.5, 1.57]], np.float32)
angles = np.radians(np.arange(0, 360, 10)).astype(np.float32)          # 36 rays
d = sim.raycast(grid, poses, angles, max_range=100.0)
print(d.shape, d[0, :4].round(1))
```

The traversal is exact (each crossed cell is visited once), so thin walls are never missed. Pass
`circles=[[x, y, r], ...]` to make agents' bodies visible to each other's rays.

## Many agents

All functions take one row per agent and run over agents in parallel:

```python
free = sim.free_points(maze, 10_000, seed=0)                     # random positions in free space
poses = np.c_[free, np.zeros(len(free))].astype(np.float32)
D = sim.raycast(maze, poses, angles, max_range=40.0)              # 10,000 x 36 distances
maps = sim.local_map(maze, poses[:4], 9, 6.0)                     # 9 x 9 occupancy around each agent
ok = sim.discs_free(maze, free[:4], 0.4)                          # does a body of radius 0.4 fit?
print(D.shape, maps.shape, ok)
```

| Function | |
|---|---|
| `local_map(grid, poses, cells, extent, heading_aligned)` | a cells × cells occupancy patch around each pose |
| `discs_free(grid, points, r)` | whether a disc of radius r fits at each point |
| `line_of_sight(grid, x0, y0, x1, y1)` | whether the straight line between two points is free |
| `visible_pairs(poses, max_range, fov, grid)` | which agents see which others |
| `nearest_neighbors(points, k)`, `overlapping_pairs(points, radius)` | neighbour and collision queries between agents |
| `move(poses, actions, model, grid)` | step agents forward with a unicycle or other motion model, stopping at walls |

## Path planning

```python
paths, lengths = sim.find_paths(maze, np.array([[1, 1], [1, 39]]), np.array([[59, 39], [59, 1]]))
print([len(p) for p in paths], lengths.round(1))
```

`find_paths` runs A\* for many start–goal pairs at once; each path is a `(k, 2)` array of cells (or `None` when no
path exists). For many agents heading to the same goals, `distance_field(grid, goals)` computes the distance to the
nearest goal from every cell once, and `descend(grid, field, starts)` follows it downhill from any start.
`regions(grid)` labels the connected free areas.

## 3-D worlds of boxes

`BoxWorld(boxes)` holds axis-aligned boxes `(x0, y0, z0, x1, y1, z1)`, such as buildings. `ray_fan(horizontal,
vertical, h_fov, v_fov)` builds the ray directions of a 3-D LiDAR.

```python
rng = np.random.default_rng(1)
lo = np.c_[rng.uniform(-50, 50, (300, 2)), np.zeros(300)]
boxes = np.c_[lo, lo + np.c_[rng.uniform(1, 6, (300, 2)), rng.uniform(2, 20, 300)]].astype(np.float32)
world = sim.BoxWorld(boxes)
fan = sim.ray_fan(64, 4, 2 * np.pi, 0.4)                     # 64 directions around x 4 vertical angles
origins = np.c_[rng.uniform(-50, 50, (100, 2)), np.full(100, 1.5)].astype(np.float32)
dist = world.raycast(origins, fan, 60.0, ground=0.0)         # ground: a floor at height 0
print(dist.shape)
```

`clearance(points, max_distance)` gives the distance from each point to the nearest box, and `sphere_hits(centers,
radius)` tests spheres against the boxes.

## Control

`PID(kp, ki, kd, out_min, out_max)` steers a value to a target. `update(setpoint, measurement, dt)` returns the
control output; arrays control many channels at once.

```python
pid = fv.control.PID(5.0, 1.5, 2.5, out_min=-5, out_max=5)       # kp, ki, kd
x, v = 0.0, 0.0
for _ in range(800):                         # a mass on a spring, driven to position 1
    u = float(np.asarray(pid.update(1.0, x, 0.01)).ravel()[0])
    v += (u - 0.5 * x - 0.2 * v) * 0.01
    x += v * 0.01
print("position after 8 s:", round(x, 3))         # the target is 1
```

`i_limit` bounds the integral term (anti-windup) and `d_filter` smooths the derivative. `ComplementaryFilter(alpha)`
estimates roll and pitch from a gyroscope and an accelerometer.

## Reinforcement learning on maps

`fv.rl.GridNavigation` turns these maps into a ready reinforcement-learning environment with many robots at once. See
[Reinforcement learning](rl.md#built-in-environments).

Next: [Deploying models](deploy.md).
