# Simulation and control

`fosvirta.sim` provides the sensing and planning that simulations of robots, vehicles and game agents need, for many
agents in one call: LiDAR ray casting, local maps, collision tests, route planners, collision avoidance, pickup tours,
ocean waves, a search map for lost targets and map generators, in 2-D grids and 3-D worlds of boxes. Rivers, waterfalls and beaches are in
[their own guide](water.md), 3-D scans and change detection in [3D scans](scans.md). `fosvirta.control` provides PID controllers, an attitude filter and the planners and
controllers described in [Planning and control](planning.md).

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

## Route planners

`plan_path` finds a collision-free route for a robot of a given radius with a sampling planner: `"rrt_star"` (grows a tree
and rewires it so the path keeps getting shorter), `"fmt_star"` (one pass over a fixed batch of samples) or `"bit_star"`
(batches of samples searched in order of a heuristic, only where the path can still improve). They work in a 2-D `Grid`, in a
3-D `BoxWorld`, or with a function of your own that says which points are free. `shortcut_path` joins random pairs of a path's
points where the straight edge is free, and `path_valid` checks a whole path.

```python
cells = np.zeros((40, 40), np.uint8)
cells[0, :] = cells[-1, :] = cells[:, 0] = cells[:, -1] = 1
cells[1:31, 12:14] = 1
cells[9:39, 26:28] = 1
walls = sim.Grid(cells)
lo, hi = [0, 0], [40, 40]
r = sim.plan_path(walls, [5.5, 5.5], [34.5, 34.5], lo, hi, planner="bit_star", radius=0.4,
                  time_limit=0, max_samples=4000, seed=1)
short = sim.shortcut_path(walls, r["path"], lo, hi, radius=0.4)
print(r["solved"], round(r["cost"], 1), len(r["path"]), "->", len(short), "points;",
      sim.path_valid(walls, short, lo, hi, radius=0.4))
```

Without a time limit they stop at `max_samples`; with `time_limit` (seconds) they stop earlier and the path is the best
found so far. The same call plans through the hole of a wall in a `BoxWorld`.

## Avoiding collisions between agents

`avoid` gives every agent a new velocity close to the one it wants, that keeps it clear of the others, of moving obstacles
and of walls for the next few seconds (sampled reciprocal velocity obstacles: agents share the avoiding, so they do not
oscillate). `colregs=True` adds the rules of the road for vessels. Eight agents crossing a circle through its centre:

```python
n, radius = 8, 0.5
ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
p = 10 * np.c_[np.cos(ang), np.sin(ang)]
goal = -p
v = np.zeros((n, 2))
closest = np.inf
for _ in range(400):
    want = goal - p
    pref = want / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-9)
    v = sim.avoid(p, v, pref, radius, margin=1.1, speeds=[1, 0.75, 0.5, 0.25, 0]).astype(float)
    p = p + v * 0.1
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(n) * 1e9
    closest = min(closest, d.min() - 2 * radius)
print("they all arrive:", bool((np.linalg.norm(goal - p, axis=1) < 0.6).all()), "- closest gap", round(closest, 2), "m")
```

For a guarantee on the commands of any controller, use the control-barrier safety filter in
[Planning and control](planning.md#a-safety-filter-for-many-agents).

## Collecting moving targets

`plan_pickups` finds the best order in which to collect targets that move: each leg intercepts its target at full speed. A
tour is worth the sum of each target's value, discounted by `tau` with the arrival time, for pickups made before their deadline,
within a time limit and a capacity. It tries every order exactly (branch and bound over up to 16 targets, in parallel), and
`intercept_time` is the single-leg calculation.

```python
rng = np.random.default_rng(1)
pos, vel = rng.uniform(-80, 80, (8, 2)), rng.normal(0, 0.5, (8, 2))
value = rng.uniform(1, 3, 8)
tour = sim.plan_pickups([0, 0], 2.0, pos, vel, value, tau=100)
print("order", tour["order"], "value", round(tour["value"], 2), "- tried", tour["tours_tried"], "partial tours")
```

## Ocean waves

`Sea` is a wind sea built from a fetch-limited JONSWAP spectrum (Hasselmann et al. 1973) with Mitsuyasu's directional
spreading and the dispersion relation with surface tension (and, if you give a `depth`, finite depth). The wind speed at 10 m
and the fetch set the height and period of the waves. The spectrum is cut into bands from half the peak frequency down to a
6 cm wave; each band gets a few directions, a frequency and a phase drawn from the `seed`, so a seed always gives the same sea.

The surface is a plain function of position and time: ask for any points and times in any order, there is no grid and no time
stepping. `surface` returns the height, the slopes and the vertical velocity of the water; with `choppiness` it also gives
Gerstner's horizontal shift of the water, which sharpens the crests when you move the points by it. `pose` gives the heave,
pitch and roll of a hull floating on the sea, and `stokes_drift` the slow forward push of the waves with depth, which
carries floating things downwind and fades within a metre or two. The same surface comes out on any number of threads.

```python
sea = sim.Sea(wind_speed=8.0, fetch=800.0, wind_direction=0.0, seed=1)
print(f"Hs {sea.hs:.2f} m, peak period {sea.peak_period:.2f} s, wavelength {sea.peak_wavelength:.1f} m")

xy = np.random.default_rng(0).uniform(-500, 500, (100_000, 2))
water = sea.surface(xy, t=3.0)                       # height, slope and vertical velocity at 100,000 points
print("4 x standard deviation of the height:", round(4 * water["height"].std(), 2), "m")

hull = sea.pose([[0.0, 0.0]], heading=[0.3], t=3.0, length=2.0, beam=1.0)
print("heave, pitch, roll:", [round(float(hull[k][0]), 3) for k in ("heave", "pitch", "roll")])

depth = np.array([0.0, 0.5, 2.0])
print("Stokes drift at 0, 0.5 and 2 m:", np.round(sim.stokes_drift(depth, wind_speed=8.0, fetch=800.0), 3), "m/s")
```

In finite water (`depth=`) the spectrum is JONSWAP times the TMA depth factor (Kitaigorodskii et al. 1975, in the Thompson and
Vincent form; `tma_factor(..., exact=True)` gives the exact function), so shallow water takes energy out of the long waves: a sea
with a 5.9 m peak wavelength is hardly changed at 3 m depth (-1.4%) and loses 38% of its height at 0.5 m.

### Many points at once: Fourier synthesis

For a whole map or image of the sea, `OceanTiles` builds the same sea (same spectrum, spreading, dispersion and depth) on periodic
square tiles by an inverse FFT, after Tessendorf: one `update(t)` gives the height, slopes, vertical velocity and horizontal
shift at all points of every tile, and its cost does not depend on how many waves the spectrum holds. A tile repeats every
`length` metres, so three tiles of different sides each hold a band of wavenumbers (the long waves on the biggest, the ripples on the
smallest) and are added, which hides the repetition. `sample` reads any points by cubic interpolation. For about 150 waves the
direct sum of `Sea` is competitive; for thousands of modes, or a full grid every frame, use the tiles.

```python
tiles = sim.OceanTiles(wind_speed=8.0, fetch=800.0, wind_direction=0.0, seed=1)    # tiles of 256, 16 and 4 m
tiles.update(3.0)                                                                  # all fields of all tiles at t = 3 s
print("tile sides (m):", tiles.lengths, "- grid", tiles.grid, "x", tiles.grid, "- Hs of the field", round(tiles.expected_hs, 3), "m")
grid = tiles.fields(0)["height"]                                                   # the longest waves on a 256 x 256 grid
xy = np.random.default_rng(1).uniform(0, 500, (2000, 2))
water = tiles.sample(xy, choppiness=0.8)                                           # the sum of the tiles at any points
print(grid.shape, water["height"].shape, water["displacement"].shape)
```

`fft2` is the transform itself: a 2D FFT of a square array of power-of-two size, parallel, with the same numbers on any number of threads.

### Foam on the sea

A sum of waves can't break, so `Sea` and `OceanTiles` show no white water by themselves. `sim.SeaFoam` adds it: with `squeeze=True` the sea also says
how strongly its surface is pressed together at a point, foam appears where that is strongest, and it fades over some seconds. How much of the sea turns
white follows the rule that was measured at sea (Monahan and O'Muircheartaigh 1980); `sim.whitecap_coverage(wind)` is that rule.

```python
tiles = sim.OceanTiles(wind_speed=14.0, fetch=200e3, n=128, lengths=[400.0, 90.0], squeeze=True, seed=2)
xy = np.stack(np.meshgrid(np.arange(200) * 3.1, np.arange(200) * 3.1), -1)          # 620 x 620 m of sea
foam = sim.SeaFoam(xy.shape[:2], tiles.mean_square_slope, wind=14.0)
for step in range(80):
    tiles.update(0.25 * step)
    white = foam.update(0.25, tiles.sample(xy)["squeeze"])                          # 0 to 1 at every point
print(f"white: {100 * (white > 0.37).mean():.1f} % of the sea, measured at sea {100 * sim.whitecap_coverage(14.0):.1f} %")
```

### Currents and drift

A floating item goes with the water it sits in and is pushed by the wind on the part that sticks out. Olascoaga et al. (2020) give
its velocity as `(1 - alpha) * water + alpha * wind`, where `alpha` follows from the item's buoyancy ratio (density of water / density
of the item): `wind_share` is 0 for an item just under the surface and grows as more of it is above. The water of the top layer is itself
dragged by the wind, less and less with depth (`shear_mean` for an item that reaches down to its draft).

`tidal_flow` gives the tide through any water map as potential flow: the same volume crosses every section and the flow speeds up in the
narrows. `Eddies` adds swirls that make and lose no water, faded by any strength map (for example zero at the shore).

```python
water = np.ones((40, 120), bool)
water[:12, 50:70] = False; water[28:, 50:70] = False                    # a strait with narrows
depth = np.full(water.shape, 8.0)
tide = sim.tidal_flow(water, depth, cell=10.0, reference_speed=0.8)     # 0.8 m/s through the narrows
print("speed in the narrows:", round(tide["ux"][20, 60], 2), "- at the ends:", round(tide["ux"][20, 5], 2))

eddies = sim.Eddies(water.astype(float), cell=10.0, seed=1)
x = np.array([[300.0, 200.0]])
current = np.stack([tide["ux"][20, 30], tide["uy"][20, 30]]) + 0.1 * eddies.velocity(x, t=0.0)[0]

wind = np.array([6.0, 2.0])                                             # 10 m wind, m/s
for name, delta, draft in (("bag", 1.05, 0.2), ("bottle", 25.0, 0.01)):
    a = sim.wind_share(delta)
    layer = 0.035 * sim.shear_mean(draft)                               # wind-driven water, share of the wind
    print(name, "wind share", round(float(a), 4), "drifts at", np.round((1 - a) * (current + layer * wind) + a * wind, 3), "m/s")
```

### Ship wake

`MichellWake` is the steady wake of a thin hull on deep water by Michell's thin-ship theory: the transverse and divergent waves inside the
Kelvin wedge, from the hull's shape and speed. `x` is metres aft of the hull's centre and `y` metres to port. Give a Wigley hull by length,
beam and draft (or a table of half-breadths), and offsets for several hulls (a catamaran is two). The waves are linear and valid away from
the hull, so fade the sum in behind the stern with `fade_start` and `fade_length`; spray, breaking and propeller wash are not modelled.

```python
wake = sim.MichellWake(speed=1.2, length=2.0, beam=0.25, draft=0.2, offsets=[(0, 0.395), (0, -0.395)],
                       fade_start=1.0, fade_length=0.6)                     # a catamaran at 1.2 m/s
x, y = np.meshgrid(np.linspace(0.5, 24, 300), np.linspace(-8, 8, 200))
w = wake.surface(np.stack([x, y], -1))                                      # height and slopes at every point
print("Froude number", round(wake.froude, 3), "- transverse wavelength", round(wake.transverse_wavelength, 2), "m")
print("largest wave", round(float(np.abs(w["height"]).max()) * 100, 1), "cm - wave resistance of both hulls", round(wake.wave_resistance, 2), "N")
```

### Roll in waves

`simulate_roll` integrates one roll mode, `phi'' + 2 zeta w0 phi' + w0^2 (1 + h(t)) phi = w0^2 m(t)`: `m` is the wave moment (written as the
angle it would heel the ship to, so the linear response per unit is `roll_rao`) and `h` is how much the waves change the restoring arm (GM).
The coefficients of your hull are yours; nothing here computes them. Waves that change the restoring force at twice the natural frequency
make the roll grow (parametric roll) once `h0` is above `4 zeta`; `parametric_growth_rate` gives the growth rate exactly (Floquet), and
`encounter_frequency` turns a wave's frequency into the one the ship meets at its speed and heading.

```python
w0 = 2 * np.pi / 12.0                                      # a roll period of 12 s
for period in (4.5, 6.0, 8.0):                             # encounter periods
    rate = sim.parametric_growth_rate(w0, 0.03, 0.25, 2 * np.pi / period)
    print("encounter period", period, "s: roll", "grows" if rate > 0 else "decays", "at", round(rate, 4), "1/s")

t = np.arange(0, 400, 0.1)
h = 0.25 * np.cos(2 * np.pi / 6.0 * t)                     # GM varies with the waves every 6 s
roll = sim.simulate_roll(t, h=h, natural_frequency=w0, damping_ratio=0.03, vanishing_angle=0.9, angle0=0.01)
print("largest roll", round(float(np.degrees(np.abs(roll["angle"]).max())), 1), "degrees")
```

### A boat in waves (reinforcement learning)

`fv.rl.BoatInWaves` uses the sea above as a batched reinforcement-learning environment: a small twin-thruster boat must reach a goal across a
wind-driven sea with a current. Each episode draws its wind, its sea, its current and its goal; the boat is a three-degree-of-freedom body
(surge, sway, yaw) with drag, wind force, and a force along the wave slope under it. Heave, pitch and roll are not simulated, and the boat's
numbers (mass, drag, thrust) are plain defaults you can change. The action is the two thrusters in [-1, 1].

```python
env = fv.rl.BoatInWaves(n_envs=8, wind_min=6.0, wind_max=12.0)
obs = env.reset(np.arange(8))
for _ in range(200):                                          # steer towards the goal with a one-line rule
    sin_bearing, cos_bearing = obs[:, 3], obs[:, 4]
    turn = np.clip(2.5 * sin_bearing, -1, 1)
    ahead = np.where(cos_bearing > 0.2, 0.9, 0.0)
    obs, reward, terminated, truncated = env.step(np.stack([ahead - turn, ahead + turn], 1).astype(np.float32))
print("reached the goal:", int((env.outcomes == 1).sum()), "of 8; wave height", np.round(env.weather[:3, 2], 2), "m")
```

Train an agent on it like any other batched environment: `agent = fv.rl.Agent("sac", env.observation_size, env.action_space, n_envs=env.n_envs)`
and `agent.train(env, steps)`.

### Sea state from a ship's motion

A boat's motion tells you the sea it is in. `welch_psd` gives the spectrum of a record (heave, or a roll angle); divide it by the square of the
vessel's RAO (the response per unit wave amplitude) to get the wave spectrum as the boat meets it, and `sea_state_from_spectrum` reads Hs, the
peak period, T1 and Tz from it. Hs is the same on any frequency axis, so a moving boat gets it directly; to read the periods, convert from the
encounter to the wave frequency with `encounter_to_wave_spectrum` (head and beam seas; sample fast enough that the shortest waves you care about
are not met above half the sampling frequency).

```python
sea = sim.Sea(wind_speed=8.0, fetch=800.0, seed=4)
dt, n, speed = 0.05, 1 << 16, 5.0
t = np.arange(n) * dt
heave = np.asarray(sea.elevation(np.stack([-speed * t, 0 * t], 1), t))        # a boat steaming into the waves, which travel along +x
omega, density = sim.welch_psd(heave, dt, segment=4096)
state = sim.sea_state_from_spectrum(omega, density)
print("estimated Hs", round(state["hs"], 3), "m, true", round(sea.hs, 3), "m")
wave_omega = 0.1 + 0.002 * np.arange(4000)
w, s = sim.encounter_to_wave_spectrum(omega, density, speed, np.pi, wave_omega)
print("peak period", round(sim.sea_state_from_spectrum(w, s, 0.5, 8.0)["tp"], 2), "s, true", round(sea.peak_period, 2), "s")
```

### Extreme waves

`wave_statistics` finds every wave between zero up-crossings of a record and its crest and height. `crest_exceedance` gives the chance that a crest
passes a multiple of Hs: `"rayleigh"` for a linear narrow-band sea, `"tayfun"` with the steepness `mu` (skewness / 3) for second-order waves, and
`"tayfun_fedele"` with the excess kurtosis added. `Sea.focused` builds the same sea with every component in phase at one place and time, so a crest
of the height you choose appears there (a deterministic rogue wave, for testing a boat or a controller).

```python
sea = sim.Sea(wind_speed=10.0, fetch=2000.0, seed=8)
print("a crest above 1.25 Hs once in", round(1 / float(sim.crest_exceedance(1.25, law="rayleigh"))), "waves (linear sea)")
print("with skewness 0.26 and kurtosis 0.05:", round(1 / float(sim.crest_exceedance(1.25, mu=0.26 / 3, excess_kurtosis=0.05))), "waves")
rogue = sea.focused(0.0, 0.0, 60.0, 1.25 * sea.hs)               # a crest of 1.25 Hs at x = y = 0, t = 60 s
height = float(rogue.elevation(np.array([[0.0, 0.0]]), np.array([60.0]))[0])
print("crest at the focus:", round(height, 3), "m; Hs", round(sea.hs, 3), "m")
```

The Tayfun laws describe a nonlinear sea; the `Sea` is a linear sum, so its own records follow neither law (and a broad spectrum has fewer
large waves than Rayleigh, which is a narrow-band law).

### Ripples and the waves a hull pushes (wave particles)

`sim.WaveParticles` holds the surface as particles that each carry a bump of height and move in a straight line (Yuksel et al. 2007). Emit a ripple,
a straight front, or the water pushed aside by the faces of a moving hull (`emit_faces`: each face displaces area times the speed of the water
against it times dt); `step` moves them, splitting each wavefront into more particles as it spreads, and `height` reads the surface anywhere.
All particles move at one speed, so these waves do not disperse: use the ship wake above or `DispersiveWater` below for a hull's wake, and wave particles for ripples,
splashes, unsteady waves and reflections off a wall (`box=..., reflect=True`). A boat that keeps emitting needs `w.cull(x, y, radius)` (drop the particles far from
the boat) or `max_age`, or the count grows without limit; `emit_hull` takes the spread of each particle from the shape of a closed hull.

```python
w = sim.WaveParticles(radius=1.0, min_amplitude=1e-4)          # wavelength 2 m
w.emit_ripple(0.0, 0.0, 0.05, 1.77, 48)                        # a ring of 48 particles at x = y = 0, 1.77 m/s
w.step(20.0)                                                   # 20 s later the ring is 35 m out
ring = w.height([[35.4, 0.0], [20.0, 0.0], [50.0, 0.0]])
print("height at the ring", round(float(ring[0]), 4), "m, inside and outside it", np.round(ring[1:], 4))
th = np.linspace(0, 2 * np.pi, 16, endpoint=False)             # a round hull of radius 3 m, moving 2 m/s along +x
faces = np.stack([3 * np.cos(th), 3 * np.sin(th), np.cos(th), np.sin(th), np.full(16, 1.2), np.full(16, 0.5)], 1)
hull = sim.WaveParticles(radius=1.0)
hull.emit_faces(faces, np.tile([2.0, 0.0], (16, 1)), dt=0.2, speed=1.5)
hull.step(2.0)
print("crest ahead", round(float(hull.height([[9.0, 0.0]])[0]), 3), "m, trough astern", round(float(hull.height([[-9.0, 0.0]])[0]), 3), "m")
```

### Dispersive water waves (the Kelvin wake)

`sim.DispersiveWater` solves linear water waves with the real dispersion relation on an `n` by `n` periodic grid (Jeschke and Wojtan 2023): long
waves run faster than short ones, at the true speed down to a wavelength of two cells, and the volume stays exactly constant. Drop water in with
`add_volume`, set an initial surface with `set_height`, or drag a pressure patch (a boat) with `add_pressure` each step; the wake is the Kelvin
wake, with the same 19.5 degree edge at every speed (wave particles, which do not disperse, cannot do that). `sponge_cells` adds an absorbing
border, `set_depth` a depth per cell.

```python
w = sim.DispersiveWater(n=128, dx=1.0, dt=1 / 30, depth=50.0, sponge_cells=16)
for s in range(120):
    w.add_pressure(30.0 + 3.0 * s / 30, 64.0, 0.2, 1.0)        # a patch moving at 3 m/s along +x
    w.step()
print("height range", round(float(w.height.min()), 3), "to", round(float(w.height.max()), 3), "m; volume", round(w.volume, 9), "m^3")
k = 2 * np.pi / 10.0
print("a 10 m wave in 50 m of water travels at", round(float(sim.airy_omega(k, 50.0)) / k, 3), "m/s")
```

`sea_state`, `jonswap` and `wavenumber` give the spectrum's parameters, the spectrum itself and the wavenumber of a frequency
without building a sea. 100,000 points on a sea of 156 waves, with slope and velocity, take about 50 ms (30 times numpy).

### Waves on currents and long waves (the combined solver)

`sim.Water` adds a shallow-water flow to the dispersive waves. Long waves, currents and dam breaks run as shallow water; short waves keep their
true speed and are carried by the flow, so a short wave on a current is shifted by the current and squeezed where the flow converges. The volume
stays exact. `set_height`, `set_velocity` (or `set_flow`), `add_volume`, `add_pressure` and `set_depth` set it up; `bulk_flow=False` gives
back the plain dispersive solver. `smooth_height` is the long-wave part of `height`.

```python
w = sim.Water(n=128, dx=1.0, dt=1 / 30, depth=1.0)
x = np.arange(128) + 0.5
w.set_height(np.tile(np.where((x > 32) & (x < 96), 0.2, 0.0), (128, 1)))     # a dam break: 1.2 m against 1.0 m
v = w.volume
w.run(120)
print("height range", round(float(w.height.min()), 3), "to", round(float(w.height.max()), 3), "m; volume kept", abs(w.volume / v - 1) < 1e-10)
```

### Nonlinear waves and rogue waves (high-order spectral)

`sim.Hos` solves the nonlinear water-wave problem on a periodic tile by the high-order spectral method: waves of different lengths exchange energy, steep
waves travel faster than the linear theory says, crests sharpen and a group of waves can focus into a much higher wave than the linear sum. `order`
is how many powers of the steepness are kept: 1 is linear, 3 holds the speed-up of steep waves and the bound second harmonic, 4 and 5 the interactions of
focusing groups. Start from a surface with `set_progressive` (the waves travel one way) or from a surface and potential with `set_state`; the volume
stays exact. Give a `depth` for finite depth. There is no wind. The time step must stay below `max_stable_dt`.

```python
n, L = 64, 100.0
x = np.arange(n) * L / n
k = 2 * np.pi * 2 / L                                  # 50 m waves
for order in (1, 3):
    h = sim.Hos(n=n, length=L, order=order, dt=0.05)
    h.set_progressive(np.tile(0.15 / k * np.cos(k * x), (n, 1)), 1.0, 0.0)     # steepness k a = 0.15
    h.run(400)
    print("order", order, "crest", round(float(h.height.max()), 2), "m, trough", round(float(h.height.min()), 2), "m, volume", round(h.volume, 9))
```

**Breaking waves.** Without breaking, a sea that gets too steep ends the computation. With `breaking=True` a crest breaks as soon as its water runs faster
than 0.85 of the crest itself, loses energy the way it was measured in wave tanks, and leaves `foam`. `breakers` lists the crests that break now: where, how
fast, which way and how strongly. Use an odd `order`; 7 stands the steepest waves.

```python
def group(steep, n=1024, length=40.0, where=20.0, when=12.0):          # 33 waves that meet at one place at one time
    k = 2 * np.pi / length * np.arange(12, 45)
    a = steep / len(k) / k
    x = np.arange(n) * length / n
    return (a[:, None] * np.cos(k[:, None] * (x - where) + np.sqrt(9.81 * k)[:, None] * when)).sum(0)

for steep in (0.25, 0.42):
    tank = sim.Hos(n=1024, rows=1, length=40.0, order=7, dt=0.01, breaking=True)
    tank.set_progressive(group(steep))
    before, white = tank.energy, 0.0
    for _ in range(170):
        tank.run(10)
        white = max(white, float((tank.foam > 0.5).mean()))
    print(f"steepness {steep}: {100 * (1 - tank.energy / before):.0f} % of the energy lost, foam on up to {100 * white:.0f} % of the tank")
```

The loss agrees with the tanks for waves that break gently. For very steep groups it is up to twice as strong as measured.

### Heave and pitch of a ship (strip theory)

`sim.StripShip` computes how a ship moves in waves from the shape of its hull. Give a hull as stations and half-breadths (`sim.StripHull`, or
`StripHull.wigley` for the classic test hull); the added mass and damping of each cross-section are computed once, over a range of frequencies,
and `rao` then gives the heave and pitch per unit wave for any wave frequency, direction and ship speed. `response` sums these over the waves
of a `Sea`: the heave (m) and pitch (rad, bow up) of a ship on a course at a speed, many times in one call. Heave and pitch only, in deep water;
the hull must be symmetric about its centre plane and end in points. The roll is in [`sim.simulate_roll`](#roll-in-waves).

```python
hull = sim.StripHull.wigley(length=3.0, beam=0.3, draft=0.1875)
ship = sim.StripShip(hull, omega_min=0.4, omega_max=14.0, frequencies=32)
lam = np.array([8.0, 2.0, 1.0]) * 3.0                          # wavelengths: 8, 2 and 1 times the length
w = np.sqrt(2 * np.pi * 9.81 / lam)
r = ship.rao(w, mu=np.pi, speed=0.0)                           # head seas, at rest
print("heave RAO", np.round(np.abs(r["heave"]), 2), "pitch RAO", np.round(np.abs(r["pitch"]), 2))
sea = sim.Sea(wind_speed=18.0, fetch=200e3, wind_direction=0.0, seed=4)
big = sim.StripShip(sim.StripHull.wigley(20.0, 2.0, 1.25), omega_min=0.15, omega_max=4.0, frequencies=32)
out = big.response(sea, 0.0, 0.0, np.pi, 6.0, np.arange(0, 60.0, 0.5))   # the ship at (0, 0) at t = 0, course pi, 6 m/s
print("heave range", round(float(out["heave"].min()), 2), "to", round(float(out["heave"].max()), 2), "m")
```

### Buoys that turn waves into electricity

`sim.WaveBuoys` lets any number of buoys go up and down, each in its own sea, with a machine that brakes or pushes them. The waves a buoy has made
still push at it later, and the simulation remembers them. `sim.floating_sphere` makes the tables for a half-sunk sphere; for another body put in tables from a
panel program. `sim.buoy_power` says what theory allows:

```python
ball = sim.floating_sphere(radius=5.0)
p = sim.buoy_power(ball, period=[4.0, 6.0, 9.0], amplitude=1.0)
print("with the best brake", (p["damped"] / 1000).round(), "kW; at most", (p["most"] / 1000).round(), "kW")

buoys = sim.WaveBuoys(ball, 500, stroke=3.0, most_force=1e6, efficiency=0.8)
buoys.sea(height=2.0, period=7.0, seed=1)                              # 500 buoys, each in its own random sea
brake = np.linspace(2e4, 1.2e6, 500)                                   # N s/m, one for each
buoys.run(damping=brake, steps=6000)                                   # five minutes
power = np.convolve(buoys.electricity / buoys.time / 1000, np.ones(50) / 50, "valid")
print(f"best brake about {brake[25:-24][power.argmax()] / 1000:.0f} kN s/m: {power.max():.0f} kW")
```

A learned policy that knows when to push earns about twice as much: see [`rl.BuoyInWaves`](rl.md#rafts-in-rapids-and-buoys-in-waves).

### Ship routes that save fuel

`sim.ship_route` finds the way and the speeds that burn the least fuel for an arrival in time, through waves, wind and currents that change on the way. The
weather is a grid over places and hours, for example from a weather service; `nan` in the wave height is land.

```python
lon, lat, hours = np.arange(-80, 1, 1.0), np.arange(65, 24, -1.0), np.arange(0, 241, 6.0)
X, Y = np.meshgrid(lon, lat)
height = []
for h in hours:                                                        # a storm crosses the North Atlantic
    far = np.hypot((X + 55 - 0.22 * h) * np.cos(np.radians(Y)), Y - 41 - 0.085 * h)
    height.append(np.hypot(1.5 + 5 * np.exp(-((Y - 54) / 8) ** 2), 8 * np.exp(-(far / 7) ** 2)))
weather = sim.SeaWeather(lon, lat, hours * 3600, height=height, wave_x=1.0, wave_y=0.0, earth=True)
ship = sim.Ship(length=220, beam=32, most_power=15e6)                  # or speeds= and powers= of your own ship

days = 86400.0
best = sim.ship_route(weather, (-8, 48), (-70, 41), departure=0, latest=8.5 * days, ship=ship)
straight = sim.ship_route(sim.SeaWeather(lon, lat, earth=True), (-8, 48), (-70, 41))["places"]
plain = sim.ship_voyage(weather, straight, 0, 8.5 * days, ship=ship)
for name, r in (("best", best), ("shortest", plain)):
    print(f"{name}: {r['fuel'] / 1000:.0f} t of fuel, {r['metres'] / 1000:.0f} km, waves up to {r['highest']:.1f} m")
```

`Ship(most_height=6)` never enters higher waves. The added resistance in waves is a simple rule (STAWAVE-1) for waves from ahead: good for
comparing routes, not for promising a fuel bill.

### A learned surrogate of the wave solver

`sim.Fno2d` is a Fourier neural operator: it learns the map between two fields of a solver from examples, for instance the state of the waves now
and a second later, and then does that step many times faster than the solver. Fields are periodic (samples, channels, n, n) arrays. Train it on
states of [`sim.Hos`](#nonlinear-waves-and-rogue-waves-high-order-spectral) (or `sim.Water`), keep some trajectories for testing, and compare with the
linear step. It learns the family of seas it was trained on and nothing beyond; it conserves nothing by construction.

```python
n, L = 16, 100.0
rng = np.random.default_rng(0)
def sample():
    eta = np.zeros((n, n)); psi = np.zeros((n, n))
    for _ in range(4):
        kx, ky = rng.integers(-3, 4, 2); ph = rng.uniform(0, 6.28)
        arg = 2 * np.pi * (kx * np.arange(n)[None, :] + ky * np.arange(n)[:, None]) / n + ph
        eta += 0.05 * rng.normal() * np.cos(arg); psi += 0.3 * rng.normal() * np.sin(arg)
    h = sim.Hos(n=n, length=L, order=1, dt=0.05)
    h.set_state(eta, psi); h.run(20)
    return np.stack([eta, 0.1 * psi]), np.stack([h.height, 0.1 * h.potential])
data = [sample() for _ in range(80)]
x = np.array([a for a, b in data]); y = np.array([b for a, b in data])
op = sim.Fno2d(n=n, in_channels=2, out_channels=2, width=8, modes=4, layers=2, projection=16, seed=0)
hist = op.fit(x[:64], y[:64], epochs=25, batch_size=8, lr=3e-3, validation_x=x[64:], validation_y=y[64:])
err = np.linalg.norm(op.predict(x[64:]) - y[64:]) / np.linalg.norm(y[64:])
print("one second ahead: relative error", round(float(err), 2), "(doing nothing:", round(float(np.linalg.norm(x[64:] - y[64:]) / np.linalg.norm(y[64:])), 2), ")")
```

## Searching for a lost target

`SearchMap` keeps a cloud of weighted particles for where a lost or moving target may be, in 2-D or 3-D. After each look by
searchers that found nothing, `observe_miss` lowers the weights where they could have seen it (range falloff, field of view,
line of sight past walls); `observe_hit` updates after a sighting; `advance` moves the particles with drift and spread;
`look_value` scores a planned look before it is made, and `density` gives a map of where to look next.

```python
sm = sim.SearchMap(20000, 2, seed=3)
sm.init_box([0, 0], [100, 100])
searchers = np.array([[20.0, 30.0, 0.3], [60.0, 70.0, 2.0]])   # x, y, heading
print("chance this look finds it:", round(sm.look_value(searchers, p0=0.9, range=8.0, max_range=25.0, fov=2.0,
                                                          line_of_sight=False), 3))
sm.observe_miss(searchers, p0=0.9, range=8.0, max_range=25.0, fov=2.0, line_of_sight=False)
sm.advance(1.0, drift=[0.3, 0.1], diffusion=0.5)
where = sm.density(10, 10, 10.0)                               # probability per 10 m cell
print(where.shape, round(float(where.sum()), 3))
```

### Search patterns and planned looks

Something was lost near a known point, and a searcher can look around from one place after the other. Search and rescue has
fixed patterns for this: `"rings"`, the expanding `"square"`, `"sector"`, the parallel tracks of a `"sweep"`, and a
`"spiral"`. `search_pattern` gives the places to look from, in order. `try_looks` says what a sequence of looks is worth: when each
of them is over, and how likely the target has been found by then.

```python
lost = sim.SearchMap(20000, 2, seed=1)
lost.init_gaussian([0, 0], 12.0)                               # it was last seen about here, +- 12 m
lost.set_velocities([0.1, 0.0], 0.15)                          # and drifts away, nobody knows exactly how
look = dict(start=(0, 0), speed=4.0, look_time=1.0, range=5.0, time_limit=90)
for name in ("rings", "square", "sector", "sweep", "spiral"):
    path = sim.search_pattern(name, spacing=8, radius=40, step=8)
    r = lost.try_looks(path, **look)
    print(f"{name:7s} {len(r['time']):3d} looks, found within 90 s: {r['found'][-1]:.0%}")
```

A pattern does not know where the target is likely to be. `plan_looks` does: it picks each next look for the highest chance
of finding the target per second of travel and looking, given everything seen before and where the particles will be by
then.

```python
plan = lost.plan_looks(looks=60, **look)
print(f"planned {len(plan['time'])} looks, found within 90 s: {plan['found'][-1]:.0%}")
two = lost.plan_looks(looks=60, **{**look, "start": [(0, 0), (30, 0)]})      # two searchers share the work
print(f"two searchers: {two['found'][-1]:.0%}; looks of each:", np.bincount(two["searcher"]))
```

`drift=` is the current or the wind that carries the target *and* the points along: times and courses take it into account.
With `fov` the searcher looks one way only, and the plan contains headings. Give your own `points` to choose from, or let
`look_grid` make them. Planning 40 looks among 1,600 places with 20,000 particles takes about 5 to 15 milliseconds, so plan
again whenever something new was seen. Over many simulated searches the planned looks found a target that drifts unevenly
after 39 s on average, the best pattern after 48 s; for a target in one of two places it was 23 s against 48 s. With a target
that stays near the datum a pattern is just as good.

To follow the target once it is found, see [Tracking](tracking.md).

## Soft ground: wheels that sink

On sand, snow and Moon dust a wheel sinks, slips and digs itself in. `SoftWheel` knows the forces of a wheel on such ground (the formulas of Bekker, Wong and Reece), `Rovers` drives many
vehicles with such wheels over hills at once.

```python
wheel = sim.SoftWheel("moon", radius=0.25, width=0.2, most=600, bite=0.01)
for slip in (0.0, 0.2, 0.6):
    f = wheel.force(300, slip)
    print(f"slip {slip:.0%}: pulls {f['pull']:6.1f} N, sinks {1000 * f['sink']:.0f} mm")

slope = np.tile(np.arange(60) * 2.0 * np.tan(np.radians(15)), (60, 1))        # 15 degrees uphill in x
rover = sim.Rovers(1, wheel, mass=180, gravity=1.62, heights=slope, cell=2.0)
rover.place(20, 60)
x0 = float(rover.state[0, 0])
rover.step(*rover.aim(0.3, 0.0), steps=1000)                                  # 20 s with wheels that turn for 0.3 m/s
print("it went", round((float(rover.state[0, 0]) - x0) / 20, 2), "m/s; slip", rover.slip[0].mean().round(2))
```

Soils: `'sand'`, `'loam'`, `'snow'`, `'moon'`, or your own numbers as a dict (`sim.soil(name)` shows them). 20,000 rovers with six wheels take 4 ms a step.

## Rain, snow and fog in the laser scanner

A detector that was trained on clear days sees ghosts in the snow. `Weather` puts rain, snow or fog into clean scans: light gets lost on the way, drops and flakes answer in place of the wall,
and what is far disappears.

```python
snow = sim.Weather("snow", rate=3, seed=1, noise=0.02)                        # mm of water an hour
wall = np.full(100_000, 30.0)                                                 # every beam would meet a wall at 30 m
ranges, brightness, fate = snow.ranges(wall, 0.5)                             # fate 0: the wall, 1: a flake, 2: nothing came back
print(f"flakes {np.mean(fate == 1):.0%}, lost {np.mean(fate == 2):.0%}; half of the flakes nearer than", np.median(ranges[fate == 1]).round(1), "m; one sees", round(snow.visibility), "m")
```

`points` takes a cloud (rows of x, y, z from the scanner) in place of ranges. Which drop answers is drawn from the statistics of all drops in the beam at once, not drop by drop: 200,000 beams take a few
milliseconds, and the result is the same as with every drop drawn by itself.

## Avalanches

`Avalanche` lets snow slide down any terrain: how far it comes, how fast, and how hard it hits (Voellmy's friction, as used for hazard maps).

```python
x = np.arange(300) * 5.0
hill = np.tile(np.where(x < 700, -x * np.tan(np.radians(33)), -700 * np.tan(np.radians(33))), (120, 1))
slab = np.zeros_like(hill)
slab[40:80, 15:45] = 1.0                                                      # a metre of snow comes loose
a = sim.Avalanche(hill, cell=5.0, mu=0.2, xi=2000)
a.release(slab)
seconds = a.run()
print(f"still after {seconds:.0f} s; up to {a.top_speed.max():.0f} m/s and {a.top_pressure.max() / 1000:.0f} kPa; it came", int(x[(a.depth > 0.1).any(0)].max() - 700), "m into the valley")
```

`mu` and `xi` depend on the snow and the ground and must be fitted to known avalanches before anyone relies on the result.

## Rivers, waterfalls and beaches

Water that runs over ground (floods, rapids, waterfalls, surf, sand) has [its own page](water.md).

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
estimates roll and pitch from a gyroscope and an accelerometer. For planners that choose the controls themselves (MPPI,
iLQR, NMPC), trackers and safety filters, see [Planning and control](planning.md).

## Reinforcement learning on maps

`fv.rl.GridNavigation` turns these maps into a ready reinforcement-learning environment with many robots at once. See
[Reinforcement learning](rl.md#built-in-environments).

Next: [Planning and control](planning.md), [3D scans](scans.md), then [Deploying models](deploy.md).
