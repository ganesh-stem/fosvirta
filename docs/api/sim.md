# fosvirta.sim

Simulation and scans: grids and 3-D box worlds, ray casting (LiDAR), local maps, collision tests, map generators, path planners (A*, RRT*, BIT*, FMT*), collision avoidance between agents, pickup tours, a particle-filter search map, a 3-D voxel map, and the comparison of 3-D scans (ICP alignment, M3C2 distances, change objects, block tracking, Kalman series).

```python
from fosvirta import sim
```

| name | summary |
|---|---|
| [`Avalanche`](#avalanche) | Snow (or debris, or sand) that flows down a slope: how fast, how deep, how hard it hits, how far it runs. |
| [`BoxWorld`](#boxworld) | A 3D world of axis-aligned boxes (rows of x0, y0, z0, x1, y1, z1) with a bounding-volume hierarchy: range sensors, sphere collisions and clearances for many... |
| [`DispersiveWater`](#dispersivewater) | Linear water waves with the true dispersion relation on an n x n periodic heightfield (Jeschke and Wojtan 2023; the exponential integrator of eWave): flow... |
| [`Dryden`](#dryden) | Dryden gusts (MIL-F-8785C / MIL-HDBK-1797 spectra) as filtered noise along a flight: step() at the vehicle's height and airspeed gives the gust (along the... |
| [`Eddies`](#eddies) | A divergence-free swirl pattern on top of a strength map: a stream function made of plane waves 40 to 220 m across drifting slowly, multiplied by a strength... |
| [`Effect`](#effect) | What a fault does to some channels of a port. |
| [`Fault`](#fault) | A fault: one Effect or several that come together. |
| [`FaultInjector`](#faultinjector) | Breaks the sensors and actuators of simulated machines on purpose, in many runs at once: to train and test fault detection (fosvirta.anomaly.FaultDetector)... |
| [`Fleet`](#fleet) | Many robots on one Grid, one step at a time, for goals that keep changing: they never share a cell and never swap places. |
| [`Fno2d`](#fno2d) | Fourier neural operator (Li et al. |
| [`Grid`](#grid) | An occupancy map: Grid(array of shape (height, width), nonzero = solid) or Grid(width, height). |
| [`Hos`](#hos) | Nonlinear water waves by the high-order spectral method (West et al. |
| [`M3C2Result`](#m3c2result) | M3C2 distances at the core points with levels of detection (see fosvirta.sim.m3c2). |
| [`MichellWake`](#michellwake) | The steady wake of a thin hull on deep water by Michell's thin-ship theory (1898; Newman, Marine Hydrodynamics, 6.20): a sum of plane waves over the Kelvin... |
| [`OceanTiles`](#oceantiles) | The sea of `Sea` (JONSWAP with the TMA depth factor, cos-2s spreading, dispersion with surface tension and depth) by Fourier synthesis on periodic tiles... |
| [`Rovers`](#rovers) | n rovers on soft ground at once; every wheel sinks, slips and pushes by its own load, speed and steering angle. |
| [`Sea`](#sea) | A wind sea as a sum of plane waves from a fetch-limited JONSWAP spectrum (Hasselmann et al. |
| [`SearchMap`](#searchmap) | Where a lost or moving target probably is: a weighted particle cloud (Bayesian search, as SAROPS), 2D or 3D. |
| [`SoftWheel`](#softwheel) | A wheel on soft ground: how deep it sinks and how hard it pulls, by its load, its slip and its angle of drift (Wong and Reece 1967; sideways: Ishigami et al. |
| [`SoundSpeedProfile`](#soundspeedprofile) | Sound speed against depth through given points by a natural cubic spline (held constant outside them). |
| [`StripHull`](#striphull) | Stations and offsets of a hull symmetric about its centre plane. |
| [`StripShip`](#stripship) | Ordinary strip theory for heave and pitch: the sectional added mass and damping of every station are computed (panel method) over a table of frequencies,... |
| [`ThermalField`](#thermalfield) | Thermals of a convective boundary layer (Allen 2006): count columns of rising air spread at random over a box that repeats, carried along by the wind;... |
| [`VoxelMap`](#voxelmap) | A sparse 3D occupancy map from range scans (LiDAR, depth cameras) that keeps out false hits and moving objects: min_intensity drops faint echoes (snow,... |
| [`Water`](#water) | Shallow-water flow with dispersive surface waves on it (Jeschke and Wojtan 2023) on an n x n periodic grid. |
| [`WaveParticles`](#waveparticles) | Wave particles (Yuksel, House and Keyser 2007): the water surface as particles that each carry a raised-cosine bump of height (and the matching horizontal... |
| [`Weather`](#weather) | What rain, snow or fog does to a laser scanner: a drop close by can answer louder than the wall behind it, and the air swallows light, so that far or dark... |
| [`airy_omega`](#airy_omega) | The Airy dispersion relation omega = sqrt(g k tanh(k depth)) at wavenumbers k (rad/m). |
| [`airy_phase_speed`](#airy_phase_speed) | Phase speed of waves of this wavelength (m/s). |
| [`apply_transform`](#apply_transform) | Points moved by a 4x4 rigid transform. |
| [`avoid`](#avoid) | Collision avoidance for many agents at once (ships, drones, robots, crowds, game units): returns new velocities (n, 2) close to the preferred ones that keep... |
| [`caves`](#caves) | Organic caves (cellular automaton): random fill, then smoothing. |
| [`change_objects`](#change_objects) | Clusters of significant change (loss and gain apart), each a dict: sign, index (core points), centroid, area, mean_distance and volume (2.5D swept volume:... |
| [`colregs_situation`](#colregs_situation) | The rules-of-the-road situation with another vessel: 0 clear, 1 head-on, 2 give-way (it is on our starboard side), 3 stand-on, 4 overtaking. |
| [`crest_exceedance`](#crest_exceedance) | Probability that a wave crest exceeds xi \* Hs (Hs = 4 sigma): 'rayleigh' exp(-8 xi^2); 'tayfun' (second order, steepness mu = skewness / 3); 'tayfun_fedele'... |
| [`crest_threshold`](#crest_threshold) | The crest height, in units of Hs, that is exceeded with probability p (the inverse of crest_exceedance). |
| [`descend`](#descend) | Paths from many start cells down a distance_field to its goals (one Dijkstra, any number of starts). |
| [`discs_free`](#discs_free) | For each (x, y): True if a disc of radius r there overlaps no solid cell. |
| [`distance_field`](#distance_field) | Travel distance from every cell to the nearest goal cell (rows of x, y), shape (height, width); inf on solid or unreachable cells. |
| [`dryden_scales`](#dryden_scales) | The Dryden turbulence scale lengths and intensities (u, v, w) at a height (m) for the wind at 6 m w20 (m/s) and the intensity above 609.6 m. |
| [`emerged_area`](#emerged_area) | Share of the sphere's side view above the water (Eq. |
| [`emerged_height`](#emerged_height) | Height of the part of a floating sphere above the water, in radii (0 to 2), for the buoyancy ratio delta = (density of water) / (density of the item) >= 1... |
| [`encounter_frequency`](#encounter_frequency) | Frequency (rad/s) at which a ship at `speed` meets waves of frequency omega: omega - k U cos(heading), heading the angle between the ship's course and the... |
| [`encounter_to_wave_spectrum`](#encounter_to_wave_spectrum) | A spectrum in the encounter frequency to the wave frequency on the grid omega_wave (deep water). |
| [`estimate_normals`](#estimate_normals) | Surface normals at the queries (default: the points) by a plane fit of the points within `radius` (the nearest max_neighbors if more). |
| [`exponential_integral_e1`](#exponential_integral_e1) | E1(z) for complex z with Re z >= 0. |
| [`fft2`](#fft2) | 2D discrete Fourier transform of a square complex array whose side is a power of two (forward: exp(-i...), inverse: exp(+i...), neither divides by n^2). |
| [`find_paths`](#find_paths) | Shortest paths (A\*, optimal) for many (start, goal) cell pairs at once, in parallel. |
| [`free_points`](#free_points) | n random spawn points (rows of x, y) where a disc of radius r is free, at least min_spacing apart. |
| [`green_deep_water`](#green_deep_water) | The free-surface Green function of a pulsating line source in deep water (e^{-i w t}, nu = w^2 / g) and its x and y derivatives: (G, Gx, Gy). |
| [`heave_section`](#heave_section) | Heave added mass and damping per unit length of one cross-section (deep water, panel method with the free-surface Green function), the wave amplitude it... |
| [`height_exceedance_rayleigh`](#height_exceedance_rayleigh) | Rayleigh probability that a wave height (crest to trough) exceeds xi \* Hs: exp(-2 xi^2). |
| [`icp`](#icp) | Point-to-plane ICP taking `source` onto `target`, coarse to fine over the voxel sizes (pairs within 3 x voxel, Tukey kernel 1.5 x voxel or robust_k, so... |
| [`intercept_time`](#intercept_time) | Time for a vehicle at start moving at speed to meet a target at position moving at velocity (inf if it never can). |
| [`isa`](#isa) | The International Standard Atmosphere at a height (m, -500 to 20000; scalar or array): a dict of temperature (K), pressure (Pa), density (kg/m^3),... |
| [`jonswap`](#jonswap) | The JONSWAP spectrum S(omega) (m^2 s) at angular frequencies omega (rad/s) for a wind and a fetch; with a finite depth, times the TMA depth factor (Bouws et al. |
| [`kalman_series`](#kalman_series) | Constant-velocity Kalman filter and RTS smoother per point over the M3C2 distances of each epoch to epoch 0 (Winiwarter et al. |
| [`line_of_sight`](#line_of_sight) | True if the straight line between the two points crosses no solid cell. |
| [`local_map`](#local_map) | Occupancy patches (n, cells, cells) covering +-extent around each pose (map-aligned, or turning with the heading). |
| [`log_wind`](#log_wind) | Wind speed at heights z (m) from the speed at z_ref over ground of roughness length z0 (0.0002 water, 0.03 open grass, 0.3 suburbs): speed_ref ln(z/z0) /... |
| [`m3c2`](#m3c2) | M3C2 distances from scan points1 to scan points2 at the core points (Lague, Brodu & Leroux 2013). |
| [`mackenzie_sound_speed`](#mackenzie_sound_speed) | Speed of sound in sea water (m/s) by Mackenzie's nine-term equation (J. |
| [`maze`](#maze) | A maze of cols x rows corridor cells, (cols \* (corridor + wall) + wall) cells wide. |
| [`move`](#move) | Moves many agents one step. |
| [`munk_sound_speed`](#munk_sound_speed) | Munk's canonical deep-ocean sound speed profile (J. |
| [`nearest_neighbors`](#nearest_neighbors) | Each point's k nearest other points within max_dist, nearest first: (indices (n, k), -1 where fewer; distances (n, k), inf there). |
| [`overlapping_pairs`](#overlapping_pairs) | Pairs (i, j), i &lt; j, of discs that overlap (one radius, or one per point): an (m, 2) array, sorted. |
| [`parametric_growth_rate`](#parametric_growth_rate) | Growth rate (1/s, negative: decays) of the linear roll with h = h0 cos(W t): the largest Floquet exponent. |
| [`path_valid`](#path_valid) | Whether a whole path is collision-free for a robot of `radius`. |
| [`plan_fleet`](#plan_fleet) | Ways for many robots on one Grid that never run into each other: at every step each goes to one of the four neighbouring cells or stays; two never share a... |
| [`plan_path`](#plan_path) | A collision-free path for a robot of `radius` from start to goal within the bounds lo / hi. |
| [`plan_pickups`](#plan_pickups) | The best order to collect moving targets (2D or 3D): each leg intercepts the target at full speed; a tour's value is the sum of value \* exp(-arrival / tau)... |
| [`points_along`](#points_along) | Points `step` apart along the path through these corners (rows of (x, y)), its first and last one too. |
| [`random_obstacles`](#random_obstacles) | A walled map with `count` random rectangles (sides min_size..max_size cells). |
| [`ray_fan`](#ray_fan) | Unit ray directions (horizontal \* vertical, 3) in the agent's frame: `horizontal` over h_fov radians around +x (2 pi: evenly all around), `vertical` rows... |
| [`raycast`](#raycast) | Range sensors for many poses (rows of x, y, heading in radians); angles relative to the heading, in radians. |
| [`regions`](#regions) | Connected free areas (4-neighbour moves): (labels of shape (height, width), -1 on solid cells; count). |
| [`roll_rao`](#roll_rao) | Amplitude of the roll per unit of wave moment (as a static heel angle) at frequency omega, linear. |
| [`rooms`](#rooms) | Up to max_rooms non-overlapping rooms joined by corridors `corridor` cells wide (all reachable), carved out of solid rock. |
| [`sea_state`](#sea_state) | JONSWAP parameters of a wind sea: wind_speed (m/s at 10 m) and fetch (m, capped where the sea is fully grown) give alpha, gamma, peak_omega (rad/s), hs... |
| [`sea_state_from_spectrum`](#sea_state_from_spectrum) | Moments, Hs = 4 sqrt(m0), the peak period, T1 = 2 pi m0 / m1 and Tz = 2 pi sqrt(m0 / m2) of a spectrum (over omega_lo to omega_hi; hi 0: all). |
| [`search_pattern`](#search_pattern) | Where to look for something lost near a point (the datum: centre, or the origin), as rows of (x, y) in order. |
| [`shear_left`](#shear_left) | Share of the wind-driven surface drift that is left at a depth (m): 1 at the surface, log-linear between the table's points (default, from Laxague et al. |
| [`shear_mean`](#shear_mean) | Mean of shear_left from the surface down to the draft of an item (m): the share of the surface drift its water carries. |
| [`shortcut_path`](#shortcut_path) | Shortcut a path: join random pairs of its points directly when the edge is free. |
| [`simulate_roll`](#simulate_roll) | Roll angle and rate over the times t: phi'' + 2 zeta w0 phi' + c2 \|phi'\| phi' + w0^2 (1 + h(t)) g(phi) = w0^2 moment(t), h the relative change of the... |
| [`soil`](#soil) | What the ground is like: 'sand', 'loam', 'snow' or 'moon', as a dict to change and hand to SoftWheel. |
| [`stokes_drift`](#stokes_drift) | Stokes drift speed (m/s, along the wind) at depths (m below the surface) under the JONSWAP sea of a wind and fetch: (2/g) int w^3 S(w) exp(-2 k z) dw over... |
| [`sweep_pattern`](#sweep_pattern) | Parallel tracks, at most `spacing` apart, over a rectangle round the origin: the ends of the tracks, as rows of (x, y). |
| [`thorp_absorption`](#thorp_absorption) | Absorption of sound in sea water, dB per km, by Thorp's formula (frequency in kHz). |
| [`tidal_flow`](#tidal_flow) | Tidal current through a water map as potential flow, div(h grad p) = 0 with no flow through land, pushed from the west edge (column 0) to the east edge. |
| [`tma_factor`](#tma_factor) | The TMA depth factor Phi (Kitaigorodskii et al. |
| [`trace_rays`](#trace_rays) | Rays from a point source: for each launch angle (radians below the horizontal) a dict of the path (range, depth, angle, time, arc), reflected off the... |
| [`track_regions`](#track_regions) | Rigid motion of the rock around each centre between two scans: ICP of the patch of points1 within `radius` onto the patch of points2 within radius x... |
| [`transmission_loss`](#transmission_loss) | Transmission loss (dB re 1 m) on a (range, depth) grid from a fan of rays by the geometric ray tubes (incoherent), plus Thorp absorption at the frequency;... |
| [`travel_time`](#travel_time) | The time to get from a to a point that is at b now and moves with `drift`, at this speed over ground; inf: never. |
| [`visible_pairs`](#visible_pairs) | Who sees whom: pairs (i, j), sorted, where agent j is within max_range of agent i, inside i's field of view (fov: the full angle in radians around its... |
| [`voxel_downsample`](#voxel_downsample) | One centroid per occupied voxel of edge `voxel` (rows of x, y, z), ordered by voxel: core points for m3c2. |
| [`wave_spectrum_from_response`](#wave_spectrum_from_response) | The wave spectrum, as the vessel meets it, from a response spectrum: density / rao^2 (rao: amplitude per unit wave amplitude at each omega; where it is... |
| [`wave_statistics`](#wave_statistics) | Statistics of an elevation record: skewness, excess kurtosis, Tayfun steepness mu = skewness / 3, Hs = 4 sigma and the mean of the highest third, and for... |
| [`wavenumber`](#wavenumber) | Wavenumber k (rad/m) of angular frequency omega from w^2 = (g k + sigma/rho k^3) tanh(k depth); depth defaults to deep water. |
| [`welch_psd`](#welch_psd) | Welch power spectral density of a record sampled every dt seconds: (omega in rad/s, density per rad/s), one-sided, so that its integral is the variance. |
| [`wind_share`](#wind_share) | The wind's share alpha in the drift (1 - alpha) v_water + alpha v_wind of an item with buoyancy ratio delta (Eq. |

## Avalanche

```python
Avalanche(heights: object, cell: float, mu: float = 0.2, xi: float = 2000.0, density: float = 300.0, gravity: float = 9.81, stop: float = 0.05, least: float = 0.01, threads: int = 0) -> None
```

Snow (or debris, or sand) that flows down a slope: how fast, how deep, how hard it hits, how far it runs. heights: rows x cols, `cell` m apart. mu: dry friction, it
stops where the slope is flatter than atan(mu) (snow: 0.15 to 0.4); xi: turbulent friction in m/s^2, larger is faster (1000 to 3000). density: kg/m^3 of what flows.
It counts as stopped when `stop` of its largest momentum is left. Voellmy's friction in a depth-averaged flow (Christen, Kowalski and Bartelt 2010).

**Attributes**

| name | type | description |
|---|---|---|
| `depth` |  | m, now. |
| `moving` | `bool` |  |
| `speed` |  | m/s, now. |
| `time` | `float` |  |
| `top_depth` |  | m: the largest so far, everywhere. |
| `top_pressure` |  | Pa: density times speed squared, the largest so far (30 kPa breaks a wooden house, 100 kPa uproots old trees). |
| `top_speed` | `object` |  |
| `volume` |  | m^3. |

### Avalanche.release

```python
release(depth: object) -> None
```

Adds snow this deep (m, across the slope), at rest.

### Avalanche.run

```python
run(seconds: float = 600.0) -> float
```

Lets it flow for so long, or until it has stopped -> the seconds that passed.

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

## DispersiveWater

```python
DispersiveWater(n: int = 256, dx: float = 1.0, dt: float = 0.03333333333333333, depth: float = 4.0, levels: Sequence[float] = [], gravity: float = 9.81, correct_numerical_dispersion: bool = True, sponge_cells: int = 0, sponge_rate: float = 2.0, threads: int = 0) -> None
```

Linear water waves with the true dispersion relation on an n x n periodic heightfield (Jeschke and Wojtan 2023; the exponential integrator of eWave): flow rates on the cell faces, surface heights at the centres, the volume conserved exactly, the numerical dispersion of the grid divided out so waves keep their speed down to a wavelength of two cells. Make waves with set_height, add_volume (a splash) or add_pressure (a moving pressure patch, the boat). The height is half a time step behind time.

n: grid size (power of two). dx: cell (m). dt: step (s), refused if the grid cannot take it. depth: uniform depth (m). levels: depths to interpolate between when the depth varies (default 1, 4, 16, 64 m). sponge_cells: absorbing border width (0 = periodic).

**Attributes**

| name | type | description |
|---|---|---|
| `flow` |  | Flow rates on the right and upper cell faces (n, n, 2), m^2/s. |
| `height` |  | Surface height (n, n), x along the columns. |
| `n` | `int` | Number of discrete actions. |
| `time` | `float` |  |
| `volume` |  | Sum of the heights times the cell area (m^3). |

### DispersiveWater.add_pressure

```python
add_pressure(x: float, y: float, head: float, sigma: float) -> None
```

A Gaussian pressure head (m of water) for the next step only.

### DispersiveWater.add_volume

```python
add_volume(x: float, y: float, volume: float, sigma: float) -> None
```

Add water as a Gaussian at the next step.

### DispersiveWater.height_at

```python
height_at(x: float, y: float) -> float
```

### DispersiveWater.run

```python
run(steps: int) -> None
```

### DispersiveWater.set_depth

```python
set_depth(depth: object) -> None
```

A depth per cell (m).

### DispersiveWater.set_height

```python
set_height(height: object) -> None
```

The surface at rest at time 0.

### DispersiveWater.step

```python
step() -> None
```

## Dryden

```python
Dryden(w20: float = 5.0, high_sigma: float = 1.5, seed: int = 0) -> None
```

Dryden gusts (MIL-F-8785C / MIL-HDBK-1797 spectra) as filtered noise along a flight: step() at the vehicle's height and airspeed gives the gust (along the airspeed, across it, vertical) in m/s.

### Dryden.reset

```python
reset(seed: int) -> None
```

### Dryden.series

```python
series(n: int, dt: float, height: float, airspeed: float) -> object
```

n steps at a constant height and airspeed: an (n, 3) array of gusts.

### Dryden.step

```python
step(dt: float, height: float, airspeed: float) -> tuple
```

## Eddies

```python
Eddies(strengths: object, cell: float, modes: int = 24, size_min: float = 40.0, size_max: float = 220.0, period_min: float = 300.0, period_max: float = 900.0, seed: int = 0) -> None
```

A divergence-free swirl pattern on top of a strength map: a stream function made of plane waves 40 to 220 m across drifting slowly, multiplied by a strength field that fades the eddies out wherever you like (e.g. to nothing at the shore, so no water crosses it). Several strength maps are mixed with weights per call. Fixed by the seed.

**Attributes**

| name | type | description |
|---|---|---|
| `layers` | `int` | The model's layers, in order. |
| `modes` | `int` |  |

### Eddies.velocity

```python
velocity(points: object, t: float, weights: object | None = None, threads: int = 0) -> object
```

Eddy velocity (east, north) in m/s at rows of (x, y) points and time t; weights has one number per strength layer (default 1).

## Effect

```python
Effect(kind: str, port: str, size: object = 1.0, channels: Sequence[int] | None = None, one: bool = False, direction: Sequence[float] | None = None) -> None
```

What a fault does to some channels of a port. kind (s: the size, l: the level, 0 to 1 while the fault grows, d: the direction): 'bias' x + s l d; 'drift' x + d s times the integral of l (s per second, growing as long as it lasts); 'scale' x (1 + s l d); 'loss' x (1 - s l d), a weak actuator; 'noise' x + s l d N(0, 1); 'stuck' the value at the moment it began; 'dropout' NaN with probability s l; 'delay' the value s l seconds ago. size: a number, or (from, to), drawn for every run. channels: of the port (None: all). one: hits one of them, drawn for every run. direction: one number per channel; None: a random direction for bias and drift (one channel: a random sign), else 1.

**Attributes**

| name | type | description |
|---|---|---|
| `kind` |  | What it does: 'bias', 'drift', 'scale', 'loss', 'noise', 'stuck', 'dropout' or 'delay'. |
| `port` |  | The port it works on. |
| `size` |  | Its size, or (from, to) when every run draws its own. |

## Fault

```python
Fault(name: str, effects: object, start: object = 0.0, ramp: object = 0.0, duration: object | None = None, every: float = 0.0, weight: float = 1.0, nuisance: bool = False) -> None
```

A fault: one Effect or several that come together. Times are seconds, a number or (from, to), drawn for every run: start (from the beginning of the run), ramp (until its full size), duration (None: for good). every: once over, it comes back after this long on average (0: never). weight: how often it is drawn, against the other faults. nuisance: not a fault but part of normal life (spray, a gust): it happens in every run, besides the run's fault, and is not reported as one.

**Attributes**

| name | type | description |
|---|---|---|
| `effects` |  | What it does, one Effect or several. |
| `name` |  | What the fault is called. |
| `nuisance` |  | Whether it is part of normal life and never reported as a fault. |

## FaultInjector

```python
FaultInjector(ports: dict, faults: Sequence[fosvirta.sim.Fault], n: int | None = None, dt: float = 1.0, p_fault: float = 0.5, seed: int = 0, num_threads: int = 0) -> None
```

Breaks the sensors and actuators of simulated machines on purpose, in many runs at once: to train and test fault detection (fosvirta.anomaly.FaultDetector) and controllers. ports: {name: channels}. faults: a list of Fault. n: runs (None: one, without an axis for the runs). dt: seconds per step. Every run gets one of the faults with probability p_fault, and draws its start, size and direction from its own seeded stream. In the simulation's loop, pass each port's values through apply once per step, then call step(). What a detector finds here says something about faults of the sizes you put in, and no more.

**Attributes**

| name | type | description |
|---|---|---|
| `fault` |  | Each run's fault, as an index into names; -1: none. |
| `level` |  | How far each run's fault has grown now, 0 to 1. |
| `levels` |  | (runs, faults): the level of every fault now, nuisances too. |
| `names` |  | The faults' names. |
| `size` |  | How big each run's fault is: 0 the small end of its sizes, 1 the big end. |
| `start` |  | When each run's fault begins (s), NaN: none. |
| `time` |  | Seconds since each run began. |

### FaultInjector.apply

```python
apply(port: object, x: object, out: object | None = None) -> object
```

This step's values of a port, (runs, channels), with the faults in them; float32 stays float32. out: where to write them (x itself: in place). Once per port and step.

### FaultInjector.assign

```python
assign(faults: object | None) -> None
```

Which fault each run gets, by name or index (None: no fault), instead of drawing it; one name: the same for all runs. assign(None): draw again. Starts all runs anew.

### FaultInjector.clear

```python
clear(run: int = 0) -> None
```

The fault of this run is repaired.

### FaultInjector.reset

```python
reset(runs: object | None = None, seeds: object | None = None) -> None
```

New runs, with everything drawn anew: all of them, or those listed (or a mask of them). seeds: one per run; the same seed gives the same fault.

### FaultInjector.run

```python
run(data: dict) -> tuple
```

Whole recordings at once: {port: (times, runs, channels)}. Returns the same with the faults in them, and the level of each run's fault (times, runs): above 0 while it is there.

### FaultInjector.step

```python
step() -> None
```

dt seconds pass: faults begin, grow and end.

## Fleet

```python
Fleet(grid: fosvirta.sim.Grid, cells: object, seed: int = 0, threads: int = 0) -> None
```

Many robots on one Grid, one step at a time, for goals that keep changing: they never share a cell and never swap places. cells: rows of (x, y) where they start.

**Attributes**

| name | type | description |
|---|---|---|
| `cells` | `object` |  |

### Fleet.step

```python
step(goals: object) -> object
```

One step towards the goals (rows of x, y; several robots may have the same). Returns the new cells.

## Fno2d

```python
Fno2d(n: int = 32, in_channels: int = 1, out_channels: int = 1, width: int = 16, modes: int = 8, layers: int = 4, projection: int = 64, seed: int = 0, threads: int = 0) -> None
```

Fourier neural operator (Li et al. 2021) on periodic n x n fields: a lifting, layers of a pointwise map plus a learned Fourier multiplier on the lowest modes, and a projection. Learns the map between fields of a solver, e.g. the state of Hos now and a second later. Arrays are (samples, channels, n, n). Trained with Adam on the mean square error, in double precision; the result does not depend on the number of threads.

n: grid points per side (power of two). width: hidden channels. modes: Fourier modes kept per axis (2 modes + 1 &lt;= n). layers: Fourier layers. projection: hidden units of the output map.

**Attributes**

| name | type | description |
|---|---|---|
| `parameter_count` | `int` | Number of trainable parameters. |
| `parameters` | `object` |  |

### Fno2d.fit

```python
fit(x: object, y: object, epochs: int = 50, batch_size: int = 8, lr: float = 0.001, lr_final_fraction: float = 0.01, weight_decay: float = 0.0, clip_norm: float = 0.0, shuffle: bool = True, seed: int = 0, verbose: int = 1, validation_x: object | None = None, validation_y: object | None = None) -> dict
```

Adam on the mean square error with a cosine decay of the learning rate to lr_final_fraction \* lr. With validation data the weights of the best epoch are kept. verbose: 0 prints nothing, 1 (the default) a line per epoch with the time, loss, val_loss and learning rate, k > 1 every k-th epoch. Returns the history: loss, val_loss, best_epoch.

### Fno2d.loss

```python
loss(x: object, y: object) -> float
```

Mean square error.

### Fno2d.loss_and_gradient

```python
loss_and_gradient(x: object, y: object) -> tuple
```

The mean square error and its gradient with respect to the parameters.

### Fno2d.predict

```python
predict(x: object) -> object
```

The output fields (samples, out_channels, n, n).

### Fno2d.set_parameters

```python
set_parameters(parameters: object) -> None
```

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

## Hos

```python
Hos(n: int = 64, length: float = 100.0, depth: float = 0.0, gravity: float = 9.81, order: int = 3, dealias: bool = True, modes: int = 0, dt: float = 0.05, threads: int = 0) -> None
```

Nonlinear water waves by the high-order spectral method (West et al. 1987) on an n x n periodic tile: surface height and surface potential, the vertical velocity from a series to order M, fourth-order Runge-Kutta in time. order=1 is linear, 3 holds the Stokes frequency shift and the bound waves, 4 and more the five-wave interactions of focusing groups. Volume is conserved exactly; the energy to the truncation. No breaking, no wind, no walls.

n: grid points per side (power of two). length: side of the tile (m). depth: m, 0 = infinitely deep. order: M, 1 to 8. dealias: keep only the modes up to n / (M + 3). modes: keep fewer (0 = as many as dealiasing allows), to compare orders at the same resolution. dt: step (s); the Runge-Kutta limit is max_stable_dt.

**Attributes**

| name | type | description |
|---|---|---|
| `energy` |  | Kinetic plus potential energy per unit density (m^5/s^2). |
| `height` |  | Surface height (n, n), x along the columns. |
| `kinetic_energy` | `float` |  |
| `max_stable_dt` | `float` |  |
| `modes_kept` |  | The highest mode number kept in x and y. |
| `n` | `int` | Number of discrete actions. |
| `order` | `int` |  |
| `potential` |  | Velocity potential at the surface (n, n). |
| `potential_energy` | `float` |  |
| `time` | `float` |  |
| `velocity` |  | Velocity of the water at the surface (n, n, 3): u, v, w. |
| `vertical_velocity` |  | phi_z at the surface (n, n). |
| `volume` | `float` |  |

### Hos.linear_omega

```python
linear_omega(k: float) -> float
```

### Hos.run

```python
run(steps: int) -> None
```

### Hos.set_progressive

```python
set_progressive(eta: object, dir_x: float = 1.0, dir_y: float = 0.0) -> None
```

Start from eta with the potential of the linear waves that travel along (dir_x, dir_y).

### Hos.set_state

```python
set_state(eta: object, psi: object) -> None
```

### Hos.step

```python
step() -> None
```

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

## MichellWake

```python
MichellWake(speed: float, length: float, beam: float = 0.0, draft: float = 0.0, offsets: object | None = None, half_breadth: object | None = None, nxi: int = 160, nzeta: int = 40, gravity: float = 9.81, density: float = 1025.0, theta_max: float = 1.45, theta_count: int = 4001, k_max: float = 0.0, fade_start: float = 0.0, fade_length: float = 0.0) -> None
```

The steady wake of a thin hull on deep water by Michell's thin-ship theory (1898; Newman, Marine Hydrodynamics, 6.20): a sum of plane waves over the Kelvin directions, with the amplitude of each from the hull's shape. x is metres aft of the hull's centre, y metres to port. Several hulls (a catamaran) are offsets of the same hull. Linear far-field waves: use fade_length to fade the sum in behind the stern; no breaking, spray, planing or propeller wash. Also gives Michell's wave resistance.

**Attributes**

| name | type | description |
|---|---|---|
| `components` |  | Number of plane waves in the sum (after the taper). |
| `froude` |  | U / sqrt(g L) of the hull. |
| `resistance_coefficient` |  | R / (1/2 rho U^2 S), S the wetted area of the hulls. |
| `transverse_wavelength` |  | 2 pi U^2 / g (m). |
| `wave_resistance` |  | Michell's wave resistance (N). |

### MichellWake.amplitude

```python
amplitude() -> tuple
```

The directions theta (rad) and the complex amplitude A(theta) of the wave in each (metres per radian), all hulls added.

### MichellWake.surface

```python
surface(points: object, threads: int = 0) -> dict
```

Height (m) and slopes d/dx, d/dy of the wake at rows of (x aft, y to port) points.

## OceanTiles

```python
OceanTiles(wind_speed: float = 8.0, fetch: float = 800.0, wind_direction: float = 0.0, depth: float = inf, n: int = 256, lengths: Sequence[float] = [256.0, 16.0, 4.0], cut_fraction: float = 0.25, min_wavelength: float = 0.06, spreading: float = 16.0, limit_fetch: bool = True, seed: int = 0, gravity: float = 9.81, surface_tension: float = 0.074, density: float = 1025.0, threads: int = 0) -> None
```

The sea of `Sea` (JONSWAP with the TMA depth factor, cos-2s spreading, dispersion with surface tension and depth) by Fourier synthesis on periodic tiles (Tessendorf 2001): one inverse FFT gives the height, slopes, vertical velocity and Gerstner shift at all n x n points of a tile. Cascades (Dupuy and Bruneton 2012) add tiles of different sides, each with its band of wavenumbers, so the surface does not visibly repeat. update(t), then fields(i) for the grids or sample(points) for any points (cubic interpolation). Same fields on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `bands` |  | The wavenumber band (rad/m) [low, high) each tile holds. |
| `cascades` |  | Number of tiles. |
| `expected_hs` |  | 4 sqrt(expected_variance): the average significant height of the field (m). |
| `expected_variance` |  | Variance of the surface the modes carry (m^2). |
| `grid` |  | Grid points per side of every tile. |
| `lengths` |  | Side of each tile (m). |

### OceanTiles.fields

```python
fields(cascade: int = 0) -> dict
```

The grids of one cascade at the last update: height, slope_x, slope_y, vertical_velocity, shift_x, shift_y (n x n, row iy, column ix, x = ix \* length / n).

### OceanTiles.sample

```python
sample(points: object, choppiness: float = 0.0) -> dict
```

The sum of all cascades at points (rows of (x, y), any leading shape) at the time of the last update, by cubic interpolation on the periodic tiles: a dict as `Sea.surface` (height, slope, vertical_velocity and, with choppiness > 0, displacement).

### OceanTiles.update

```python
update(t: float) -> None
```

Evaluate every tile at time t (three inverse FFTs per tile).

## Rovers

```python
Rovers(n: int, wheel: fosvirta.sim.SoftWheel, mass: float = 180.0, gravity: float = 1.62, height: float = 0.5, wheels: object | None = None, dt: float = 0.02, wheel_time: float = 0.2, max_torque: float | None = None, inertia: float | None = None, heights: object | None = None, cell: float = 1.0, origin: object = (0.0, 0.0), threads: int = 0) -> None
```

n rovers on soft ground at once; every wheel sinks, slips and pushes by its own load, speed and steering angle. wheel: a SoftWheel. wheels: rows of
x, y (m, forwards and to the left of the centre of mass). heights: a map (rows x cols, `cell` m apart, sample [0, 0] at `origin`); None: level.

**Attributes**

| name | type | description |
|---|---|---|
| `energy` |  | n: J that the wheels have used since place(). |
| `sink` |  | n x wheels: m. |
| `slip` |  | n x wheels: 0 rolls, 1 spins on the spot, more: it slides back while it spins. |
| `spin` |  | n x wheels: rad/s. |
| `state` |  | n x 9: x, y, z, heading, pitch, roll, speed forwards, speed to the left, turning rate. |
| `torque` |  | n x wheels: N m. |

### Rovers.aim

```python
aim(speed: object, rate: object = 0.0) -> tuple
```

What the wheels must do for a speed forwards (m/s) and a turning rate (rad/s), all rolling round one point: (turning, steering), n x wheels each.

### Rovers.place

```python
place(x: object, y: object, heading: object = 0.0, which: object | None = None) -> None
```

Puts all rovers (or those numbered in `which`) somewhere, at rest.

### Rovers.step

```python
step(turning: object, steering: object | None = None, steps: int = 1) -> None
```

turning: the wanted rad/s of each wheel (n x wheels, or fewer to repeat), steering: rad. Moves all by steps \* dt.

## Sea

```python
Sea(wind_speed: float = 8.0, fetch: float = 800.0, wind_direction: float = 0.0, depth: float = inf, min_wavelength: float = 0.06, bands_peak: int = 16, directions_peak: int = 6, bands_tail: int = 20, directions_tail: int = 3, spreading: float = 16.0, limit_fetch: bool = True, seed: int = 0, gravity: float = 9.81, surface_tension: float = 0.074, density: float = 1025.0, threads: int = 0) -> None
```

A wind sea as a sum of plane waves from a fetch-limited JONSWAP spectrum (Hasselmann et al. 1973) with Mitsuyasu's directional spreading, dispersion with surface tension and optional finite depth. The spectrum is cut into log-spaced bands from half the peak frequency to the shortest wave; each band gets a few directions drawn evenly from the spreading function, a random frequency and a random phase (seed). The surface is a pure function of (x, y, t): ask for any points and times in any order. Same surface on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `components` |  | The wave components: amplitude (m), wavenumber (rad/m), omega (rad/s), direction_x, direction_y and phase (rad). |
| `hs` |  | Significant wave height 4 sqrt(variance) of the components (m). |
| `hs_growth_law` |  | Hs of the growth law g Hs/U^2 = 0.0016 sqrt(g F/U^2) (m). |
| `mean_square_slope` |  | Mean square slope of the surface (Cox and Munk: 0.003 + 0.00512 U). |
| `peak_omega` |  | Angular frequency of the peak (rad/s). |
| `peak_period` |  | Period of the spectrum's peak (s). |
| `peak_wavelength` |  | Deep-water wavelength of the peak (m). |
| `size` |  | Number of wave components. |

### Sea.elevation

```python
elevation(points: object, t: object = 0.0) -> object
```

Only the height eta (m) at points and time t (cheaper than `surface`).

### Sea.focused

```python
focused(x0: float, y0: float, t0: float, crest: float) -> fosvirta.sim.Sea
```

The sea focused on a crest of height `crest` at (x0, y0, t0) (Boccotti's quasi-determinism): each component's amplitude becomes crest \* a^2 / sum a^2 and its phase is set so that all are crests at the focus. The surface there is exactly `crest`; elsewhere it is crest times the normalised space-time autocovariance of this sea.

### Sea.pose

```python
pose(positions: object, heading: object, t: object = 0.0, length: float = 2.0, beam: float = 1.0) -> dict
```

Pose of hulls floating on the sea: dict of `heave` (m, the mean height under the bow, stern and both sides), `pitch` (rad, bow up positive) and `roll` (rad, port up positive) from the slopes between those points over the hull's length and beam. positions rows of (x, y); heading in radians (one per position).

### Sea.stokes_drift

```python
stokes_drift(depth: object) -> object
```

Stokes drift velocity (vx, vy) of this sea's components at depths (m below the surface): sum of w k a^2 exp(-2 k z) along each wave's direction (the cosh form in finite depth).

### Sea.surface

```python
surface(points: object, t: object = 0.0, choppiness: float = 0.0) -> dict
```

The surface at points (rows of (x, y), any leading shape) and time t (one value, or one per point): a dict with `height` eta (m), `slope` (d eta/dx, d eta/dy), `vertical_velocity` d eta/dt (m/s) and, with choppiness > 0 (0..1), `displacement`: Gerstner's horizontal shift of the water at each point, which sharpens the crests when you move the points by it.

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

### SearchMap.found_by

```python
found_by(points: object, times: object, drift: object | None = None, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> object
```

The probability to have found the target by each of these looks, made at the given times (s from now, in any order, by any number of searchers). drift moves target and points alike.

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

### SearchMap.look_grid

```python
look_grid(spacing: float, horizon: float = 0.0, fov: float = 7.0) -> object
```

Poses to choose looks from, `spacing` apart wherever the target may be in the next `horizon` seconds (at most 4,000 places: wider apart if there would be more); with a limited field of view, in 8 headings each.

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

### SearchMap.plan_looks

```python
plan_looks(points: object | None = None, looks: int = 20, start: object | None = None, speed: float | None = None, look_time: float = 1.0, drift: object | None = None, time_limit: float | None = None, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> dict
```

Where to look next, and next after that: `looks` looks chosen from points (rows of position, or position and heading; None: look_grid, `range` apart), each time the one that finds the target with the highest probability per second of travel and looking, given what the looks before it would have found. The particles move on with their own velocities meanwhile. start: where the searcher is, or one row per searcher (they share the work); None: already at the first look. speed: over ground (None: travel takes no time). look_time: s a look takes. drift: of the water or air, which carries the target and the look points along. time_limit: s, no look that ends later. Returns a dict in the order of time: index (into points), points (where it looks from, drifted along), heading, time (s, when the look is over), found (the probability to have found it by then), searcher.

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

### SearchMap.try_looks

```python
try_looks(points: object, start: object | None = None, speed: float | None = None, look_time: float = 1.0, drift: object | None = None, time_limit: float | None = None, p0: float = 0.9, range: float = 10.0, max_range: object | None = None, fov: float = 7.0, line_of_sight: bool = True) -> dict
```

What looking from these points in this order is worth (a search_pattern, say): a dict like plan_looks'. The map itself is not changed.

## SoftWheel

```python
SoftWheel(soil: object, radius: float, width: float, most: float, bite: float = 0.0) -> None
```

A wheel on soft ground: how deep it sinks and how hard it pulls, by its load, its slip and its angle of drift (Wong and Reece 1967; sideways:
Ishigami et al. 2007). soil: a name or a dict (see sim.soil). radius, width, bite (height of the cleats): m. most: the largest load that will
come (N); a table is made up to it.

**Attributes**

| name | type | description |
|---|---|---|
| `most` | `float` |  |
| `radius` | `float` |  |
| `width` | `float` | Width in cells. |

### SoftWheel.exact

```python
exact(load: object, slip: object, drift: object = 0.0) -> dict
```

As force, by integrating over the wheel instead of from the table: slower, for looking closely.

### SoftWheel.force

```python
force(load: object, slip: object, drift: object = 0.0) -> dict
```

Numbers or arrays -> dict: pull (N forwards, what is left after the soil's resistance), side (N to the left), torque (N m), sink (m).
slip: 1 - speed / (radius \* turning speed): 0 rolls, 1 spins on the spot, -1 is locked. drift: rad from where the wheel points to where it goes.

## SoundSpeedProfile

```python
SoundSpeedProfile(depths: object, speeds: object) -> None
```

Sound speed against depth through given points by a natural cubic spline (held constant outside them).

### SoundSpeedProfile.c

```python
c(z: object) -> object
```

Sound speed (m/s) at depths z.

### SoundSpeedProfile.dc

```python
dc(z: object) -> object
```

Its gradient with depth (1/s).

## StripHull

```python
StripHull(x: object, z: object, half_breadth: object) -> None
```

Stations and offsets of a hull symmetric about its centre plane.

x: stations (increasing, bow at the larger x). z: depths from -draft to 0. half_breadth: (len(x), len(z)) half-breadths (m).

**Attributes**

| name | type | description |
|---|---|---|
| `area` |  | Section areas (m^2) at the stations. |
| `centre_of_buoyancy` | `float` |  |
| `draft` | `float` |  |
| `length` | `float` |  |
| `volume` | `float` |  |
| `waterplane_area` | `float` |  |
| `x` | `object` |  |

### StripHull.wigley

```python
wigley(length: float, beam: float, draft: float, stations: int = 21, depths: int = 11) -> fosvirta.sim.StripHull
```

The Wigley hull.

## StripShip

```python
StripShip(hull: fosvirta.sim.StripHull, gravity: float = 9.81, density: float = 1025.0, pitch_radius_fraction: float = 0.25, centre_of_gravity: float = 1e+300, omega_min: float = 0.15, omega_max: float = 4.0, frequencies: int = 40, panels_per_side: int = 12, threads: int = 0) -> None
```

Ordinary strip theory for heave and pitch: the sectional added mass and damping of every station are computed (panel method) over a table of frequencies, then the coupled heave-pitch equations with forward speed give the motion in waves. Symmetric hulls with end sections of no area; deep water; the waves at the centre line.

pitch_radius_fraction: the radius of gyration in pitch over the length. centre_of_gravity: x of the centre of gravity (default: the centre of buoyancy). omega_min, omega_max, frequencies: the range and size of the table of sectional coefficients.

**Attributes**

| name | type | description |
|---|---|---|
| `heave_natural_frequency` | `float` |  |
| `heave_stiffness` | `float` |  |
| `mass` | `float` |  |
| `pitch_inertia` | `float` |  |

### StripShip.rao

```python
rao(omega: object, mu: float = 3.141592653589793, speed: float = 0.0) -> dict
```

Heave (m per m) and pitch (rad per rad of wave slope, bow DOWN positive) as complex amplitudes, for waves of frequency omega (rad/s) travelling at the angle mu to the course (0: following, pi: head), and the encounter frequency.

### StripShip.response

```python
response(sea: fosvirta.sim.Sea, x0: float, y0: float, course: float, speed: float, t: object) -> dict
```

Heave (m) and pitch (rad, bow UP positive) of the ship that is at (x0, y0) at t = 0 on the course (rad from +x) at the speed, in the waves of a Sea.

### StripShip.section

```python
section(station: int, omega: float) -> tuple
```

The sectional added mass and damping at a station from the table.

## ThermalField

```python
ThermalField(w_star: float = 2.5, z_i: float = 1400.0, size: float = 4000.0, count: int = 12, wind_x: float = 0.0, wind_y: float = 0.0, seed: int = 0) -> None
```

Thermals of a convective boundary layer (Allen 2006): count columns of rising air spread at random over a box that repeats, carried along by the wind; vertical_wind(x, y, z, t) is the air's vertical speed (m/s, up positive).

**Attributes**

| name | type | description |
|---|---|---|
| `centres` |  | (count, 2) positions of the thermals at t = 0. |

### ThermalField.mean_updraft

```python
mean_updraft(z: float) -> float
```

Allen's mean updraft in a thermal at height z (m).

### ThermalField.outer_radius

```python
outer_radius(z: float) -> float
```

Radius (m) beyond which a thermal has no lift at height z.

### ThermalField.vertical_wind

```python
vertical_wind(x: object, y: object, z: object, t: object = 0.0) -> object
```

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

## Water

```python
Water(n: int = 256, dx: float = 1.0, dt: float = 0.016666666666666666, depth: float = 4.0, levels: Sequence[float] = [], gravity: float = 9.81, correct_numerical_dispersion: bool = True, bulk_flow: bool = True, filter_scale: float = 1.5, damping: float = 0.25, min_depth: float = 0.02, sponge_cells: int = 0, sponge_rate: float = 2.0, threads: int = 0) -> None
```

Shallow-water flow with dispersive surface waves on it (Jeschke and Wojtan 2023) on an n x n periodic grid. At every step the surface and the flow are split by a Gaussian low-pass of width equal to the depth: waves much longer than the depth follow the nonlinear shallow-water equations (upwind momentum scheme), the shorter ones are Airy waves with the true dispersion relation, carried along by the flow. Volume is conserved exactly. Not here: walls, dry cells, the gradient penalty.

n: grid size (power of two). dx: cell (m). dt: step (s). depth: uniform rest depth (m). bulk_flow=False turns the decomposition off (every wave is an Airy wave, as in DispersiveWater). filter_scale: the low-pass width in depths (the paper's 1 makes short waves 11% too slow at k H = 3; 1.5 does not). damping: the paper's gamma. sponge_cells: absorbing border (0 = periodic).

**Attributes**

| name | type | description |
|---|---|---|
| `flow` |  | Total flow rates on the right and upper faces (n, n, 2), m^2/s. |
| `height` |  | Surface height above the rest level (n, n), half a step behind time. |
| `n` | `int` | Number of discrete actions. |
| `smooth_height` |  | The smooth (shallow-water) part of the height at the last step. |
| `time` | `float` |  |
| `velocity` |  | Velocity of the smooth flow on the right and upper faces (n, n, 2), m/s. |
| `volume` | `float` |  |

### Water.add_pressure

```python
add_pressure(x: float, y: float, head: float, sigma: float) -> None
```

### Water.add_volume

```python
add_volume(x: float, y: float, volume: float, sigma: float) -> None
```

### Water.height_at

```python
height_at(x: float, y: float) -> float
```

### Water.run

```python
run(steps: int) -> None
```

### Water.set_depth

```python
set_depth(depth: object) -> None
```

The rest depth per cell (m).

### Water.set_flow

```python
set_flow(flow: object) -> None
```

The total flow rates on the faces (n, n, 2).

### Water.set_height

```python
set_height(height: object) -> None
```

### Water.set_velocity

```python
set_velocity(velocity: object) -> None
```

A smooth flow: velocities on the right and upper faces (n, n, 2); the flow rate is depth times velocity.

### Water.step

```python
step() -> None
```

## WaveParticles

```python
WaveParticles(radius: float = 1.0, min_amplitude: float = 1e-05, amplitude_exponent: float = 1.0, box: Sequence[float] | None = None, reflect: bool = False, max_particles: int = 4000000, max_age: float = 0.0, threads: int = 0) -> None
```

Wave particles (Yuksel, House and Keyser 2007): the water surface as particles that each carry a raised-cosine bump of height (and the matching horizontal displacement) and move in straight lines. Waves are made by emitting particles: a ripple, a straight front, or the water pushed aside by the faces of a moving hull. A front of particles spaced d apart (d &lt;= radius / 2) has a crest height of about amplitude \* radius / d. The wavelength of the waves is 2 \* radius.

radius: half the wavelength (m). min_amplitude: particles that would fall below it are dropped at their next subdivision. amplitude_exponent: children get 3^-p of the parent's amplitude; 1 conserves volume (the paper), 0.5 energy (a circular wave falls as 1/sqrt(r)). box: (x0, y0, x1, y1); particles leaving it are removed, or reflected if reflect=True. max_age: particles older than this (s) are removed.

**Attributes**

| name | type | description |
|---|---|---|
| `particles` | `dict` |  |
| `size` | `int` |  |
| `time` | `float` |  |
| `volume` |  | Sum of the volumes the particles carry (m^3). |

### WaveParticles.amplitude_for_volume

```python
amplitude_for_volume(volume: float) -> float
```

The amplitude of a particle that carries this volume of water.

### WaveParticles.clear

```python
clear() -> None
```

### WaveParticles.cull

```python
cull(x: float, y: float, radius: float) -> int
```

Remove the particles farther than radius from (x, y); returns how many.

### WaveParticles.displacement

```python
displacement(points: object) -> object
```

Horizontal displacement of the surface (the longitudinal part of the waves) at rows of (x, y), as rows of (dx, dy).

### WaveParticles.emit

```python
emit(x: float, y: float, direction: float, amplitude: float, speed: float, spacing: float, dispersion: float = 0.0) -> None
```

One particle moving along `direction` (radians from +x). spacing &lt;= radius / 2; dispersion is the angle between neighbours (radians).

### WaveParticles.emit_faces

```python
emit_faces(faces: object, velocity: object, dt: float, speed: float, spread: float = 0.5) -> float
```

Waves from the faces of a hull moving through the water: faces are rows of (x, y, nx, ny, area under water, width), velocity the rows of face velocity relative to the water. Each face displaces V = area (U . N) dt and emits one particle carrying V. Returns the sum of |V|.

### WaveParticles.emit_front

```python
emit_front(x: float, y: float, direction: float, width: float, amplitude: float, speed: float, spacing: float) -> None
```

A straight front `width` long centred on (x, y), moving along `direction`.

### WaveParticles.emit_hull

```python
emit_hull(faces: object, velocity: object, dt: float, speed: float) -> float
```

Like emit_faces for a closed hull whose faces are listed in order round the outline, counter-clockwise: the dispersion angle of each face's particle is taken from the turn between its normal and its neighbours' (zero on a straight or concave stretch).

### WaveParticles.emit_ripple

```python
emit_ripple(x: float, y: float, amplitude: float, speed: float, n: int = 64) -> None
```

A ring of n particles moving outwards from (x, y).

### WaveParticles.height

```python
height(points: object) -> object
```

Surface height at rows of (x, y).

### WaveParticles.step

```python
step(dt: float) -> None
```

Advance by dt (exact: the result does not depend on how the time is split).

### WaveParticles.volume_of_amplitude

```python
volume_of_amplitude(amplitude: float) -> float
```

## Weather

```python
Weather(kind: str = 'rain', rate: float = 10.0, visibility: float = 100.0, max_range: float = 100.0, beam_start: float = 0.01, beam_width: float = 0.003, reference: float = 0.9, blind: float = 0.9, reflects: float | None = None, noise: float = 0.0, pulse: float = 1.5, seed: int = 0, threads: int = 0) -> None
```

What rain, snow or fog does to a laser scanner: a drop close by can answer louder than the wall behind it, and the air swallows light, so that far or dark
things vanish. kind: 'rain', 'snow' (rate: mm of water per hour) or 'fog' (visibility: m). The beam leaves beam_start wide (m) and opens by beam_width (rad);
in clear air a surface that reflects `reference` is seen to max_range. noise: sd of the range (m) at the limit of what is seen, less for stronger echoes.

**Attributes**

| name | type | description |
|---|---|---|
| `extinction` |  | 1/m: light falls to exp(-extinction \* way). |
| `seen_to` |  | m: the range at which a surface that reflects `reference` is still seen. |
| `visibility` |  | m: how far one sees with the eye. |

### Weather.points

```python
points(points: object, reflectance: object | None = None) -> tuple
```

The same for a scan of points (rows of x, y, z from the scanner): (points, reflectance, fate, rows); rows: which points of the scan they were.

### Weather.ranges

```python
ranges(ranges: object, reflectance: object | None = None) -> tuple
```

Ranges in m (NaN or inf: nothing there) and how much light comes back from what is there (0 to 1, default 0.3) -> (ranges, reflectance, fate) as the scanner reports
them; fate: 0 the thing itself, 1 a drop, flake or the fog, 2 lost (range NaN). Every call is other weather.

### Weather.reset

```python
reset(seed: int = 0) -> None
```

## airy_omega

```python
airy_omega(k: object, depth: float, gravity: float = 9.81) -> object
```

The Airy dispersion relation omega = sqrt(g k tanh(k depth)) at wavenumbers k (rad/m).

## airy_phase_speed

```python
airy_phase_speed(wavelength: float, depth: float, gravity: float = 9.81) -> float
```

Phase speed of waves of this wavelength (m/s).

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

## crest_exceedance

```python
crest_exceedance(xi: object, mu: float = 0.0, excess_kurtosis: float = 0.0, law: str = 'tayfun_fedele') -> object
```

Probability that a wave crest exceeds xi \* Hs (Hs = 4 sigma): 'rayleigh' exp(-8 xi^2); 'tayfun' (second order, steepness mu = skewness / 3); 'tayfun_fedele' (third order, with the excess kurtosis; Lambda = 8 kurtosis / 3). Fedele, Lugni and Chawla 2017, Eqs. 17 to 19.

## crest_threshold

```python
crest_threshold(p: object, mu: float = 0.0, excess_kurtosis: float = 0.0, law: str = 'tayfun_fedele') -> object
```

The crest height, in units of Hs, that is exceeded with probability p (the inverse of crest_exceedance).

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

## dryden_scales

```python
dryden_scales(height: float, w20: float = 5.0, high_sigma: float = 1.5) -> dict
```

The Dryden turbulence scale lengths and intensities (u, v, w) at a height (m) for the wind at 6 m w20 (m/s) and the intensity above 609.6 m.

## emerged_area

```python
emerged_area(delta: object) -> object
```

Share of the sphere's side view above the water (Eq. 4).

## emerged_height

```python
emerged_height(delta: object) -> object
```

Height of the part of a floating sphere above the water, in radii (0 to 2), for the buoyancy ratio delta = (density of water) / (density of the item) >= 1 (Olascoaga et al. 2020, Eqs. 2-3).

## encounter_frequency

```python
encounter_frequency(omega: object, speed: float, heading: float, gravity: float = 9.81, depth: float = 1e+300) -> object
```

Frequency (rad/s) at which a ship at `speed` meets waves of frequency omega: omega - k U cos(heading), heading the angle between the ship's course and the direction the waves travel (0: from astern, pi: head seas).

## encounter_to_wave_spectrum

```python
encounter_to_wave_spectrum(omega: object, density: object, speed: float, heading: float, omega_wave: object, gravity: float = 9.81) -> tuple
```

A spectrum in the encounter frequency to the wave frequency on the grid omega_wave (deep water). heading: the angle between the ship's course and the direction the waves travel (pi: head seas, pi/2: abeam); following seas are refused.

## estimate_normals

```python
estimate_normals(points: object, queries: object | None = None, radius: float = 0.5, max_neighbors: int = 30, viewpoint: object | None = None, threads: int = 0) -> object
```

Surface normals at the queries (default: the points) by a plane fit of the points within `radius` (the nearest max_neighbors if more). NaN where fewer than 3 are in range. With a viewpoint the normals face it.

## exponential_integral_e1

```python
exponential_integral_e1(z: complex) -> complex
```

E1(z) for complex z with Re z >= 0.

## fft2

```python
fft2(a: object, inverse: bool = False, threads: int = 0) -> object
```

2D discrete Fourier transform of a square complex array whose side is a power of two (forward: exp(-i...), inverse: exp(+i...), neither divides by n^2).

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

## green_deep_water

```python
green_deep_water(x: float, y: float, xi: float, eta: float, nu: float) -> tuple
```

The free-surface Green function of a pulsating line source in deep water (e^{-i w t}, nu = w^2 / g) and its x and y derivatives: (G, Gx, Gy).

## heave_section

```python
heave_section(half_breadth: object, depth: object, omega: float, gravity: float = 9.81, density: float = 1025.0, panels_per_side: int = 12) -> dict
```

Heave added mass and damping per unit length of one cross-section (deep water, panel method with the free-surface Green function), the wave amplitude it radiates per unit velocity, and the Haskind heave force in a head sea. half_breadth at depth (increasing from -draft to 0).

## height_exceedance_rayleigh

```python
height_exceedance_rayleigh(xi: object) -> object
```

Rayleigh probability that a wave height (crest to trough) exceeds xi \* Hs: exp(-2 xi^2).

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

## isa

```python
isa(height: object, delta_t: float = 0.0) -> dict
```

The International Standard Atmosphere at a height (m, -500 to 20000; scalar or array): a dict of temperature (K), pressure (Pa), density (kg/m^3), sound_speed (m/s) and viscosity (Pa s). delta_t shifts the temperature (a hot day: +15 K); the pressure stays that of the standard day.

## jonswap

```python
jonswap(omega: object, wind_speed: float, fetch: float, gravity: float = 9.81, limit_fetch: bool = True, depth: float = inf) -> object
```

The JONSWAP spectrum S(omega) (m^2 s) at angular frequencies omega (rad/s) for a wind and a fetch; with a finite depth, times the TMA depth factor (Bouws et al. 1985).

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

## log_wind

```python
log_wind(z: object, speed_ref: float, z_ref: float = 10.0, z0: float = 0.03) -> object
```

Wind speed at heights z (m) from the speed at z_ref over ground of roughness length z0 (0.0002 water, 0.03 open grass, 0.3 suburbs): speed_ref ln(z/z0) / ln(z_ref/z0).

## m3c2

```python
m3c2(points1: object, points2: object, core: object, normal_scale: float = 0.5, proj_scale: float = 0.25, max_depth: float = 1.0, registration_error: float = 0.0, viewpoint: object | None = None, sigma_rand: Sequence[float] = [0.005, 0.005], sigma_sys: Sequence[float] = [0.0, 0.0], min_points: int = 4, normal_max: int = 400, stat: str = 'mean', normals: object | None = None, threads: int = 0) -> fosvirta.sim.M3C2Result
```

M3C2 distances from scan points1 to scan points2 at the core points (Lague, Brodu & Leroux 2013). At each core point a normal is fitted on scan 1 within normal_scale / 2; the points of each scan inside a cylinder of diameter proj_scale and half-length max_depth along it give a mean (or median) position along the normal; the distance is their difference. Levels of detection (95%) are classic and EP-style (Winiwarter et al. 2021). Give the sensor's `viewpoint` so that all normals face it (the sign of the distances), or `normals` of your own.

## mackenzie_sound_speed

```python
mackenzie_sound_speed(temperature: object, salinity: object = 35.0, depth: object = 0.0) -> object
```

Speed of sound in sea water (m/s) by Mackenzie's nine-term equation (J. Acoust. Soc. Am. 70, 1981): temperature in C, salinity in ppt, depth in m (arrays broadcast).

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

## munk_sound_speed

```python
munk_sound_speed(depth: object, c1: float = 1500.0, z1: float = 1300.0, scale: float = 1300.0, epsilon: float = 0.00737) -> object
```

Munk's canonical deep-ocean sound speed profile (J. Acoust. Soc. Am. 55, 1974): minimum c1 at depth z1.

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

## parametric_growth_rate

```python
parametric_growth_rate(natural_frequency: float, damping_ratio: float, h0: float, drive_frequency: float, steps_per_period: int = 4000) -> float
```

Growth rate (1/s, negative: decays) of the linear roll with h = h0 cos(W t): the largest Floquet exponent. Near W = 2 w0 it is about (w0 / 4)(h0 - 4 zeta).

## path_valid

```python
path_valid(world: object, path: object, lo: object, hi: object, radius: float = 0.0, cell: float = 1.0, origin: object | None = None, resolution: float = 0.0) -> bool
```

Whether a whole path is collision-free for a robot of `radius`.

## plan_fleet

```python
plan_fleet(grid: fosvirta.sim.Grid, starts: object, goals: object, most: int = 200000, rounds: int = 10, seed: int = 0, threads: int = 0) -> dict
```

Ways for many robots on one Grid that never run into each other: at every step each goes to one of the four neighbouring cells or stays; two never share a cell and never swap places.
Returns a dict: found, cells ((steps + 1, robots, 2): x, y), steps, cost (the steps until each rests at its goal, summed), least (the same if each were alone: no plan costs less),
impossible (not found because there is no way at all). most: arrangements the search looks at before it gives up. rounds: how often the ways are made shorter afterwards, at most.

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

## points_along

```python
points_along(path: object, step: float) -> object
```

Points `step` apart along the path through these corners (rows of (x, y)), its first and last one too.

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

## roll_rao

```python
roll_rao(omega: object, natural_frequency: float, damping_ratio: float) -> object
```

Amplitude of the roll per unit of wave moment (as a static heel angle) at frequency omega, linear.

## rooms

```python
rooms(width: int, height: int, max_rooms: int = 10, min_size: int = 3, max_size: int = 8, seed: int = 0, corridor: int = 1) -> fosvirta.sim.Grid
```

Up to max_rooms non-overlapping rooms joined by corridors `corridor` cells wide (all reachable), carved out of solid rock. A robot of radius r passes when corridor > 2 r.

## sea_state

```python
sea_state(wind_speed: float, fetch: float, gravity: float = 9.81, limit_fetch: bool = True, depth: float = inf) -> dict
```

JONSWAP parameters of a wind sea: wind_speed (m/s at 10 m) and fetch (m, capped where the sea is fully grown) give alpha, gamma, peak_omega (rad/s), hs (significant height of the growth law g Hs/U^2 = 0.0016 sqrt(g F/U^2)), peak_period and peak_wavelength.

## sea_state_from_spectrum

```python
sea_state_from_spectrum(omega: object, density: object, omega_lo: float = 0.0, omega_hi: float = 0.0) -> dict
```

Moments, Hs = 4 sqrt(m0), the peak period, T1 = 2 pi m0 / m1 and Tz = 2 pi sqrt(m0 / m2) of a spectrum (over omega_lo to omega_hi; hi 0: all).

## search_pattern

```python
search_pattern(name: str, spacing: float, radius: float, heading: float = 0.0, step: float | None = None, centre: object | None = None) -> object
```

Where to look for something lost near a point (the datum: centre, or the origin), as rows of (x, y) in order. name: 'rings' (the datum, then rings of looks `spacing` apart), 'square' (the expanding square: legs of 1, 1, 2, 2, 3, 3 ... spacings), 'sector' (three crossings of the circle through the datum, then three more between them), 'sweep' (parallel tracks over a square of 2 radius) or 'spiral'. heading: of the first leg, radians. step: looks this far apart along the path instead. With a probability map, SearchMap.plan_looks finds the target sooner than any of these; SearchMap.try_looks compares them.

## shear_left

```python
shear_left(depth: object, shear_depth: object | None = None, shear_left: object | None = None) -> object
```

Share of the wind-driven surface drift that is left at a depth (m): 1 at the surface, log-linear between the table's points (default, from Laxague et al. 2018: 2/3 at 5 cm, 1/3 at 1 m, 1/6 at 2 m).

## shear_mean

```python
shear_mean(draft: object, shear_depth: object | None = None, shear_left: object | None = None) -> object
```

Mean of shear_left from the surface down to the draft of an item (m): the share of the surface drift its water carries.

## shortcut_path

```python
shortcut_path(world: object, path: object, lo: object, hi: object, radius: float = 0.0, iterations: int = 200, seed: int = 0, cell: float = 1.0, origin: object | None = None, resolution: float = 0.0) -> object
```

Shortcut a path: join random pairs of its points directly when the edge is free. Returns the shorter path.

## simulate_roll

```python
simulate_roll(t: object, h: object | None = None, moment: object | None = None, natural_frequency: float = 1.0, damping_ratio: float = 0.05, quadratic_damping: float = 0.0, vanishing_angle: float = 0.0, angle0: float = 0.0, rate0: float = 0.0, substeps: int = 1) -> dict
```

Roll angle and rate over the times t: phi'' + 2 zeta w0 phi' + c2 |phi'| phi' + w0^2 (1 + h(t)) g(phi) = w0^2 moment(t), h the relative change of the restoring arm with the waves (parametric roll), g(phi) = phi or, with a vanishing angle, phi - phi^3 / phi_v^2.

## soil

```python
soil(name: str) -> dict
```

What the ground is like: 'sand', 'loam', 'snow' or 'moon', as a dict to change and hand to SoftWheel. n, kc, kphi: the pressure p = (kc / width + kphi)
depth\*\*n that carries a load (Bekker); cohesion (Pa), friction (rad) and shear (m): how hard it can be pushed, and how far it moves until then;
dig: a slipping wheel digs itself in, n grows by dig times the slip.

## stokes_drift

```python
stokes_drift(depth: object, wind_speed: float, fetch: float, omega_lo: float = 0.0, omega_hi: float = 0.0, gravity: float = 9.81, limit_fetch: bool = True) -> object
```

Stokes drift speed (m/s, along the wind) at depths (m below the surface) under the JONSWAP sea of a wind and fetch: (2/g) int w^3 S(w) exp(-2 k z) dw over omega_lo..omega_hi (0: half the peak, and a 6 cm wave).

## sweep_pattern

```python
sweep_pattern(spacing: float, length: float, width: float, heading: float = 0.0) -> object
```

Parallel tracks, at most `spacing` apart, over a rectangle round the origin: the ends of the tracks, as rows of (x, y). length: along the tracks.

## thorp_absorption

```python
thorp_absorption(frequency_khz: object) -> object
```

Absorption of sound in sea water, dB per km, by Thorp's formula (frequency in kHz).

## tidal_flow

```python
tidal_flow(water: object, depth: object, cell: float, reference_speed: float = 1.0, tolerance: float = 1e-11, max_iterations: int = 20000) -> dict
```

Tidal current through a water map as potential flow, div(h grad p) = 0 with no flow through land, pushed from the west edge (column 0) to the east edge. water: 2D array (rows y, columns x; non-zero is water), depth in metres, cell the side of a cell. Returns ux, uy (cell centres, m/s; 0 on land, scaled so the mean speed through the smallest cross-section is reference_speed, positive east for the tide running east: multiply by your tide), flow and area per cross-section, iterations, residual.

## tma_factor

```python
tma_factor(omega: object, depth: float, gravity: float = 9.81, exact: bool = False) -> object
```

The TMA depth factor Phi (Kitaigorodskii et al. 1975): the approximation omega_h^2/2 below omega_h = 1, 1 - (2 - omega_h)^2/2 up to 2 and 1 beyond (Thompson and Vincent 1983; within about 4% of the exact one), with omega_h = omega sqrt(depth/g); exact=True gives the exact [k^-3 dk/dw]\(depth) / [k^-3 dk/dw]\(deep). Shallow water removes energy from the long waves.

## trace_rays

```python
trace_rays(profile: fosvirta.sim.SoundSpeedProfile, angles: object, source_depth: float = 100.0, max_range: float = 10000.0, bottom_depth: float = 5000.0, step: float = 2.0) -> list
```

Rays from a point source: for each launch angle (radians below the horizontal) a dict of the path (range, depth, angle, time, arc), reflected off the surface and the flat bottom.

## track_regions

```python
track_regions(points1: object, points2: object, centres: object, radius: float = 0.5, search_factor: float = 1.6, max_distance: float = 0.15, robust_k: float = 0.05, normal_radius: float = 0.15, max_iter: int = 80, min_points: int = 30, threads: int = 0) -> list
```

Rigid motion of the rock around each centre between two scans: ICP of the patch of points1 within `radius` onto the patch of points2 within radius x search_factor. A dict per centre (translation of the patch centroid, distance, rotation_deg, fitness, T), None where a patch has fewer than min_points.

## transmission_loss

```python
transmission_loss(profile: fosvirta.sim.SoundSpeedProfile, angles: object, ranges: object, depths: object, source_depth: float = 100.0, bottom_depth: float = 5000.0, frequency_khz: float = 0.0, step: float = 2.0, min_width: float = 0.5) -> object
```

Transmission loss (dB re 1 m) on a (range, depth) grid from a fan of rays by the geometric ray tubes (incoherent), plus Thorp absorption at the frequency; inf where no ray arrives. angles must increase and be dense enough that neighbouring rays are close at the longest range.

## travel_time

```python
travel_time(a: object, b: object, speed: float, drift: object | None = None) -> float
```

The time to get from a to a point that is at b now and moves with `drift`, at this speed over ground; inf: never.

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

## wave_spectrum_from_response

```python
wave_spectrum_from_response(omega: object, density: object, rao: object | None = None, rao_floor: float = 0.05) -> tuple
```

The wave spectrum, as the vessel meets it, from a response spectrum: density / rao^2 (rao: amplitude per unit wave amplitude at each omega; where it is below rao_floor of its maximum the wave density is set to 0).

## wave_statistics

```python
wave_statistics(eta: object, dt: float = 1.0) -> dict
```

Statistics of an elevation record: skewness, excess kurtosis, Tayfun steepness mu = skewness / 3, Hs = 4 sigma and the mean of the highest third, and for every wave between zero up-crossings its crest (maximum, above the mean) and height (crest minus trough).

## wavenumber

```python
wavenumber(omega: object, depth: float = inf, gravity: float = 9.81, surface_tension: float = 0.074, density: float = 1025.0) -> object
```

Wavenumber k (rad/m) of angular frequency omega from w^2 = (g k + sigma/rho k^3) tanh(k depth); depth defaults to deep water.

## welch_psd

```python
welch_psd(x: object, dt: float, segment: int = 1024, overlap: float = 0.5) -> tuple
```

Welch power spectral density of a record sampled every dt seconds: (omega in rad/s, density per rad/s), one-sided, so that its integral is the variance. Overlapping Hann-windowed segments (a power of two long) with their means removed.

## wind_share

```python
wind_share(delta: object, viscosity_ratio: float = 0.018) -> object
```

The wind's share alpha in the drift (1 - alpha) v_water + alpha v_wind of an item with buoyancy ratio delta (Eq. 11 with equal projected length factors; viscosity_ratio = air / water).
