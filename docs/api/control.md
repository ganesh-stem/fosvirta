# fosvirta.control

Control and planning: MPPI (with CEM, DIAL and other options, on the CPU or a GPU), iLQR and DDP, constrained NMPC, feedback trackers (LQR, pure pursuit, Stanley, SE(3)), a QP solver and control-barrier-function safety filters, plus PID controllers and an attitude filter.

```python
from fosvirta import control
```

| name | summary |
|---|---|
| [`ComplementaryFilter`](#complementaryfilter) | Roll and pitch (radians) from gyro rates and an accelerometer: alpha of the gyro-integrated angle plus 1 - alpha of the accelerometer's (smooth like the... |
| [`ILQR`](#ilqr) | Iterative LQR / DDP trajectory optimisation (Tassa et al.): smooth, locally optimal plans and feedback gains for the same models as MPPI ('unicycle',... |
| [`MPPI`](#mppi) | Model predictive path integral control for many agents at once. |
| [`NMPC`](#nmpc) | Nonlinear MPC with hard constraints: iLQR inside an augmented Lagrangian (ALTRO). |
| [`PID`](#pid) | PID(kp, ki, kd, out_min, out_max, i_limit, d_filter, channels): update(setpoint, measurement, dt) -> output (a float for one channel and scalar inputs, else... |
| [`cbf_discs`](#cbf_discs) | The barrier constraints (G, g) that keep agents (discs / spheres) clear of each other and of moving obstacles (rows of position, velocity, radius): model... |
| [`cbf_filter`](#cbf_filter) | Safety filter for many agents: u = argmin (u - u_ref)^T W (u - u_ref) s.t. |
| [`cbf_safe`](#cbf_safe) | cbf_yield_right + cbf_discs + cbf_filter in one call: the safe commands (n, d) closest to u_ref for agents that must keep clear of each other and of obstacles. |
| [`cbf_yield_right`](#cbf_yield_right) | Breaks the symmetry of face-to-face encounters, which a safety filter alone cannot: every agent whose command points at another agent or an obstacle it... |
| [`linearize`](#linearize) | (A, B) of a built-in model's step over dt at (x, u), by central differences: feed them to lqr(). |
| [`lqr`](#lqr) | The infinite-horizon discrete LQR: (K, P) with u = -K x for x+ = A x + B u and cost sum x^T Q x + u^T R u. |
| [`pure_pursuit`](#pure_pursuit) | Steering angles for vehicles (poses at the rear axle) following a polyline: pure pursuit with look-ahead clamp(k v, min, max). |
| [`se3_control`](#se3_control) | Geometric SE(3) tracking for multirotors (Lee et al. |
| [`solve_qp`](#solve_qp) | Minimise 1/2 x^T P x + q^T x subject to l &lt;= A x &lt;= u (ADMM as OSQP: adaptive rho, infeasibility certificates). |
| [`stanley`](#stanley) | Steering angles for vehicles (poses at the front axle) following a polyline: Stanley, heading error + atan(k e / (k_soft + v)). |

## ComplementaryFilter

```python
ComplementaryFilter(alpha: float = 0.98, channels: int = 1) -> None
```

Roll and pitch (radians) from gyro rates and an accelerometer: alpha of the gyro-integrated angle plus 1 - alpha of the accelerometer's (smooth like the gyro, no drift like the accelerometer).

**Attributes**

| name | type | description |
|---|---|---|
| `pitch` | `object` | Current pitch estimate (radians). |
| `roll` | `object` | Current roll estimate (radians). |

### ComplementaryFilter.reset

```python
reset() -> None
```

### ComplementaryFilter.update

```python
update(gyro: object, accel: object, dt: float) -> object
```

One step: returns (roll, pitch).

## ILQR

```python
ILQR(model: object = 'unicycle', horizon: int = 50, dt: float = 0.1, u_min: object | None = None, u_max: object | None = None, u_init: object | None = None, max_iterations: int = 50, tolerance: float = 1e-06, ddp: bool = False, Q: object | None = None, R: object | None = None, Qf: object | None = None, obstacle: float = 0.0, margin: float = 0.5, radius: float = 0.5, tau: float = 2.0, current: object | None = None, wheelbase: float = 2.7, dims: int = 2, drag: float = 0.0, state_dim: int = 0, control_dim: int = 0, pos_dims: int = 2, min_turn_radius: float = 0.0, turn_speed_floor: float = 0.0) -> None
```

Iterative LQR / DDP trajectory optimisation (Tassa et al.): smooth, locally optimal plans and feedback gains for the same models as MPPI ('unicycle', 'boat', 'bicycle', 'point_mass' or a step function). The model's derivatives are finite differences in one batched call per iteration; control limits are honoured exactly (a box QP per step); ddp=True adds second derivatives. Cost: (x - x_ref)^T Q (x - x_ref) + (u - u_ref)^T R (u - u_ref) per step, Qf at the end, plus obstacle hinges obstacle \* max(0, margin - gap)^2 for moving discs / spheres. solve(x0) returns a dict: X, U, K (u = U + K (x - X)), cost, iterations, converged; plan(x0) solves, shifts the plan for the next call and returns the first control (receding horizon).

**Attributes**

| name | type | description |
|---|---|---|
| `controls` | `object` |  |
| `cost` |  | Your own running cost f(t, x, u) -> one value per row (t in seconds, x and u: rows of states and controls), added at every step to the quadratic cost; need not be smooth (derivatives are finite differences, in one call per step). None: off. |

### ILQR.plan

```python
plan(x0: object) -> object
```

Receding horizon: solve, shift the plan a step, return the first control.

### ILQR.reset

```python
reset() -> None
```

### ILQR.set_control_reference

```python
set_control_reference(u: object) -> None
```

### ILQR.set_goal

```python
set_goal(goal: object) -> None
```

A goal state for every step.

### ILQR.set_limits

```python
set_limits(u_min: object | None = None, u_max: object | None = None) -> None
```

New control limits (one value or one per control; None keeps that side), e.g. a turn-rate limit that follows the speed. The plan is kept.

### ILQR.set_model_params

```python
set_model_params(tau: object | None = None, current: object | None = None, wheelbase: object | None = None, drag: object | None = None, min_turn_radius: object | None = None, turn_speed_floor: object | None = None) -> None
```

Change parameters of a built-in model (boat: tau, current; bicycle: wheelbase; point_mass: drag; unicycle and boat: min_turn_radius, turn_speed_floor) without losing the plan: the warm start survives a new water current.

### ILQR.set_obstacles

```python
set_obstacles(rows: object) -> None
```

### ILQR.set_reference

```python
set_reference(X: object) -> None
```

A reference trajectory (horizon + 1, state_dim), e.g. from a planner.

### ILQR.solve

```python
solve(x0: object, U0: object | None = None) -> dict
```

Optimise from x0 (warm-started from the last plan, or U0).

## MPPI

```python
MPPI(model: object = 'unicycle', n_agents: int = 1, horizon: int = 20, dt: float = 0.1, samples: int = 256, sigma: object | None = None, u_min: object | None = None, u_max: object | None = None, u_init: object | None = None, temperature: float = 0.0, temperature_quantile: float = 0.05, noise_memory: float = 0.0, keep_nominal: bool = True, keep: int = 0, seed: int = 0, threads: int = 0, tau: float = 2.0, current: object | None = None, wheelbase: float = 2.7, dims: int = 2, drag: float = 0.0, state_dim: int = 0, control_dim: int = 0, pos_dims: int = 2, sampling: str = 'ar1', noise_exponent: object | None = None, support_points: int = 0, explore_fraction: float = 0.0, control_cost: float = 0.0, weighting: str = 'exponential', ess_target: float = 0.1, elite_fraction: float = 0.1, tsallis_r: float = 2.0, average_clamped: bool = False, iterations: int = 1, first_iterations: int = 0, anneal_iterations: float = 1.0, anneal_horizon: float = 1.0, adapt_sigma: bool = False, sigma_smoothing: float = 0.0, sigma_floor: float = 0.05, device: str = 'cpu', gpu_float: bool = True, min_turn_radius: float = 0.0, turn_speed_floor: float = 0.0, gpu_cost: str = '', gpu_step: str = '') -> None
```

Model predictive path integral control for many agents at once. Every plan(states): for each agent, `samples` noisy control sequences around its plan (`horizon` steps of `dt` s) are rolled through the vehicle model and scored; the plan moves to their mean weighted by exp(-cost / temperature). Returns the first control of each plan; shift() moves the plans on a step (act() does both).

model: 'unicycle' (state x, y, heading; controls speed, turn rate), 'boat' (state x, y, heading, speed; controls speed command, turn rate; tau, current), 'bicycle' (a car: state x, y, heading, speed; controls acceleration, steering angle; wheelbase), 'point_mass' (a drone: state position, velocity; controls acceleration per axis; dims 2 or 3, drag), or your own step(x, u, dt) -> next x for all rows at once (numpy, rows x state_dim; give state_dim, control_dim, pos_dims). unicycle and boat take min_turn_radius: the turn rate is then limited to max(speed, turn_speed_floor) / min_turn_radius (0: no limit), so plans turn no tighter than the vehicle can.

Costs: set_costs(goal, goal_terminal, speed, speed_target, control, smooth, radius, wall, wall_margin, obstacle, obstacle_margin, collision) with set_goals, set_map (walls of a fosvirta.sim.Grid) and set_obstacles (moving discs), plus your own: cost = f(t, x, u) -> one value per row (row r belongs to agent r // samples). temperature 0: adaptive (the temperature_quantile of cost - min). Same seed, same plans on any number of threads.

Sampling: sampling='ar1' (noise_memory), 'colored' (power spectrum 1/f^noise_exponent per control, Vlahov et al. 2024) or 'rate' (white noise on the rate, integrated: smooth, as Smooth MPPI); support_points > 0 draws the noise at that many points of the horizon, linear in between (as Kernelized MPPI); explore_fraction of the samples are drawn around zero (recovery after disturbances). control_cost: Williams' importance term gamma \* sum u^T Sigma^-1 eps. Weighting: 'exponential' (temperature or its quantile), 'ess' (temperature giving an effective sample size of ess_target: a share of the samples below 1, a number of samples from 1 up, e.g. 20 however many are drawn), 'tsallis' ((1 - s/gamma)_+^(1/(r-1)), gamma the elite_fraction quantile; Wang et al. 2021). average_clamped=True: average the sequences as the vehicle gets them (clamped); the default averages the unclamped ones, as Williams et al., because clamping first biases the plan away from a limit (it cannot settle at a speed of 0).

Several updates per call: iterations (first_iterations for the first call). CEM: weighting='cem' (the elite_fraction best, equally weighted) with iterations > 1 and adapt_sigma (refit the spread per step to the elites; sigma_smoothing, sigma_floor). DIAL-MPC: iterations > 1 with anneal_iterations (spread times this per iteration, e.g. 0.5) and anneal_horizon (times this^(horizon-1-h): narrower near the start, e.g. 0.9). Biased-MPPI: plan(states, candidates=...) tries other controllers' sequences for this call, m per agent.

device='gpu': rollouts and weighted means on the NVIDIA GPU (no CUDA toolkit needed) for the built-in models and costs, with the same noise as the CPU. Your own cost and model run there too, as CUDA code: gpu_cost is the body of double fv_cost(double t, const double\* x, const double\* u, const double\* p, int a) (the cost of one step, added to the built-in ones, like cost) and gpu_step the body of void fv_step(double\* x, const double\* u, double dt, const double\* p, int a) (advance the state x one step; model='custom' with state_dim and control_dim, or beside a Python step function that the CPU uses); p holds set_gpu_params(values), a is the agent. They are compiled into the kernel when first used (errors show the compiler's message with the line of your code). On the CPU they are not used.  gpu_float=True (default): single precision, fast; False: double, the CPU's plans to rounding.

**Attributes**

| name | type | description |
|---|---|---|
| `best_costs` |  | The cheapest sample's cost per agent in the last plan(). |
| `candidate_weights` |  | Per agent: the share (0..1) of the total weight that the offered sequences (the plan itself, candidates) got in the last update. Near 0 although a candidate is good: the weighting drowns it (many samples with a wide temperature); use weighting='ess' or a smaller temperature_quantile. |
| `control_dim` | `int` |  |
| `cost` |  | An extra cost f(t, x, u) -> one value per row, added every step (None: no extra cost). |
| `costs` | `dict` |  |
| `gpu_params` | `object` |  |
| `n_agents` | `int` |  |
| `path_costs` |  | The costs of those samples. |
| `paths` |  | With keep > 0: the states along the first `keep` samples of the last plan() (n_agents, keep, horizon + 1, state_dim). |
| `plans` |  | The current plans (n_agents, horizon, control_dim). |
| `state_dim` | `int` |  |

### MPPI.act

```python
act(states: object, candidates: object | None = None) -> object
```

plan(states, candidates=candidates), then shift(): the controls to apply now.

### MPPI.clear_map

```python
clear_map() -> None
```

### MPPI.plan

```python
plan(states: object, noise: object | None = None, candidates: object | None = None) -> object
```

One update of every plan from the agents' states (n_agents x state_dim). Returns the first controls (control_dim,) for one agent, else (n_agents, control_dim). noise: optional (n_agents, samples, horizon, control_dim) instead of the random noise. candidates: optional (n_agents, m, horizon, control_dim) sequences from other controllers tried in this call (Biased-MPPI).

### MPPI.reset

```python
reset() -> None
```

Back to the first plan (u_init).

### MPPI.set_candidates

```python
set_candidates(seqs: object) -> None
```

Fixed control sequences (m, horizon, control_dim) tried in every call besides the random samples.

### MPPI.set_costs

```python
set_costs(**costs) -> None
```

Weights of the built-in costs (0 turns one off): goal and goal_terminal (per unit of distance to the goal; goal_along_path=True with a map measures it along the shortest path around the walls), speed with speed_target (two-sided: both too fast and too slow cost), speed_over with speed_max (a speed LIMIT: only going over costs, squared), control (per control, on u^2), smooth (change between steps), radius of the vehicle, wall and wall_margin, obstacle and obstacle_margin (squared intrusion into the margin), collision (per step in contact).

### MPPI.set_goals

```python
set_goals(goals: object, velocities: object | None = None) -> None
```

Each agent's goal position (n_agents x pos_dims) and optionally its velocity.

### MPPI.set_gpu_params

```python
set_gpu_params(values: object | None = None) -> None
```

The numbers your CUDA code (gpu_cost, gpu_step) reads as p[0], p[1], ...: a wind vector, a limit, one value per agent (index with a). They can change between calls without recompiling.

### MPPI.set_limits

```python
set_limits(u_min: object | None = None, u_max: object | None = None) -> None
```

New control limits (one value or one per control; None keeps that side), e.g. a turn-rate limit that follows the speed. The plan is kept.

### MPPI.set_map

```python
set_map(grid: fosvirta.sim.Grid, cell: float = 1.0, origin: object | None = None) -> None
```

Walls from an occupancy grid (cell: its size in world units; origin: the world position of its corner). Outside the grid counts as wall.

### MPPI.set_model_params

```python
set_model_params(tau: object | None = None, current: object | None = None, wheelbase: object | None = None, drag: object | None = None, min_turn_radius: object | None = None, turn_speed_floor: object | None = None) -> None
```

Change parameters of a built-in model (boat: tau, current; bicycle: wheelbase; point_mass: drag; unicycle and boat: min_turn_radius, turn_speed_floor) without losing the plan: the warm start survives a new water current.

### MPPI.set_obstacles

```python
set_obstacles(rows: object) -> None
```

Moving disc obstacles shared by all agents: rows of (position, velocity, radius).

### MPPI.shift

```python
shift(steps: int = 1) -> None
```

Move every plan on by `steps` (the last control repeats).

## NMPC

```python
NMPC(model: object = 'unicycle', horizon: int = 50, dt: float = 0.1, u_min: object | None = None, u_max: object | None = None, u_init: object | None = None, max_iterations: int = 50, Q: object | None = None, R: object | None = None, Qf: object | None = None, radius: float = 0.5, x_min: object | None = None, x_max: object | None = None, obstacle_margin: float = 0.0, terminal_dims: Sequence[int] = [], tolerance: float = 0.0001, outer_iterations: int = 20, restarts: bool = True, detour_clearance: float = 0.5, tau: float = 2.0, current: object | None = None, wheelbase: float = 2.7, dims: int = 2, drag: float = 0.0, state_dim: int = 0, control_dim: int = 0, pos_dims: int = 2, min_turn_radius: float = 0.0, turn_speed_floor: float = 0.0) -> None
```

Nonlinear MPC with hard constraints: iLQR inside an augmented Lagrangian (ALTRO). Besides the control limits: state bounds x_min &lt;= x &lt;= x_max at every step, keep-out zones around moving obstacles (set_obstacles; hard, with obstacle_margin), and terminal_dims that must end exactly at the goal. Same models and costs as ILQR. solve(x0) returns ILQR's dict plus max_violation and outer_iterations; plan(x0) is receding horizon (warm starts the plan and the multipliers). A local solve can stall in front of an obstacle when start, obstacle and goal are in a line: with restarts=True (default) a stalled solve is repeated from routes that go round the worst-violated obstacle on each side (2D: left and right; 3D: four), keeping the best; solve()['detour'] says which route won (0: the plain solve).

**Attributes**

| name | type | description |
|---|---|---|
| `cost` |  | Your own running cost f(t, x, u) -> one value per row (t in seconds, x and u: rows of states and controls), added at every step to the quadratic cost; need not be smooth (derivatives are finite differences, in one call per step). None: off. |

### NMPC.plan

```python
plan(x0: object) -> object
```

### NMPC.reset

```python
reset() -> None
```

### NMPC.set_goal

```python
set_goal(goal: object) -> None
```

### NMPC.set_limits

```python
set_limits(u_min: object | None = None, u_max: object | None = None) -> None
```

New control limits (one value or one per control; None keeps that side), e.g. a turn-rate limit that follows the speed. The plan is kept.

### NMPC.set_model_params

```python
set_model_params(tau: object | None = None, current: object | None = None, wheelbase: object | None = None, drag: object | None = None, min_turn_radius: object | None = None, turn_speed_floor: object | None = None) -> None
```

Change parameters of a built-in model (boat: tau, current; bicycle: wheelbase; point_mass: drag; unicycle and boat: min_turn_radius, turn_speed_floor) without losing the plan: the warm start survives a new water current.

### NMPC.set_obstacles

```python
set_obstacles(rows: object) -> None
```

### NMPC.set_reference

```python
set_reference(X: object) -> None
```

### NMPC.solve

```python
solve(x0: object) -> dict
```

## PID

```python
PID(kp: float = 1.0, ki: float = 0.0, kd: float = 0.0, out_min: object | None = None, out_max: object | None = None, i_limit: object | None = None, d_filter: float = 0.0, channels: int = 1) -> None
```

PID(kp, ki, kd, out_min, out_max, i_limit, d_filter, channels): update(setpoint, measurement, dt) -> output (a float for one channel and scalar inputs, else an array). The integral term (ki \* sum err \* dt) is clamped to +-i_limit; the derivative uses -d(measurement)/dt (no kick on setpoint changes), low-pass filtered with time constant d_filter seconds when > 0.

**Attributes**

| name | type | description |
|---|---|---|
| `channels` | `int` | Number of channels. |
| `d_filter` | `float` | Smoothing of the derivative term (0 = none). |
| `i_limit` | `float` | Largest absolute value of the integral term. |
| `integral` | `object` | The accumulated integral term, per channel. |
| `kd` | `float` | Derivative gain. |
| `ki` | `float` | Integral gain. |
| `kp` | `float` | Proportional gain. |
| `out_max` | `float` | Largest output. |
| `out_min` | `float` | Smallest output. |

### PID.reset

```python
reset(channel: object | None = None) -> None
```

Forget the integral and the last measurement (of one channel, or all).

### PID.update

```python
update(setpoint: object, measurement: object, dt: float) -> object
```

## cbf_discs

```python
cbf_discs(positions: object, velocities: object | None = None, radii: object = 0.5, obstacles: object | None = None, model: str = 'single', alpha1: float = 1.0, alpha2: float = 1.0, margin: float = 0.0, range: float = 0.0) -> tuple
```

The barrier constraints (G, g) that keep agents (discs / spheres) clear of each other and of moving obstacles (rows of position, velocity, radius): model 'single' (commands are velocities) or 'double' (accelerations: a high-order CBF). Pairs of agents split each joint constraint in halves.

## cbf_filter

```python
cbf_filter(u_ref: object, G: object, g: object, weights: object | None = None, u_min: object | None = None, u_max: object | None = None) -> tuple
```

Safety filter for many agents: u = argmin (u - u_ref)^T W (u - u_ref) s.t. G u >= g, u_min &lt;= u &lt;= u_max. u_ref (n, m), G (n, k, m), g (n, k). Returns (u, infeasible): infeasible marks agents for which no command satisfies the constraints.

## cbf_safe

```python
cbf_safe(u_ref: object, positions: object, velocities: object | None = None, radii: object = 0.5, obstacles: object | None = None, model: str = 'single', alpha1: float = 1.0, alpha2: float = 1.0, margin: float = 0.0, range: float = 0.0, u_min: object | None = None, u_max: object | None = None, yield_right: float = 1.0, yield_range: float = 6.0) -> object
```

cbf_yield_right + cbf_discs + cbf_filter in one call: the safe commands (n, d) closest to u_ref for agents that must keep clear of each other and of obstacles. yield_right (0: off) turns commands that point at a body toward the agent's right first, so a head-on meeting resolves instead of freezing.

## cbf_yield_right

```python
cbf_yield_right(u_ref: object, positions: object, radii: object = 0.5, obstacles: object | None = None, strength: float = 1.0, range: float = 6.0, margin: float = 0.0) -> object
```

Breaks the symmetry of face-to-face encounters, which a safety filter alone cannot: every agent whose command points at another agent or an obstacle it would hit turns that command to its right (up to strength x 90 degrees, growing as the body gets closer; range is in sums of radii), keeping its length. Both agents of a pair turn right, so they pass each other. Returns the new commands (n, d).

## linearize

```python
linearize(model: object, x: object, u: object, dt: float = 0.1, tau: float = 2.0, current: object | None = None, wheelbase: float = 2.7, dims: int = 2, drag: float = 0.0) -> tuple
```

(A, B) of a built-in model's step over dt at (x, u), by central differences: feed them to lqr().

## lqr

```python
lqr(A: object, B: object, Q: object, R: object) -> tuple
```

The infinite-horizon discrete LQR: (K, P) with u = -K x for x+ = A x + B u and cost sum x^T Q x + u^T R u.

## pure_pursuit

```python
pure_pursuit(poses: object, speeds: object, path: object, wheelbase: float, k: float = 1.0, min_lookahead: float = 1.0, max_lookahead: float = 20.0, max_steer: float = 0.6) -> object
```

Steering angles for vehicles (poses at the rear axle) following a polyline: pure pursuit with look-ahead clamp(k v, min, max).

## se3_control

```python
se3_control(states: object, desired: object, mass: float, inertia: object, kx: float = 16.0, kv: float = 5.6, kR: float = 256.0, kW: float = 32.0, g: float = 9.81) -> object
```

Geometric SE(3) tracking for multirotors (Lee et al. 2010): rows of (thrust, moment x, y, z). states: rows of position, velocity, rotation (9, row-major, body to world), body rates; desired: rows of position, velocity, acceleration, yaw. Gains per kg (position) and per unit inertia (attitude), so they suit any airframe.

## solve_qp

```python
solve_qp(P: object, q: object, A: object | None = None, l: object | None = None, u: object | None = None, x0: object | None = None, eps: float = 0.001, max_iterations: int = 4000) -> dict
```

Minimise 1/2 x^T P x + q^T x subject to l &lt;= A x &lt;= u (ADMM as OSQP: adaptive rho, infeasibility certificates). Returns a dict: x, y (multipliers), status ('solved', 'max_iterations', 'primal_infeasible', 'dual_infeasible'), iterations, objective, residuals.

## stanley

```python
stanley(poses: object, speeds: object, path: object, k: float = 2.5, k_soft: float = 1.0, max_steer: float = 0.6) -> object
```

Steering angles for vehicles (poses at the front axle) following a polyline: Stanley, heading error + atan(k e / (k_soft + v)).
