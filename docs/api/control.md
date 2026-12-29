# fosvirta.control

Control and planning: MPPI (with CEM, DIAL and other options, on the CPU or a GPU), iLQR and DDP, constrained NMPC, feedback trackers (LQR, pure pursuit, Stanley, SE(3)), a QP solver and control-barrier-function safety filters, plus PID controllers and an attitude filter.

```python
from fosvirta import control
```

| name | summary |
|---|---|
| [`CCMPPI`](#ccmppi) | Covariance control MPPI (simplified from Yin et al. |
| [`CMAES`](#cmaes) | Covariance matrix adaptation evolution strategy (Hansen 2016, arXiv:1604.00772): a minimiser that samples candidates, keeps the best half and adapts the... |
| [`ComplementaryFilter`](#complementaryfilter) | Roll and pitch (radians) from gyro rates and an accelerometer: alpha of the gyro-integrated angle plus 1 - alpha of the accelerometer's (smooth like the... |
| [`ILQR`](#ilqr) | Iterative LQR / DDP trajectory optimisation (Tassa et al.): smooth, locally optimal plans and feedback gains for the same models as MPPI ('unicycle',... |
| [`LearnedStep`](#learnedstep) | What learned_step returns: call it as step(x, u, dt). |
| [`MPPI`](#mppi) | Model predictive path integral control for many agents at once. |
| [`MapElites`](#mapelites) | Not the one best solution but the best one of every kind (Mouret and Clune 2015, arXiv:1504.04909). |
| [`NMPC`](#nmpc) | Nonlinear MPC with hard constraints: iLQR inside an augmented Lagrangian (ALTRO). |
| [`PID`](#pid) | PID(kp, ki, kd, out_min, out_max, i_limit, d_filter, channels): update(setpoint, measurement, dt) -> output (a float for one channel and scalar inputs, else... |
| [`PolyTrajectory`](#polytrajectory) | Piecewise polynomial trajectory (from min_snap): evaluate(t, k) the k-th derivative at time t, sample(dt, k), cost, duration, max_norm(k). |
| [`SvgGuide`](#svgguide) | Stein variational guided MPPI (Honda et al. |
| [`Tracking`](#tracking) | Gains along a trajectory: K (horizon, control_dim, state_dim) with u = U - K (x - X), and the linearisation A, B. |
| [`TrialAndError`](#trialanderror) | Finds out within a few trials which solution of a map still works when the world has changed: a leg is broken, the load is new (Cully, Clune, Tarapore and... |
| [`TubeMPPI`](#tubemppi) | Tube-MPPI (Williams et al. |
| [`add_rows`](#add_rows) | Adds transitions (x, u, x_next) to a fosvirta.rl.Dynamics for learning-based MPC; with physics, the network is trained on the residual over it. |
| [`allocate_times`](#allocate_times) | Segment durations from a trapezoidal speed profile. |
| [`cbf_discs`](#cbf_discs) | The barrier constraints (G, g) that keep agents (discs / spheres) clear of each other and of moving obstacles (rows of position, velocity, radius): model... |
| [`cbf_filter`](#cbf_filter) | Safety filter for many agents: u = argmin (u - u_ref)^T W (u - u_ref) s.t. |
| [`cbf_safe`](#cbf_safe) | cbf_yield_right + cbf_discs + cbf_filter in one call: the safe commands (n, d) closest to u_ref for agents that must keep clear of each other and of obstacles. |
| [`cbf_yield_right`](#cbf_yield_right) | Breaks the symmetry of face-to-face encounters, which a safety filter alone cannot: every agent whose command points at another agent or an obstacle it... |
| [`chomp`](#chomp) | CHOMP (Ratliff et al. |
| [`gp_interpolate`](#gp_interpolate) | The GP posterior mean (positions, then velocities) at time t between support states. |
| [`gpmp2`](#gpmp2) | GPMP2 (Mukadam et al. |
| [`learned_step`](#learned_step) | A step function step(x, u, dt) -> next x for MPPI(model=...) from a trained fosvirta.rl.Dynamics (continuous actions): learning-based MPC. |
| [`linearize`](#linearize) | (A, B) of a built-in model's step over dt at (x, u), by central differences: feed them to lqr(). |
| [`lqr`](#lqr) | The infinite-horizon discrete LQR: (K, P) with u = -K x for x+ = A x + B u and cost sum x^T Q x + u^T R u. |
| [`min_snap`](#min_snap) | Minimum-snap trajectory (Mellinger and Kumar 2011) through waypoints (n + 1, dims) with n segment durations: order 4 snap, 3 jerk, 2 acceleration. |
| [`normal_quantile`](#normal_quantile) | The x with P(Z &lt;= x) = p for a standard normal Z. |
| [`optimize_times`](#optimize_times) | Optimises the segment durations: minimises snap cost + time_weight x total time. |
| [`pure_pursuit`](#pure_pursuit) | Steering angles for vehicles (poses at the rear axle) following a polyline: pure pursuit with look-ahead clamp(k v, min, max). |
| [`scale_to_limits`](#scale_to_limits) | Stretches the durations by one factor so the speed and acceleration limits hold (0: no limit). |
| [`scp`](#scp) | Sequential convex programming with an l1 penalty (TrajOpt, Schulman et al. |
| [`se3_control`](#se3_control) | Geometric SE(3) tracking for multirotors (Lee et al. |
| [`solve_qp`](#solve_qp) | Minimise 1/2 x^T P x + q^T x subject to l &lt;= A x &lt;= u (ADMM as OSQP: adaptive rho, infeasibility certificates). |
| [`stanley`](#stanley) | Steering angles for vehicles (poses at the front axle) following a polyline: Stanley, heading error + atan(k e / (k_soft + v)). |
| [`stomp`](#stomp) | STOMP (Kalakrishnan et al. |
| [`track_gains`](#track_gains) | Time-varying LQR gains along the trajectory X (horizon + 1, state_dim), U (horizon, control_dim) of the MPPI's model and horizon: u = U - K (x - X). |
| [`trajopt`](#trajopt) | TrajOpt: the shortest path of `steps` waypoints from start to goal that keeps a signed distance above `margin` at the waypoints and at substeps - 1 points... |

## CCMPPI

```python
CCMPPI(mppi: object, Q: object | None = None, R: object | None = None, terminal_std: float = 0.3, initial_std: float = 0.0, chance: float = 0.0, max_scale: float = 1000000.0) -> None
```

Covariance control MPPI (simplified from Yin et al. 2022): the samples are rolled out with an LQR feedback on their deviation from the plan, its state weights scaled until the propagated position spread at the end of the horizon is terminal_std. chance > 0 adds the chance constraint of CCS-MPPI: obstacle margins grow with the position's spread by the normal quantile of 1 - chance.

**Attributes**

| name | type | description |
|---|---|---|
| `inflation` |  | The margins added to the obstacles at every step (n_agents, horizon); empty without chance. |
| `scale` |  | The state-weight scale the steering chose (n_agents). |
| `terminal_std` |  | The largest position std at the end of the horizon that the chosen gains give (n_agents). |

### CCMPPI.plan

```python
plan(states: object) -> object
```

One MPPI update with the steering feedback on the samples. Returns the first control of each plan.

## CMAES

```python
CMAES(x0: object, sigma: float = 0.5, population: int = 0, lower: object | None = None, upper: object | None = None, seed: int = 0, tol_f: float = 1e-12, tol_x: float = 1e-12) -> None
```

Covariance matrix adaptation evolution strategy (Hansen 2016, arXiv:1604.00772): a minimiser that samples candidates, keeps the best half and adapts the full covariance and the step size. ask() gives the next candidates (population, n), tell(costs) their costs; or minimize(f) with f(X) -> costs for a batch X (population, n). Suits up to a few hundred variables; any cost, however rough.

**Attributes**

| name | type | description |
|---|---|---|
| `best_f` | `float` |  |
| `best_x` | `object` |  |
| `condition` |  | The largest over the smallest eigenvalue of the learned covariance. |
| `converged` | `bool` |  |
| `covariance` | `object` |  |
| `evaluations` | `int` |  |
| `generations` | `int` |  |
| `mean` | `object` |  |
| `population` | `int` |  |
| `sigma` | `float` |  |

### CMAES.ask

```python
ask() -> object
```

### CMAES.minimize

```python
minimize(f: object, generations: int = 1000) -> int
```

ask / tell until `generations`, convergence; returns the generations run.

### CMAES.tell

```python
tell(costs: object) -> None
```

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

## LearnedStep

What learned_step returns: call it as step(x, u, dt).

## MPPI

```python
MPPI(model: object = 'unicycle', n_agents: int = 1, horizon: int = 20, dt: float = 0.1, samples: int = 256, sigma: object | None = None, u_min: object | None = None, u_max: object | None = None, u_init: object | None = None, temperature: float = 0.0, temperature_quantile: float = 0.05, noise_memory: float = 0.0, keep_nominal: bool = True, keep: int = 0, seed: int = 0, threads: int = 0, tau: float = 2.0, current: object | None = None, wheelbase: float = 2.7, dims: int = 2, drag: float = 0.0, state_dim: int = 0, control_dim: int = 0, pos_dims: int = 2, sampling: str = 'ar1', noise_exponent: object | None = None, support_points: int = 0, explore_fraction: float = 0.0, control_cost: float = 0.0, weighting: str = 'exponential', ess_target: float = 0.1, elite_fraction: float = 0.1, tsallis_r: float = 2.0, average_clamped: bool = False, iterations: int = 1, first_iterations: int = 0, anneal_iterations: float = 1.0, anneal_horizon: float = 1.0, adapt_sigma: bool = False, sigma_smoothing: float = 0.0, sigma_floor: float = 0.05, device: str = 'cpu', gpu_float: bool = True, min_turn_radius: float = 0.0, turn_speed_floor: float = 0.0, gpu_cost: str = '', gpu_step: str = '', scenarios: int = 1, risk: str = 'mean', risk_alpha: float = 0.2, disturbance_sigma: object | None = None, disturbance_bias: object | None = None) -> None
```

Model predictive path integral control for many agents at once. Every plan(states): for each agent, `samples` noisy control sequences around its plan (`horizon` steps of `dt` s) are rolled through the vehicle model and scored; the plan moves to their mean weighted by exp(-cost / temperature). Returns the first control of each plan; shift() moves the plans on a step (act() does both).

model: 'unicycle' (state x, y, heading; controls speed, turn rate), 'boat' (state x, y, heading, speed; controls speed command, turn rate; tau, current), 'bicycle' (a car: state x, y, heading, speed; controls acceleration, steering angle; wheelbase), 'point_mass' (a drone: state position, velocity; controls acceleration per axis; dims 2 or 3, drag), or your own step(x, u, dt) -> next x for all rows at once (numpy, rows x state_dim; give state_dim, control_dim, pos_dims). unicycle and boat take min_turn_radius: the turn rate is then limited to max(speed, turn_speed_floor) / min_turn_radius (0: no limit), so plans turn no tighter than the vehicle can.

Costs: set_costs(goal, goal_terminal, speed, speed_target, control, smooth, radius, wall, wall_margin, obstacle, obstacle_margin, collision) with set_goals, set_map (walls of a fosvirta.sim.Grid) and set_obstacles (moving discs), plus your own: cost = f(t, x, u) -> one value per row (row r belongs to agent r // samples). temperature 0: adaptive (the temperature_quantile of cost - min). Same seed, same plans on any number of threads.

Sampling: sampling='ar1' (noise_memory), 'colored' (power spectrum 1/f^noise_exponent per control, Vlahov et al. 2024) or 'rate' (white noise on the rate, integrated: smooth, as Smooth MPPI); support_points > 0 draws the noise at that many points of the horizon, linear in between (as Kernelized MPPI); explore_fraction of the samples are drawn around zero (recovery after disturbances). control_cost: Williams' importance term gamma \* sum u^T Sigma^-1 eps. Weighting: 'exponential' (temperature or its quantile), 'ess' (temperature giving an effective sample size of ess_target: a share of the samples below 1, a number of samples from 1 up, e.g. 20 however many are drawn), 'tsallis' ((1 - s/gamma)_+^(1/(r-1)), gamma the elite_fraction quantile; Wang et al. 2021). average_clamped=True: average the sequences as the vehicle gets them (clamped); the default averages the unclamped ones, as Williams et al., because clamping first biases the plan away from a limit (it cannot settle at a speed of 0).

Several updates per call: iterations (first_iterations for the first call). CEM: weighting='cem' (the elite_fraction best, equally weighted) with iterations > 1 and adapt_sigma (refit the spread per step to the elites; sigma_smoothing, sigma_floor). DIAL-MPC: iterations > 1 with anneal_iterations (spread times this per iteration, e.g. 0.5) and anneal_horizon (times this^(horizon-1-h): narrower near the start, e.g. 0.9). Biased-MPPI: plan(states, candidates=...) tries other controllers' sequences for this call, m per agent.

Robust and risk-aware MPPI: scenarios > 1 rolls every sampled plan out under that many random disturbances (added to the state after each step: white noise disturbance_sigma per sqrt(second) and a per-scenario drift disturbance_bias per second, per state value) and scores it by risk: 'mean', 'cvar' (the mean of the worst risk_alpha share) or 'worst'. CPU, built-in models and costs only.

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
| `policy` |  | Residual MPPI: a base policy f(x) -> controls for the rows of x (rows, state_dim); the plans become corrections added to it and plan() returns the base control plus the first correction (None: no base policy). |
| `state_dim` | `int` |  |

### MPPI.act

```python
act(states: object, candidates: object | None = None) -> object
```

plan(states, candidates=candidates), then shift(): the controls to apply now.

### MPPI.clear_feedback

```python
clear_feedback() -> None
```

### MPPI.clear_map

```python
clear_map() -> None
```

### MPPI.clear_margin_inflation

```python
clear_margin_inflation() -> None
```

### MPPI.evaluate

```python
evaluate(x0: object, seqs: object, agent: int = 0) -> object
```

The cost of m control sequences (m, horizon, control_dim) from the state x0 of one agent, as plan() scores them.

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

### MPPI.set_controls

```python
set_controls(U: object, agent: int = 0) -> None
```

Replaces one agent's plan (horizon, control_dim), clamped to the limits: the warm start of the next plan().

### MPPI.set_costs

```python
set_costs(**costs) -> None
```

Weights of the built-in costs (0 turns one off): goal and goal_terminal (per unit of distance to the goal; goal_along_path=True with a map measures it along the shortest path around the walls), speed with speed_target (two-sided: both too fast and too slow cost), speed_over with speed_max (a speed LIMIT: only going over costs, squared), control (per control, on u^2), smooth (change between steps), radius of the vehicle, wall and wall_margin, obstacle and obstacle_margin (squared intrusion into the margin), collision (per step in contact).

### MPPI.set_feedback

```python
set_feedback(K: object, X: object) -> None
```

Feedback on the samples (CC-MPPI): each sample is applied as v - K (x - X), X the plan's own state trajectory (n_agents, horizon + 1, state_dim) and K the gains (n_agents, horizon, control_dim, state_dim). Set before every plan().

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

### MPPI.set_margin_inflation

```python
set_margin_inflation(values: object) -> None
```

Extra margin of the disc obstacles at every step (n_agents, horizon): the chance-constraint tightening of CCS-MPPI.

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

## MapElites

```python
MapElites(low: object, high: object, traits_low: object, traits_high: object, cells: object | None = None, centres: int = 0, way: str = 'line', start: int = 100, noise: float = 0.01, line: float = 0.2, searches: int = 5, population: int = 0, sigma: float = 0.1, seed: int = 0, num_threads: int = 0) -> None
```

Not the one best solution but the best one of every kind (Mouret and Clune 2015, arXiv:1504.04909). A solution is a row of numbers; you judge it with a score (higher is better) and with its traits, a few
numbers that say what kind it is (how high, how fast, how wide). The space of traits is cut into cells, and each keeps the best solution that ever fell into it.
low, high: the box of solutions. traits_low, traits_high: the ranges of the traits. cells: of the grid, for each trait; or centres: a number of evenly spread cells, for many traits.
way='line': new candidates lie on the line between two kept ones, plus noise (Vassiliades and Mouret 2018). way='cma': several CMA-ES searches go where the map gets better (Fontaine et al. 2020).
The loop: x = m.ask(n); judge x; m.tell(x, scores, traits).

**Attributes**

| name | type | description |
|---|---|---|
| `best` |  | The highest score. |
| `cells` | `int` |  |
| `centres` |  | The middle of every cell. |
| `filled` |  | Cells that hold a solution. |
| `judged` |  | Candidates told so far. |
| `scores` | `object` |  |
| `solutions` |  | The kept solutions, a row each, in the order in which their cells were opened. |
| `traits` | `object` |  |
| `where` |  | The cell of every kept solution. A grid counts row by row: numpy.unravel_index(m.where, cells). |

### MapElites.ask

```python
ask(n: int) -> object
```

n candidates to judge: n x dims.

### MapElites.nearest

```python
nearest(wanted: object) -> int
```

The row of the kept solution whose traits are nearest to these.

### MapElites.tell

```python
tell(x: object, scores: object, traits: object, asked: bool = True) -> dict
```

Scores and traits of candidates, in the order of ask(); or of any others (asked=False). NaN scores are thrown away. A dict: opened (cells that were empty), better (cells that got a better solution).

### MapElites.total

```python
total(start: float = 0.0) -> float
```

Sum of score - start over the filled cells (the QD score).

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

## PolyTrajectory

Piecewise polynomial trajectory (from min_snap): evaluate(t, k) the k-th derivative at time t, sample(dt, k), cost, duration, max_norm(k).

**Attributes**

| name | type | description |
|---|---|---|
| `cost` | `float` |  |
| `duration` | `float` |  |
| `order` | `int` |  |
| `times` | `object` |  |

### PolyTrajectory.evaluate

```python
evaluate(t: float, k: int = 0) -> object
```

### PolyTrajectory.max_norm

```python
max_norm(k: int, per_segment: int = 200) -> float
```

### PolyTrajectory.sample

```python
sample(dt: float, k: int = 0) -> object
```

## SvgGuide

```python
SvgGuide(mppi: object, particles: int = 8, iterations: int = 3, grad_samples: int = 8, grad_sigma: float = 0.5, step: float = 0.3, temperature: float = 0.0, bandwidth: float = 0.0, spread: float = 1.0, seed: int = 0) -> None
```

Stein variational guided MPPI (Honda et al. 2024): a few guide control sequences are pushed apart by Stein variational gradient descent towards exp(-cost / temperature), so they spread over several good solutions; the cheapest becomes the plan and all are tried as candidates by the MPPI update. The cost gradient is estimated from rollouts (antithetic Gaussian smoothing), so any cost or model works.

**Attributes**

| name | type | description |
|---|---|---|
| `costs` |  | The guides' costs after the last call, cheapest first (n_agents, particles). |
| `spread` |  | The mean distance between the guides after the last call (n_agents). |

### SvgGuide.guide

```python
guide(states: object) -> object
```

Moves the guides of every agent and sets each plan to the cheapest. Returns them (n_agents, particles, horizon, control_dim), cheapest first: candidates for mppi.plan().

### SvgGuide.plan

```python
plan(states: object) -> object
```

guide(), then one MPPI update with the guides as candidates. Returns the first control of each plan.

## Tracking

Gains along a trajectory: K (horizon, control_dim, state_dim) with u = U - K (x - X), and the linearisation A, B.

**Attributes**

| name | type | description |
|---|---|---|
| `A` | `object` |  |
| `B` | `object` |  |
| `K` | `object` |  |

### Tracking.covariance

```python
covariance(dt: float, S0: object | None = None, sigma_u: object | None = None, process_std: object | None = None) -> object
```

How the state covariance (horizon + 1, state_dim, state_dim) spreads along the trajectory under these gains: from S0 (state_dim x state_dim; None: zero), the controls' noise standard deviations sigma_u and a process noise per state value and sqrt(second).

## TrialAndError

```python
TrialAndError(traits: object, scores: object, low: object | None = None, high: object | None = None, reach: float = 0.4, explore: float = 0.05, noise: float = 0.03, enough: float = 0.9, spread: float = 0.0) -> None
```

Finds out within a few trials which solution of a map still works when the world has changed: a leg is broken, the load is new (Cully, Clune, Tarapore and Mouret 2015, Nature 521, 503). It expects of every
solution what the map says, proposes the most promising one, and corrects what it expects of that one and of all with similar traits.
traits: rows x traits, scores: what the map promises. reach: how far a trial teaches, where each trait's range counts as 1. explore: how much doubt attracts. enough: done when the best result reaches this part
of the best still expected.

**Attributes**

| name | type | description |
|---|---|---|
| `best` |  | The row of the best trial. |
| `best_score` | `float` |  |
| `done` | `bool` |  |
| `doubt` | `object` |  |
| `expected` |  | What it expects of every row now. |
| `trials` | `int` |  |

### TrialAndError.next

```python
next() -> int
```

The row to try now.

### TrialAndError.tell

```python
tell(row: int, score: float) -> None
```

What it really scored.

## TubeMPPI

```python
TubeMPPI(mppi: object, Q: object | None = None, R: object | None = None, Qf: object | None = None, tube_radius: float = 1.0, feedback: bool = True) -> None
```

Tube-MPPI (Williams et al. 2018; Gandhi et al. 2021): MPPI plans for a nominal system; the vehicle applies the nominal control plus an LQR feedback on its deviation from the nominal state, which keeps it in a tube around the plan. The nominal state starts again from the real one when the vehicle is further than tube_radius from it.

**Attributes**

| name | type | description |
|---|---|---|
| `deviation` | `object` |  |
| `nominal` | `object` |  |
| `nominal_control` | `object` |  |
| `restarts` | `int` |  |

### TubeMPPI.control

```python
control(states: object) -> object
```

One control step from the real states: the nominal control plus the feedback. The plans move on a step.

### TubeMPPI.reset

```python
reset() -> None
```

## add_rows

```python
add_rows(dynamics: fosvirta.rl.Dynamics, x: object, u: object, x_next: object, physics: object | None = None, dt: float = 0.1) -> None
```

Adds transitions (x, u, x_next) to a fosvirta.rl.Dynamics for learning-based MPC; with physics, the network is trained on the residual over it.

## allocate_times

```python
allocate_times(waypoints: object, v_max: float, a_max: float, min_time: float = 0.1) -> object
```

Segment durations from a trapezoidal speed profile.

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

## chomp

```python
chomp(trajectory: object, obstacle: object | None = None, discs: object | None = None, epsilon: float = 0.5, weight: float = 1.0, robot_radius: float = 0.0, order: int = 1, smoothness_weight: float = 1.0, eta: float = 10.0, max_iterations: int = 100, tolerance: float = 1e-06, line_search: bool = True) -> dict
```

CHOMP (Ratliff et al. 2009): covariant gradient descent on a trajectory (T, D) with fixed ends. The obstacle cost is obstacle(theta) -> (cost, gradient (T, D)) or the paper's workspace cost of a point robot among discs (rows of position, radius) with a hinge of width epsilon. Returns a dict with the trajectory, costs, iterations and the cost history.

## gp_interpolate

```python
gp_interpolate(positions: object, velocities: object, dt: float, qc: float, t: float) -> object
```

The GP posterior mean (positions, then velocities) at time t between support states.

## gpmp2

```python
gpmp2(start: object, goal: object, steps: int, dt: float, discs: object | None = None, distance: object | None = None, robot_radius: float = 0.0, qc: float = 1.0, obstacle_sigma: float = 0.02, epsilon: float = 0.3, interpolate: int = 0, init: object | None = None, max_iterations: int = 50) -> dict
```

GPMP2 (Mukadam et al. 2018): planning as inference on a Gaussian-process trajectory (constant-velocity prior, power spectral density qc) by a factor graph of prior, start / goal and obstacle factors (hinge of the signed distance below epsilon), solved by Levenberg-Marquardt on a banded system. interpolate: GP-interpolated collision checks between states. Returns a dict with positions, velocities (steps, dims), errors.

## learned_step

```python
learned_step(dynamics: fosvirta.rl.Dynamics, physics: object | None = None, pos_dims: int = 2, dt: float = 0.1, member: int = -2) -> fosvirta.control.LearnedStep
```

A step function step(x, u, dt) -> next x for MPPI(model=...) from a trained fosvirta.rl.Dynamics (continuous actions): learning-based MPC. With physics (a step function of your own) the network is the RESIDUAL on top of it; train it with add_rows(..., physics=...). member -2: the ensemble mean.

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

## min_snap

```python
min_snap(waypoints: object, times: object, order: int = 4, start: object | None = None, end: object | None = None) -> fosvirta.control.PolyTrajectory
```

Minimum-snap trajectory (Mellinger and Kumar 2011) through waypoints (n + 1, dims) with n segment durations: order 4 snap, 3 jerk, 2 acceleration. start / end: derivatives 1 .. order - 1 at the ends (order - 1, dims); rest by default.

## normal_quantile

```python
normal_quantile(p: float) -> float
```

The x with P(Z &lt;= x) = p for a standard normal Z.

## optimize_times

```python
optimize_times(waypoints: object, times: object, order: int = 4, time_weight: float = 1.0, iterations: int = 50, start: object | None = None, end: object | None = None) -> fosvirta.control.PolyTrajectory
```

Optimises the segment durations: minimises snap cost + time_weight x total time.

## pure_pursuit

```python
pure_pursuit(poses: object, speeds: object, path: object, wheelbase: float, k: float = 1.0, min_lookahead: float = 1.0, max_lookahead: float = 20.0, max_steer: float = 0.6) -> object
```

Steering angles for vehicles (poses at the rear axle) following a polyline: pure pursuit with look-ahead clamp(k v, min, max).

## scale_to_limits

```python
scale_to_limits(trajectory: fosvirta.control.PolyTrajectory, v_max: float = 0.0, a_max: float = 0.0) -> tuple
```

Stretches the durations by one factor so the speed and acceleration limits hold (0: no limit). Returns (trajectory, factor).

## scp

```python
scp(x0: object, P: object | None = None, q: object | None = None, lower: object | None = None, upper: object | None = None, n_ineq: int = 0, n_eq: int = 0, constraints: object | None = None, jacobian: object | None = None, mu: float = 10.0, trust: float = 0.5, max_iterations: int = 200, constraint_tolerance: float = 0.0001) -> dict
```

Sequential convex programming with an l1 penalty (TrajOpt, Schulman et al. 2014): minimise 1/2 x'Px + q'x subject to g(x) &lt;= 0, h(x) = 0 and lower &lt;= x &lt;= upper, with constraints(x) -> (g, h) (use None for the one you do not have) and an optional jacobian(x) -> (Jg, Jh); finite differences otherwise. May start infeasible. Returns a dict with x, objective, max_violation, feasible, status, history.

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

## stomp

```python
stomp(trajectory: object, cost: object, samples: int = 10, reuse: int = 5, h: float = 10.0, noise: object | None = None, noise_decay: float = 1.0, smoothness_weight: float = 0.0, max_iterations: int = 100, tolerance: float = 1e-05, seed: int = 0) -> dict
```

STOMP (Kalakrishnan et al. 2011): stochastic trajectory optimisation, no gradients. cost(trajectories (K, T, D)) -> the state cost of every waypoint (K, T). Returns a dict with the trajectory, final cost, iterations and history.

## track_gains

```python
track_gains(mppi: object, X: object, U: object, Q: object | None = None, R: object | None = None, Qf: object | None = None) -> fosvirta.control.Tracking
```

Time-varying LQR gains along the trajectory X (horizon + 1, state_dim), U (horizon, control_dim) of the MPPI's model and horizon: u = U - K (x - X). Q, Qf: diagonal state weights (default 1 on the position, 0.1 on the rest); R: control weights (default 0.1).

## trajopt

```python
trajopt(start: object, goal: object, steps: int, discs: object | None = None, distance: object | None = None, robot_radius: float = 0.0, margin: float = 0.1, substeps: int = 2, initial: object | None = None, max_iterations: int = 200) -> dict
```

TrajOpt: the shortest path of `steps` waypoints from start to goal that keeps a signed distance above `margin` at the waypoints and at substeps - 1 points along every segment. Obstacles: discs (rows of position, radius) or distance(x) -> d or (d, gradient). The initial guess may run through obstacles. Returns a dict with trajectory, length, min_distance and the solver's result.
