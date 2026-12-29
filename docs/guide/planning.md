# Planning and control

`fosvirta.control` plans and controls many vehicles in one call: sampling-based planners (MPPI and its variants),
trajectory optimisation (iLQR, DDP and constrained NMPC), feedback trackers, a QP solver and safety filters. The vehicle
models are built in (`unicycle`, `boat`, `bicycle`, `point_mass` for drones), or you give your own step function.
Everything runs multithreaded, and the same seed gives the same plans on any number of threads.

## MPPI: try many plans, blend the best

MPPI (model predictive path integral control) draws hundreds of noisy control sequences around the current plan, rolls
each through the vehicle model, scores it, and moves the plan to the average of the sequences weighted by how cheap they
were. `act(state)` plans, returns the first control and shifts the plan on one step:

```python
import numpy as np
import fosvirta as fv

lo, hi = np.array([0.0, -2.0]), np.array([2.0, 2.0])      # speed, turn rate
mppi = fv.control.MPPI("unicycle", horizon=30, dt=0.1, samples=512, u_min=lo, u_max=hi,
                       u_init=[1, 0], seed=1)
mppi.set_costs(goal=1.0, goal_terminal=5.0, smooth=0.1)
mppi.set_goals([5.0, 3.0])

x = np.array([0.0, 0.0, 0.0])                              # x, y, heading
for _ in range(120):
    u = mppi.act(x)
    x[2] += u[1] * 0.1
    x[:2] += u[0] * 0.1 * np.array([np.cos(x[2]), np.sin(x[2])])
print(f"{np.hypot(5 - x[0], 3 - x[1]):.2f} m from the goal")
```

Costs are switched on by weight in `set_costs`: `goal`, `goal_terminal`, `speed` (a target speed: going slower costs as well as going faster), `speed_over` with `speed_max` (a speed *limit*: only going over costs), `control`, `smooth`, `wall` and
`collision` (against a `sim.Grid` set with `set_map`), `obstacle` (moving discs set with `set_obstacles`), and your own
`cost` function. With `goal_along_path=True` the goal cost is the distance along the shortest path, so the vehicle goes
round a wall instead of pressing against it:

```python
g = np.zeros((12, 20), np.uint8)
g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
g[1:8, 9:11] = 1                                           # a wall with a gap at the top
grid = fv.sim.Grid(g)

m = fv.control.MPPI("unicycle", horizon=40, dt=0.1, samples=512, sigma=[0.6, 1.0], u_min=lo, u_max=hi,
                    u_init=[1, 0], noise_memory=0.5, seed=3)
m.set_costs(goal=1, goal_terminal=5, goal_along_path=True, radius=0.4, wall=20, wall_margin=0.6, collision=1000)
m.set_map(grid)
m.set_goals([16.0, 3.0])
x = np.array([3.0, 3.0, 0.0])
for _ in range(300):
    u = m.act(x)
    x[2] += u[1] * 0.1
    x[:2] += u[0] * 0.1 * np.array([np.cos(x[2]), np.sin(x[2])])
print(f"{np.hypot(16 - x[0], 3 - x[1]):.2f} m from the goal, round the wall")
```

For many vehicles, make the planner with `n_agents` and give one row per agent. All agents plan in parallel:

```python
rng = np.random.default_rng(0)
fleet = fv.control.MPPI("unicycle", n_agents=64, horizon=20, samples=256, u_min=lo, u_max=hi, u_init=[1, 0])
fleet.set_costs(goal=1.0)
fleet.set_goals(rng.uniform(-5, 5, (64, 2)))
u = fleet.plan(np.zeros((64, 3)))                          # one control per agent
print(u.shape)
```

### Changing limits and parameters while it runs

Limits and model parameters often change during a run: a turn-rate limit that follows the speed, a thrust limit that follows the
battery, a water current that changes along the route. `set_limits` and `set_model_params` change them without making a new
controller, so the plan (the warm start) is kept. They exist on `MPPI`, `ILQR` and `NMPC`:

```python
boat = fv.control.MPPI("boat", horizon=20, dt=0.5, samples=128, u_min=[0, -0.5], u_max=[6, 0.5], u_init=[3, 0], seed=4)
boat.set_costs(goal=1.0, goal_terminal=3.0, speed_over=5.0, speed_max=4.0)
boat.set_goals([40.0, 10.0])
boat.plan([0, 0, 0, 0])
boat.set_model_params(current=[0.8, -0.3])      # tau and current for 'boat'; wheelbase for 'bicycle'; drag for 'point_mass'
boat.set_model_params(min_turn_radius=30.0)     # 'unicycle' and 'boat': the turn rate is limited to speed / 30
boat.set_limits(u_max=[2.0, 0.5])               # None keeps a side; one value is used for every control
print(boat.plan([0, 0, 0, 0]).round(2))
```

A model of your own (a Python step function) has parameters of its own: change those in your function.

`unicycle` and `boat` turn at any rate by default. A real boat, ship or wheeled robot turns on a minimum radius, so at low speed it
cannot turn as sharply as the controls allow. Give `min_turn_radius` (and, to let a vehicle turn a little at standstill,
`turn_speed_floor`) and the model limits the turn rate to `max(speed, turn_speed_floor) / min_turn_radius`, so the plans are
ones the vehicle can fly. With the default 0 nothing changes.

### Variants are options

The variants of MPPI are options of the one class, so they combine:

| Want | Option |
|---|---|
| Smooth controls | `sampling="rate"` (noise on the rate, integrated), `support_points=8` (noise at a few points, linear in between), `smooth` cost |
| Correlated noise | `noise_memory` (AR(1)), `sampling="colored"` with `noise_exponent` |
| A fixed effective sample size | `weighting="ess"`, `ess_target` |
| Exactly zero weight for poor samples | `weighting="tsallis"` |
| Cross-entropy method | `weighting="cem"`, `iterations=3`, `adapt_sigma=True` |
| Diffusion-style annealing (DIAL-MPC) | `iterations=4`, `anneal_iterations=0.5`, `anneal_horizon=0.9` |
| Recovery after a shove | `explore_fraction=0.1` |
| Plans guessed by another controller | `plan(states, candidates=...)` (biased MPPI) |

```python
cem = fv.control.MPPI("unicycle", horizon=30, samples=256, u_min=lo, u_max=hi, u_init=[1, 0],
                      weighting="cem", iterations=3, adapt_sigma=True)
dial = fv.control.MPPI("unicycle", horizon=30, samples=256, u_min=lo, u_max=hi, u_init=[1, 0],
                       iterations=4, anneal_iterations=0.5, anneal_horizon=0.9)
for p in (cem, dial):
    p.set_costs(goal=1.0, goal_terminal=5.0)
    p.set_goals([5.0, 3.0])
    print(p.plan([0.0, 0.0, 0.0]).round(2))
```

### When the world is not as modelled

Real vehicles are pushed by wind and current and respond slower than the model says. Five more variants plan for that. All run on the
CPU with the built-in models and costs, and they combine with the options above.

| Want | How |
|---|---|
| Plans that survive a disturbance you cannot predict | `scenarios=12`, `disturbance_sigma`, `disturbance_bias`, `risk="mean"`: every sample is rolled out under 12 random disturbances (noise per step, plus a drift per scenario) and scored by the average |
| Avoid the bad outcomes, not the average one | `risk="cvar"` with `risk_alpha=0.2` (the mean of the worst 20%), or `risk="worst"` |
| A base controller does the routine work | `mppi.policy = f`, with `f(x)` giving the controls for the rows of `x`: the samples become corrections, `plan()` returns base plus correction |
| A real vehicle that lags the plan | `fv.control.TubeMPPI(mppi, tube_radius=0.5)`: plans for a nominal vehicle and adds an LQR feedback on the deviation |
| Samples that stay together, and room for the spread | `fv.control.CCMPPI(mppi, terminal_std=0.25, chance=0.05)`: the samples are rolled out with feedback, and the margin of every obstacle grows with the spread of the position |
| Several good routes | `fv.control.SvgGuide(mppi)`: guide plans pushed apart by Stein variational descent, then tried by the MPPI update |

```python
import numpy as np

def make(**kw):
    m = fv.control.MPPI("unicycle", horizon=25, dt=0.1, samples=256, sigma=[0.6, 1.0], u_min=[0, -2], u_max=[2, 2],
                        u_init=[1, 0], weighting="ess", ess_target=8, seed=1, **kw)
    m.set_costs(goal=1.0, goal_terminal=5.0, collision=60.0, radius=0.3)
    m.set_goals([[7.0, 0.0]])
    m.set_obstacles([[3.5, 1.0, 0.0, 0.0, 0.6]])  # x, y, vx, vy, radius
    return m

def fly(controller, push, steps=110):
    """The real world pushes the vehicle sideways at `push` m/s; the planner is not told."""
    x, rng, touched = np.array([0.0, 0.0, 0.0]), np.random.default_rng(5), False
    for _ in range(steps):
        u = controller(x)
        x = x + np.array([u[0] * np.cos(x[2]) * 0.1, u[0] * np.sin(x[2]) * 0.1 + push * 0.1, u[1] * 0.1]) + [0.03 * rng.normal(), 0.03 * rng.normal(), 0]
        touched |= np.hypot(x[0] - 3.5, x[1] - 1.0) < 0.9
    return touched

def planner(m):
    def act(x):
        u = m.plan(x)
        m.shift()
        return u
    return act

plain = make()
robust = make(scenarios=12, risk="cvar", risk_alpha=0.2, disturbance_sigma=[0.1, 0.1, 0.0], disturbance_bias=[0.0, 0.35, 0.0])
print("plain touches the obstacle:", fly(planner(plain), 0.4), "  risk-aware touches it:", fly(planner(robust), 0.4))

tube = fv.control.TubeMPPI(make(), tube_radius=0.5)
cc = fv.control.CCMPPI(make(), terminal_std=0.25, chance=0.05)
print(tube.control([0.0, 0.0, 0.0]).round(2), cc.plan([0.0, 0.0, 0.0]).round(2), cc.inflation.shape)
```

`track_gains(mppi, X, U)` gives the time-varying LQR gains along any trajectory and `Tracking.covariance(...)` the state covariance they
leave; `normal_quantile(p)` is the normal quantile for chance constraints. CC-MPPI here is a simplified form: the feedback gains are
LQR gains whose weights are scaled until the position's spread at the end of the horizon reaches `terminal_std` (not the paper's convex
covariance-steering problem), and the chance constraint inflates each obstacle by that spread times the normal quantile.

### On a GPU

With an NVIDIA GPU, `device="gpu"` runs the rollouts and weighted means there (no CUDA toolkit needed). It makes the same
plans as the CPU, to rounding in double precision (`gpu_float=False`), and pays off with thousands of samples per agent:

```py
m = fv.control.MPPI("unicycle", horizon=100, samples=16384, u_min=lo, u_max=hi, device="gpu")
```

More samples need a sharper weighting. With the default `temperature_quantile` (the weights spread over the best 5% of the
samples) 16,384 samples average thousands of mediocre ones, and a good sequence you offer as a candidate gets almost no
weight. Use `weighting="ess"` with `ess_target` as a number of samples (`ess_target=20`: about 20 samples carry the weight,
however many are drawn; below 1 it is a share of them) or a smaller `temperature_quantile` such as 0.0005 as the samples grow. `m.candidate_weights` (one value per agent) is the share
of the total weight that the plan itself and the candidates got in the last update: near 0 with a good candidate means it
was drowned.

The built-in models and costs run on the GPU as they are. A Python function cannot run inside a GPU kernel, so a cost or
model of your own is given as **CUDA code in a string**, which fosvirta compiles into the rollout kernel (no CUDA toolkit
needed). You write only the body of a small function:

- `gpu_cost`: the body of `double fv_cost(double t, const double* x, const double* u, const double* p, int a)`. It returns
  the cost of one step (`t` in seconds, `x` the state after the step, `u` the controls of the step) and is added to the
  built-in costs, like the Python `cost`.
- `gpu_step`: the body of `void fv_step(double* x, const double* u, double dt, const double* p, int a)`. It advances the
  state `x` one step. Use `model="custom"` with `state_dim` and `control_dim`, or give it beside a Python step function that
  the CPU uses.
- `p` holds the numbers from `set_gpu_params(values)`: a wind vector, a limit, or one value per agent (index with `a`).
  They can change between calls without recompiling.

```py
# a boat pushed by a steady wind, and a limit on x that is different for every agent
m = fv.control.MPPI("custom", n_agents=2, state_dim=3, control_dim=2, horizon=50, samples=16384,
                    u_min=[0, -2], u_max=[3, 2], u_init=[1.5, 0], device="gpu",
                    gpu_step="x[2] += u[1] * dt; x[0] += (u[0] * cos(x[2]) + 0.3) * dt; x[1] += (u[0] * sin(x[2]) - 0.1) * dt;",
                    gpu_cost="const double d = x[0] - p[a]; return d > 0.0 ? 5.0 * d * d : 0.0;")
m.set_gpu_params([2.0, 4.0])                      # the limit of each agent
m.set_costs(goal=1.0, goal_terminal=4.0)
m.set_goals([[9.0, 3.0], [9.0, -2.0]])
u = m.plan(np.zeros((2, 3)))
```

On a laptop RTX 2050 such a plan with 16,384 samples and 50 steps takes about 3 ms; the same step and cost as Python functions on
the CPU take about 75 ms, and the plans agree to 1e-14 in double precision. A mistake in your code comes back as the
compiler's message with the line of your code (`gpu_cost(2): error: identifier "nonexistent" is undefined`). Your code runs on
the GPU as you wrote it (see the notes below). On the CPU `gpu_cost`
and `gpu_step` are not used, so a controller that falls back to the CPU needs the Python `cost` and step as well.

A few notes:

- **Size.** There is no fixed limit on the number of states or controls: the kernel is compiled for your model's size (a larger
  model uses more GPU memory per sample and runs slower, and each size is compiled once). `keep` must be 0 on the GPU.
- **Speed costs.** A model of your own has no "speed" that fosvirta could know, so the built-in `speed` and `speed_over` costs do not
  apply to it. Write the speed term in your `gpu_cost` (for example `return 5.0 * fmax(0.0, hypot(x[3], x[4]) - 2.0);`).
- **Your code is not checked.** An index outside an array in your CUDA code is your responsibility, as in any CUDA program.

## iLQR, DDP and NMPC: optimise one smooth plan

iLQR linearises the model and makes the cost quadratic around the current plan, solves for the best change backwards
through time, and repeats. The plans are smooth and locally optimal, and it also returns feedback gains `K`
(`u = U + K (x - X)`). It is the fast choice for one vehicle or a few; MPPI is the choice when the cost is not smooth.
Control limits are respected exactly. `ddp=True` adds second derivatives.

```python
ilqr = fv.control.ILQR("unicycle", horizon=40, dt=0.1, u_min=[0, -2], u_max=[2, 2], u_init=[0.5, 0],
                       R=[0.05, 0.05], Qf=[100, 100, 10])
ilqr.set_goal([3, 2, 0])                                   # x, y, heading
r = ilqr.solve([0, 0, 1.0])
print(r["converged"], r["iterations"], r["X"][-1].round(2))
```

`plan(x0)` is the receding-horizon form: it solves, shifts the plan and returns the first control.

The cost is quadratic by default. For anything else, give a function of your own: `cost(t, x, u)` returns one value per row
(rows of states and controls, `t` in seconds) and is added to the cost at every step. It does not have to be smooth: a speed
limit, a norm or a heading cost near the goal all work, because the derivatives are finite differences taken in one call per
step. The same function can be used with MPPI. `cost = None` switches it off.

```python
ilqr.cost = lambda t, x, u: 5000.0 * np.maximum(0.0, u[:, 0] - 1.0) ** 2     # a speed limit of 1, as a hinge
ilqr.reset()
r = ilqr.solve([0, 0, 1.0])
print(r["U"][:, 0].max().round(2))
ilqr.cost = None
```

**NMPC** adds hard constraints: control limits, state limits, keep-out discs and an exact end state, by an augmented
Lagrangian around iLQR. When an obstacle sits exactly on the line from start to goal, a plain optimiser stalls; NMPC
restarts from routes round it (`restarts=True`, the default):

```python
nmpc = fv.control.NMPC("point_mass", horizon=60, dt=0.1, u_min=[-3], u_max=[3], Q=[50, 50, 0, 0], R=[0.01],
                       Qf=[100, 100, 10, 10])
nmpc.set_goal([6, 0, 0, 0])                                # x, y, vx, vy
nmpc.set_obstacles([3, 0, 0, 0, 1.0])                      # a disc of radius 1 at (3, 0)
r = nmpc.solve([0, 0, 0, 0])
gap = np.min(np.hypot(r["X"][:, 0] - 3, r["X"][:, 1]) - 1.0)
print(f"violation {r['max_violation']:.1e}, closest approach to the disc {gap:.2f} m")
```

What a solve reports: `feasible` (the constraints are met), `converged` (the last iLQR run also stopped improving the cost before
`max_iterations`), `cost_change` (how much the last step still improved it, as a fraction: the way to judge a solve that
stopped at `max_iterations`), `iterations` (of the last run) and `total_iterations` (of all of them). A solve with `feasible=True` and
`converged=False` has a good plan that could still get slightly cheaper.

## Feedback trackers

To follow a planned path at a high rate, there are `lqr` (with `linearize` for the built-in models), `pure_pursuit` and
`stanley` for cars and boats following a polyline, and `se3_control` for multirotors (geometric control on SE(3)).
A planner's own gains also give time-varying LQR along its trajectory.

```python
A, B = fv.control.linearize("point_mass", [0, 0, 0, 0], [0, 0], dt=0.1)
K, P = fv.control.lqr(A, B, np.eye(4), 0.1 * np.eye(2))
print(K.shape)                                             # u = -K x
```

## A safety filter for many agents

`cbf_safe` changes the commands as little as possible so that agents stay clear of each other and of obstacles (control
barrier functions, solved as a small QP per agent). Where two agents meet face to face a filter alone leaves them
stuck, so `cbf_safe` first turns their commands to the right (`yield_right`, on by default):

```python
p = np.array([[-4.0, 0.0], [4.0, 0.0]])
goal = np.array([[4.0, 0.0], [-4.0, 0.0]])
for _ in range(800):
    want = np.clip(goal - p, -1, 1)                        # what each agent would like to do
    v = fv.control.cbf_safe(want, p, radii=0.5, alpha1=2.0, margin=0.05)
    p = p + v * 0.05
print(np.linalg.norm(goal - p, axis=1).round(2), "m from their goals")
```

`cbf_filter` takes constraints of your own, and `solve_qp` is the general quadratic-program solver underneath
(minimise `1/2 x'Px + q'x` subject to `l <= Ax <= u`), with warm starts and infeasibility certificates:

```python
P, q = np.eye(2), np.array([-1.0, -1.0])
A = np.array([[1.0, 1.0]])
res = fv.control.solve_qp(P, q, A, [-np.inf], [1.0])
print(res["status"], res["x"].round(3))
```

## Path planners

Planners for a whole route live in `fosvirta.sim`: `plan_path` with `planner="rrt_star"`, `"fmt_star"` or `"bit_star"`
(see [Simulation and control](sim.md)).

## Many robots on one grid

Fifty robots in a warehouse each know their shortest way, and still they block each other. `sim.plan_fleet` finds ways for all of them on which nobody ever runs into anybody: at each step every robot goes to a neighbouring
cell or waits, two never share a cell and never swap places.

```python
shelves = np.zeros((30, 50), np.uint8)
for row in range(3, 27, 3):
    shelves[row:row + 2, 4:22] = shelves[row:row + 2, 26:46] = 1
grid = fv.sim.Grid(shelves)
rng = np.random.default_rng(0)
free = np.argwhere(shelves == 0)[:, ::-1]                                       # x, y
starts, goals = free[rng.permutation(len(free))[:150]], free[rng.permutation(len(free))[:150]]
plan = fv.sim.plan_fleet(grid, starts, goals)
print("150 robots,", plan["steps"], "steps; together", round(plan["cost"] / plan["least"], 2), "times the ways they would have alone;", plan["cells"].shape)
```

First a plan is found quickly (LaCAM), then every robot's way is made shorter around the others'. If it says `impossible`, there is no plan at all. When goals change all the time, use `Fleet`, which takes one
step at a time:

```python
fleet, todo, done = fv.sim.Fleet(grid, starts), goals.copy(), 0
for _ in range(300):
    there = (fleet.step(todo) == todo).all(axis=1)
    done += int(there.sum())
    todo[there] = free[rng.integers(0, len(free), there.sum())]                 # the next errand
print(done, "errands in 300 steps")
```

| Robots | Grid | First plan | Made shorter |
|---|---|---|---|
| 100 | 32 × 32, 20% walls | 1 ms, 1.46 times the ways alone | 6 ms, 1.26 times |
| 400 | 32 × 32, 20% walls | 12 ms, 3.5 times | 0.1 s, 3.3 times |
| 1000 | 128 × 128, 10% walls | 65 ms, 1.40 times | about a second, 1.30 times |

Above about three quarters full a grid becomes a sliding puzzle, and the search may give up.

## Trajectory optimisers: smooth paths from rough ones

Between the path planners and the high-rate controllers sit optimisers that turn a rough route into a smooth, collision-free
trajectory. They take the trajectory as an array of waypoints `(steps, dims)` with fixed first and last rows.

```python
discs = np.array([[4.0, 0.2, 1.0], [8.0, -0.6, 1.2], [11.0, 0.5, 0.8]])      # x, y, radius
start, goal, T = np.array([0.0, 0.0]), np.array([14.0, 0.0]), 40
straight = start + np.linspace(0, 1, T)[:, None] * (goal - start)               # runs through the discs

tj = fv.control.trajopt(start, goal, T, discs=discs, margin=0.2)                 # shortest path, margin kept exactly
ch = fv.control.chomp(straight, discs=discs, epsilon=0.8, weight=5.0, eta=4.0, max_iterations=400)  # fast, smooth
gp = fv.control.gpmp2(start, goal, T, 0.35, discs=discs, epsilon=0.6, interpolate=2, max_iterations=100)
print("TrajOpt length", round(tj["length"], 2), "clearance", round(tj["min_distance"], 2))
print("CHOMP smoothness cost", round(ch["smooth_cost"], 2), "GPMP2 clearance", round(gp["min_distance"], 2))
```

| Method | What it does | Needs | On the three-disc test (14 m straight) |
|---|---|---|---|
| `trajopt` | Sequential convex optimisation with an l1 penalty (Schulman et al. 2014): shortest path with a signed-distance margin, may start inside obstacles | a signed distance (or discs) | length 14.9, margin 0.20 exactly, 1.8 s |
| `scp` | The same solver for your own problem: a quadratic objective, nonlinear constraints `g(x) <= 0`, `h(x) = 0` | constraint function (Jacobian optional) | |
| `chomp` | Covariant gradient descent (Ratliff et al. 2009): smooth, very fast | an obstacle cost and its gradient (or discs) | length 16.9, clearance 0.59, 4 ms |
| `stomp` | Noisy smooth copies weighted by their cost (Kalakrishnan et al. 2011): no gradients, any cost | a cost per waypoint | length 16.3, clearance 1.35, 80-140 ms |
| `CMAES` | Evolution strategy with a learned covariance (Hansen 2016): any cost, few variables | a cost function | length 14.9 with 6 control points, 75 ms; with all 76 waypoints free it did not escape the discs |
| `gpmp2` | Planning as inference on a Gaussian-process trajectory (Mukadam et al. 2018): the path is a continuous curve, checked between waypoints | a signed distance | clearance 0.59, 6 ms |

`CMAES` is a general minimiser: `es = fv.control.CMAES(x0, sigma=0.5)`, then `es.ask()` / `es.tell(costs)` or `es.minimize(f)` with
`f` taking a batch `(population, n)`. It is the choice for a handful of parameters (the control points of a spline) and an expensive or
rough cost; with hundreds of variables use CEM or MPPI.

### Minimum-snap trajectories

A flyable path through waypoints for a quadrotor (Mellinger and Kumar 2011): piecewise polynomials that minimise snap, passing through every waypoint with continuous
derivatives.

```python
wp = np.array([[0, 0, 0], [2, 1, 1], [4, -1, 2], [6, 0, 1.0]])
times = fv.control.allocate_times(wp, v_max=2.0, a_max=1.5)                      # a trapezoid per segment
traj = fv.control.min_snap(wp, times)                                           # order=4: snap; 3: jerk; 2: acceleration
slower, factor = fv.control.scale_to_limits(traj, v_max=1.6, a_max=1.5)          # exact time stretch
faster = fv.control.optimize_times(wp, times, time_weight=5.0)                   # trade smoothness against time
print(round(traj.max_norm(1), 2), round(slower.max_norm(1), 2), traj.sample(0.1).shape, traj.evaluate(1.0, 2).round(2))
```

### Learning-based MPC

Plan in a model learned from data. `fv.rl.Dynamics` is an ensemble of networks that predict the next state; give it to MPPI as the
model. With `physics` (your own step function) the network learns only the residual, which needs far less data and keeps the
physics where there is none.

```python
def physics(x, u, dt):                       # what you believe: no drag
    x = np.asarray(x).copy()
    x[:, 2:] += np.asarray(u) * dt
    x[:, :2] += x[:, 2:] * dt
    return x

def real(x, u, dt=0.1):                      # what really happens: a drag the planner does not know
    x = np.atleast_2d(x).copy()
    x[:, 2:] = (1 - 0.4 * dt) * x[:, 2:] + np.atleast_2d(u) * dt
    x[:, :2] += x[:, 2:] * dt
    return x

rng = np.random.default_rng(0)
X, U = rng.uniform(-3, 3, (600, 4)), rng.uniform(-1, 1, (600, 2))
dyn = fv.rl.Dynamics(4, 0, [-1.0, -1.0], [1.0, 1.0], ensemble=3, lr=3e-3, batch_size=128, seed=1)
fv.control.add_rows(dyn, X, U, real(X, U), physics=physics, dt=0.1)             # trains on the residual
for _ in range(8):
    dyn.fit(10)
step = fv.control.learned_step(dyn, physics=physics, dt=0.1)
m = fv.control.MPPI(step, state_dim=4, control_dim=2, pos_dims=2, horizon=20, dt=0.1, samples=128,
                    sigma=[0.6, 0.6], u_min=[-1, -1], u_max=[1, 1], seed=2)
m.set_costs(goal=1.0, goal_terminal=5.0)
m.set_goals([[4.0, 3.0]])
print(m.plan(np.zeros(4)).round(2))
```

## Many good solutions instead of one: MAP-Elites

An optimiser returns its one best answer. `fv.control.MapElites` (Mouret and Clune, 2015) keeps the best answer of every kind: you say which traits tell solutions
apart, it cuts the space of traits into cells and fills each with the best solution it finds there. You judge the candidates, so anything can be searched: gaits, wing
shapes, parameters of a controller.

```python
J = 8                                                          # an arm of eight joints; the kind: where its hand is
def hand(x, stuck=None):
    turn = np.pi * np.asarray(x)
    if stuck:
        turn[:, stuck[0]] = stuck[1]                           # (joint, angle): this one no longer moves
    turn = np.cumsum(turn, 1)
    return np.stack([np.cos(turn).mean(1), np.sin(turn).mean(1)], 1)

arm = fv.control.MapElites(low=[-1.0] * J, high=[1.0] * J, traits_low=[-1, -1], traits_high=[1, 1], cells=[40, 40], seed=1)
while arm.judged < 100_000:
    x = arm.ask(1000)
    arm.tell(x, scores=-np.std(x, 1), traits=hand(x))          # the best way bends all joints alike
print(f"{arm.filled} of {arm.cells} cells filled; the arm can reach about {1600 * np.pi / 4:.0f}")
```

`way="cma"` lets several covariance-matrix searches fill the map; `centres=300` replaces the grid by that many cells, for any number of traits.

**When something breaks**, such a map is a list of things to try. `fv.control.TrialAndError` (Cully et al., Nature 2015) starts from what the map promises, tries one solution in
the real world, learns how far the promise was off for solutions like it, and picks the next:

```python
goal, damage = np.array([0.3, -0.4]), (2, np.pi / 3)           # the third joint is stuck, and nobody tells the arm
ways = np.asarray(arm.solutions)
def miss(row):
    return float(np.hypot(*(hand(ways[row:row + 1], damage)[0] - goal)))

promise = -np.hypot(*(np.asarray(arm.traits) - goal).T)
search = fv.control.TrialAndError(arm.traits, promise, low=[-1, -1], high=[1, 1], reach=0.1, explore=0.5, noise=0.01)
first = miss(int(promise.argmax()))
while search.trials < 40 and (search.trials == 0 or search.best_score < -0.05):
    row = search.next()
    search.tell(row, -miss(row))
print(f"the hand misses by {first:.2f} at first and by {-search.best_score:.2f} after {search.trials} trials")
```
