# fosvirta.rl

Reinforcement learning: agents, action spaces, built-in environments, wrappers and tools for comparing runs.

```python
from fosvirta import rl
```

| name | summary |
|---|---|
| [`ActionSpace`](#actionspace) | What an agent controls: made with Discrete(n) for n choices or Box(low, high) for continuous controls. |
| [`Agent`](#agent) | Agent(algorithm, observation_size, action_space, n_envs=1, hidden=None, actor_hidden=None, critic_hidden=None, activation='relu', \*\*options). |
| [`Env`](#env) | A built-in environment (gymnasium-style reset / step). |
| [`PyFrameStack`](#pyframestack) | The last k observations of a Python environment (see FrameStack). |
| [`VecEnv`](#vecenv) | A batched environment: n_envs environments that step together in one call. |
| [`WrappedEnv`](#wrappedenv) | A Python environment behind a Shield or a Residual: reset / step like the original, plus action_masks() / action_bias() that Agent.train reads. |
| [`BatchEnv`](#batchenv) | A batched environment written in Python (numpy): reset(indices, seeds) returns the first observations of the listed environments, shape (len(indices),... |
| [`Box`](#box) | Continuous actions, one value per dimension in [low, high] (scalars with shape=n, or lists): e.g. Box([-1, 0], [1, 1]) for steering and throttle. |
| [`CartPole`](#cartpole) | Balance a pole on a cart: 4 observations, Discrete(2), reward 1 per step. |
| [`Discrete`](#discrete) | n choices: actions are integers 0..n-1. |
| [`FrameStack`](#framestack) | The last k observations of env (built-in or Python) as one (k, observation_size) sequence, zeros before the episode start: give the agent... |
| [`GridNavigation`](#gridnavigation) | Robots on 2D maps (obstacles, rooms, caves, maze or open) must reach a goal: a batched environment built from fosvirta.sim, so training runs without... |
| [`Navigation`](#navigation) | A vehicle in 2 or 3 dimensions reaches a goal among obstacles: observations = goal offset, velocity and `sensors` range finders (2\*dims + sensors values);... |
| [`Pendulum`](#pendulum) | Swing a pendulum up: 3 observations, Box([-2], [2]) torque. |
| [`Residual`](#residual) | A residual policy: base(obs) is a hand-written controller (continuous: the action; discrete: the action index) and the agent learns a correction. |
| [`Shield`](#shield) | A safety shield on a discrete-action environment: barrier(obs) returns (h_now, h_next per action) of a barrier h >= 0 when safe; only actions with h_next >=... |
| [`cbf_mask`](#cbf_mask) | Control-barrier action mask: h_now (n rows, or a scalar) is a barrier h(x) >= 0 when safe (e.g. clearance - margin), h_next (n x actions) its prediction... |
| [`load`](#load) | Load a saved Agent. |
| [`measure_speed`](#measure_speed) | Training speed in environment steps per second (after the replay warm-up): to size step budgets that fit a time budget. |
| [`student_t_quantile`](#student_t_quantile) | The q-quantile of Student's t distribution. |
| [`summarize`](#summarize) | Mean, sample standard deviation and Student-t confidence interval of the mean (e.g. one score per training seed). |
| [`train_parallel`](#train_parallel) | Train independent runs at the same time, each on one thread (no oversubscription), on a built-in Env or a copyable VecEnv (GridNavigation; each run gets its... |

## ActionSpace

What an agent controls: made with Discrete(n) for n choices or Box(low, high) for continuous controls.

**Attributes**

| name | type | description |
|---|---|---|
| `dim` | `int` | Number of action dimensions. |
| `discrete` | `bool` | True for discrete actions. |
| `high` | `list[float]` | Upper bound of each action dimension. |
| `low` | `list[float]` | Lower bound of each action dimension. |
| `n` | `int` | Number of discrete actions. |

## Agent

```python
Agent(algorithm: str, observation_size: object, action_space: fosvirta.rl.ActionSpace, n_envs: int = 1, hidden: object | None = None, actor_hidden: object | None = None, critic_hidden: object | None = None, activation: str = 'relu', **options) -> None
```

Agent(algorithm, observation_size, action_space, n_envs=1, hidden=None, actor_hidden=None, critic_hidden=None, activation='relu', \*\*options).

Loop: a = agent.act(obs); obs2, r, terminated, truncated = env.step(a); agent.observe(r, obs2, terminated, truncated); learning happens inside observe(). With n_envs > 1 every argument has one row per environment. Or agent.train(env, steps) for a gymnasium-style environment (or a list of n_envs of them).

Options (all algorithms): gamma, seed, num_threads, lr, optimizer / actor_optimizer / critic_optimizer (fosvirta.nn optimizers or names), max_grad_norm, normalize_obs, obs_clip, reward_scale. Replay: buffer_size, batch_size, learning_starts, train_every, gradient_steps, n_step, prioritized, per_alpha, per_beta, per_beta_steps, td_loss. Value-based: double_q, dueling, distribution ('none', 'quantile', 'categorical'), quantiles, atoms, v_min, v_max, cvar, exploration ('epsilon', 'boltzmann', 'none'), eps_start, eps_end, eps_decay_steps, temp_start, temp_end, temp_decay_steps, target_update_interval, tau. SAC: init_alpha, auto_alpha, target_entropy, log_std_min, log_std_max. TD3/DDPG: policy_delay, explore_noise, target_noise, noise_clip. PPO/A2C: n_steps, epochs, minibatch_size, gae_lambda, clip_range, ent_coef, vf_coef, normalize_advantages, init_log_std, tanh_mean, target_kl. Priors: explore_probs (discrete: probabilities of random actions), init_action (continuous: the untrained mean action).

**Attributes**

| name | type | description |
|---|---|---|
| `action_space` | `fosvirta.rl.ActionSpace` | The action space the agent acts in. |
| `algorithm` | `str` | Name of the algorithm. |
| `episode_returns` | `list[float]` | Return of every finished training episode, in order. |
| `n_envs` | `int` | Number of environments stepped together. |
| `observation_shape` | `list[int]` | Shape of one observation. |
| `observation_size` | `int` | Size (or shape) of one observation. |
| `stats` | `dict` | Training counters and recent averages, as a dict. |
| `training` |  | False: no learning and greedy actions (testing a trained agent). |

### Agent.act

```python
act(obs: object, explore: bool = True, mask: object | None = None, bias: object | None = None) -> object
```

Actions for the observations (one row per environment): an int / int array (Discrete) or floats in [low, high] (Box). explore=False: the greedy policy, nothing is recorded, and any number of rows is accepted (e.g. evaluate 8 robots with an agent trained on 16). Discrete only: mask (n_envs x n, truthy = allowed) restricts the choice (exploration included), bias (n_envs x n) is added to the Q-values / logits (residual policies).

### Agent.evaluate

```python
evaluate(env: object, episodes: int = 10, seed: int = 12345) -> float
```

Mean return of greedy episodes.

### Agent.export_cpp

```python
export_cpp(path: str, namespace: str = 'fosvirta_policy', weights: str = 'float32') -> str
```

The greedy policy as one self-contained header file (no heap, no exceptions, no standard library): &lt;namespace>::act(obs) (discrete; an optional mask of allowed actions as a second argument) or act(obs, action) (continuous), and values(obs, out, ws). For flight computers, microcontrollers, game engines. weights='int8' stores the weight matrices in a quarter of the space (one scale per output). Returns the path written.

### Agent.export_onnx

```python
export_onnx(path: str, weights: str = 'float32', mask: bool = False) -> str
```

The greedy policy as an ONNX file (opset 17): input 'obs' (batch, \*observation_shape) (and with mask=True 'mask' (batch, actions), nonzero = allowed); outputs 'values' (as values()) and 'action' (int64 indices, or the action in the environment's units). weights: 'float32', 'float16' (half the size) or 'int8' (a quarter). Returns the path.

### Agent.export_web

```python
export_web(path: str) -> list
```

The greedy policy (act(obs, explore=False)) for the browser: path 'agent.json' writes the networks, the observation normalization and the action rule, and fosvirta-web.js next to them (fosvirta.fromJSON(json).act(observation)); 'agent.js' writes one script (fosvirta.model). Returns the paths written.

### Agent.observe

```python
observe(reward: object, next_obs: object, terminated: object, truncated: object = False, next_mask: object | None = None, next_bias: object | None = None) -> None
```

The outcome of the last act(): reward, next observation (the final one when the episode ended), terminated (the episode really ended: crash, goal) and truncated (cut by a time limit). Learns when it is due. next_mask / next_bias: those of next_obs (discrete), so that learning respects them (targets and losses over the allowed actions).

### Agent.reset_envs

```python
reset_envs() -> None
```

Forget pending transitions (environments reset outside the loop).

### Agent.save

```python
save(path: str, include_replay: bool = False) -> None
```

Save the networks, settings, observation statistics and counters; include_replay: also the replay memory (resume training exactly; the file holds every stored transition).

### Agent.to_cpp

```python
to_cpp(namespace: str = 'fosvirta_policy', weights: str = 'float32') -> str
```

The header of export_cpp, as a string.

### Agent.to_onnx

```python
to_onnx(weights: str = 'float32', mask: bool = False) -> bytes
```

The .onnx file of export_onnx, as bytes.

### Agent.to_web_json

```python
to_web_json() -> str
```

The JSON of export_web, as a string.

### Agent.train

```python
train(env: object, total_steps: int, callback: object | None = None, eval_every: int = 0, eval_episodes: int = 5, keep_best: bool = True, eval_env: object | None = None) -> dict
```

Train for total_steps environment steps on a built-in environment, a batched VecEnv (GridNavigation, BatchEnv: n_envs must match), a gymnasium-style environment (reset() -> obs or (obs, info); step(a) -> (obs, reward, terminated, truncated, info) or (obs, reward, done, info)) or a list of n_envs of them. callback(stats) after every episode; returning False stops. eval_every > 0: evaluate the greedy policy every that many steps (eval_episodes episodes, on eval_env or env) and, with keep_best, end with the best evaluated weights. Returns the stats (with 'evaluations', 'best_return', 'best_step' when evaluating).

### Agent.values

```python
values(obs: object) -> object
```

Q-values (value-based), action probabilities (discrete policies) or mean actions (continuous policies).

## Env

A built-in environment (gymnasium-style reset / step).

**Attributes**

| name | type | description |
|---|---|---|
| `action_space` | `fosvirta.rl.ActionSpace` | The action space the agent acts in. |
| `observation_size` | `object` | Size (or shape) of one observation. |

### Env.action_bias

```python
action_bias() -> object
```

Preferences added to the agent's for the current observation (None: none).

### Env.action_masks

```python
action_masks() -> object
```

The actions allowed now (a bool array; None: all of them).

### Env.reset

```python
reset(seed: object | None = None) -> tuple
```

### Env.step

```python
step(action: object) -> tuple
```

## PyFrameStack

The last k observations of a Python environment (see FrameStack).

### PyFrameStack.reset

```python
reset(seed: object | None = None) -> tuple
```

### PyFrameStack.step

```python
step(action: object) -> tuple
```

## VecEnv

A batched environment: n_envs environments that step together in one call. Train with Agent(..., n_envs=env.n_envs).train(env, steps); the library resets finished episodes with fresh seeds.

**Attributes**

| name | type | description |
|---|---|---|
| `action_space` | `fosvirta.rl.ActionSpace` | The action space the agent acts in. |
| `goals` |  | GridNavigation: goals (n_envs, 2). |
| `n_envs` | `int` | Number of environments stepped together. |
| `observation_size` | `int` | Size (or shape) of one observation. |
| `outcomes` |  | GridNavigation: how each environment's episode stands, (n_envs,) integers: 0 running, 1 reached the goal, 2 crashed, 3 ran out of time (max_steps). Kept until the environment is reset. |
| `poses` |  | GridNavigation: robot poses (n_envs, 3) as (x, y, heading). |

### VecEnv.map

```python
map(i: int) -> fosvirta.sim.Grid
```

GridNavigation: environment i's map (a fosvirta.sim.Grid).

### VecEnv.reset

```python
reset(seeds: object | None = None) -> object
```

Start a new episode in every environment (seeds: one per environment). Returns (n_envs, observation_size) observations.

### VecEnv.step

```python
step(actions: object) -> tuple
```

Advance every environment one step: (obs, reward, terminated, truncated). Ended episodes are not reset here: call reset, or let Agent.train do it. GridNavigation: an ended environment stands still and returns reward 0 and the same end flags until it is reset.

## WrappedEnv

A Python environment behind a Shield or a Residual: reset / step like the original, plus action_masks() / action_bias() that Agent.train reads.

**Attributes**

| name | type | description |
|---|---|---|
| `action_space` |  | The agent's action space (a residual on a Box: the residual box). |
| `env` |  | The wrapped environment. |

### WrappedEnv.action_bias

```python
action_bias() -> object
```

Preferences added to the agent's (None: none).

### WrappedEnv.action_masks

```python
action_masks() -> object
```

The allowed actions now (None: all).

### WrappedEnv.reset

```python
reset(**kwargs) -> object
```

### WrappedEnv.step

```python
step(action: object) -> object
```

## BatchEnv

```python
BatchEnv(n_envs: int, observation_size: int, action_space: fosvirta.rl.ActionSpace, reset: object, step: object, action_masks: object | None = None) -> fosvirta.rl.VecEnv
```

A batched environment written in Python (numpy): reset(indices, seeds) returns the first observations of the listed environments, shape (len(indices), observation_size); step(actions) advances every environment and returns (obs, reward, terminated, truncated) with one row per environment (actions: integers (n_envs,) for Discrete, floats (n_envs, dim) for Box). One Python call per step for all environments, instead of one per environment. action_masks() (optional, Discrete): the allowed actions of every environment now, shape (n_envs, n).

## Box

```python
Box(low: object, high: object, shape: object | None = None) -> fosvirta.rl.ActionSpace
```

Continuous actions, one value per dimension in [low, high] (scalars with shape=n, or lists): e.g. Box([-1, 0], [1, 1]) for steering and throttle.

## CartPole

```python
CartPole(max_steps: int = 500) -> fosvirta.rl.Env
```

Balance a pole on a cart: 4 observations, Discrete(2), reward 1 per step.

## Discrete

```python
Discrete(n: int) -> fosvirta.rl.ActionSpace
```

n choices: actions are integers 0..n-1.

## FrameStack

```python
FrameStack(env: object, k: int) -> object
```

The last k observations of env (built-in or Python) as one (k, observation_size) sequence, zeros before the episode start: give the agent observation_size=(k, n) and LSTM / GRU layers for memory.

## GridNavigation

```python
GridNavigation(n_envs: int = 16, map: str = 'obstacles', size: int = 40, obstacles: int = 14, new_map_each_episode: bool = True, map_seed: int = 7, rays: int = 16, max_range: float = 8.0, radius: float = 0.5, dt: float = 0.10000000149011612, max_speed: float = 3.0, max_turn: float = 3.0, goal_radius: float = 1.0, min_goal_distance: float = 8.0, max_steps: int = 400, continuous: bool = False, crash_ends: bool = True, path_progress: bool = False, goal_reward: float = 10.0, crash_penalty: float = 5.0, step_penalty: float = 0.009999999776482582, threads: int = 0) -> fosvirta.rl.VecEnv
```

Robots on 2D maps (obstacles, rooms, caves, maze or open) must reach a goal: a batched environment built from fosvirta.sim, so training runs without Python in the loop. Observations (rays + 4): LiDAR / max_range, goal distance / size, sin and cos of the goal's bearing, steps / max_steps. Actions: 5 moves (ahead, ahead-left, ahead-right, turn left, turn right) or continuous (turn, speed) in [-1, 1] x [0, 1]. Reward: progress to the goal (straight, or along the shortest path with path_progress) - step_penalty, + goal_reward, - crash_penalty (a crash ends the episode when crash_ends). outcomes tells reached, crashed and timed out apart. Ended environments are not reset automatically: they stand still with reward 0 until reset (Agent.train resets them). size is the map side in cells for every map type (a maze is padded with wall to it); rooms are joined by corridors at least 2 cells and the robot's diameter wide.

## Navigation

```python
Navigation(dims: int = 2, sensors: int = 8, obstacles: int = 6, continuous: bool = True, seconds: float = 20.0, dt: float = 0.1) -> fosvirta.rl.Env
```

A vehicle in 2 or 3 dimensions reaches a goal among obstacles: observations = goal offset, velocity and `sensors` range finders (2\*dims + sensors values); actions = acceleration per axis (continuous) or 2\*dims+1 choices; episodes of at most `seconds` simulated at `dt`.

## Pendulum

```python
Pendulum(max_steps: int = 200) -> fosvirta.rl.Env
```

Swing a pendulum up: 3 observations, Box([-2], [2]) torque.

## Residual

```python
Residual(env: object, base: object, weight: object = 1.0, watch: object | None = None, near: float = 0.0, far: float = 1.0, weight_near: float = 0.0, scale: float = 1.0, action_space: object | None = None) -> object
```

A residual policy: base(obs) is a hand-written controller (continuous: the action; discrete: the action index) and the agent learns a correction. Box: the environment gets clip(w \* base + residual), the agent acts in env.action_space (+-scale \* half the original box). Discrete: the base's action gets a preference w added to the agent's Q-values / logits. w: weight (a number, or weight(obs)); with watch (observation indices, e.g. rangefinder clearances) it fades from weight (smallest watched value >= far) to weight_near (&lt;= near). Train an Agent with this env's action_space. Value-based agents: bias_mode 'prior' (default) keeps the base's preference throughout training and departs from it where the learned advantage is larger (size w like the Q-value differences between actions, e.g. 1-2 on CartPole; too large and the agent never departs); 'residual' only gives a head start (Q = network + bias) and can fall below the base.

## Shield

```python
Shield(env: object, barrier: object, alpha: float = 0.6, action_space: object | None = None) -> object
```

A safety shield on a discrete-action environment: barrier(obs) returns (h_now, h_next per action) of a barrier h >= 0 when safe; only actions with h_next >= (1 - alpha) \* h_now are allowed (see cbf_mask). The agent never takes another, exploring included, and learns with the mask. A built-in env stays a fosvirta.rl.Env; a Python env becomes a WrappedEnv.

## cbf_mask

```python
cbf_mask(h_now: object, h_next: object, alpha: float = 0.6, legal: object | None = None) -> object
```

Control-barrier action mask: h_now (n rows, or a scalar) is a barrier h(x) >= 0 when safe (e.g. clearance - margin), h_next (n x actions) its prediction after each action. An action is allowed when h_next >= (1 - alpha) \* h_now; a row where none is keeps the least unsafe one(s). legal: the environment's own mask (the shield only removes from it). Returns a bool array.

## load

```python
load(path: str) -> object
```

Load a saved Agent.

## measure_speed

```python
measure_speed(env: object, algorithm: str, seconds: float = 2.0, **options) -> float
```

Training speed in environment steps per second (after the replay warm-up): to size step budgets that fit a time budget. env: a built-in Env, or a batched environment (GridNavigation, BatchEnv; every row counts as a step, and the agent is built with n_envs=env.n_envs).

## student_t_quantile

```python
student_t_quantile(q: float, df: float) -> float
```

The q-quantile of Student's t distribution.

## summarize

```python
summarize(values: Sequence[float], confidence: float = 0.95) -> dict
```

Mean, sample standard deviation and Student-t confidence interval of the mean (e.g. one score per training seed).

## train_parallel

```python
train_parallel(env: object, runs: list, threads: int = 0, time_limit: float = 0.0) -> list
```

Train independent runs at the same time, each on one thread (no oversubscription), on a built-in Env or a copyable VecEnv (GridNavigation; each run gets its own copy with the run's n_envs, default env.n_envs): runs is a list of dicts with 'algorithm', 'steps', optional 'name', 'seed', 'n_envs', 'hidden', eval_every / eval_episodes / keep_best / time_limit and any Agent option. Runs start in list order (put the slowest first). time_limit: seconds for the whole set; runs still going stop and keep what they learned. Returns one dict per run: name, seed, agent, error, stats, evaluations, best_return, timed_out, seconds.
