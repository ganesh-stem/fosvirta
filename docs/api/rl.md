# fosvirta.rl

Reinforcement learning: agents, action spaces, built-in environments, wrappers and tools for comparing runs.

```python
from fosvirta import rl
```

| name | summary |
|---|---|
| [`ActionSpace`](#actionspace) | What an agent controls: made with Discrete(n) for n choices or Box(low, high) for continuous controls. |
| [`Agent`](#agent) | Agent(algorithm, observation_size, action_space, n_envs=1, hidden=None, actor_hidden=None, critic_hidden=None, activation='relu', \*\*options). |
| [`ArsPolicy`](#arspolicy) | A linear policy from rl.ars: a = weights . |
| [`Dreamer`](#dreamer) | A Dreamer-style agent (after Hafner et al., ICLR 2020 and 2023): a recurrent world model (encoder, LSTM state, decoder, reward, termination and... |
| [`Dynamics`](#dynamics) | A learned model of the environment for model-based RL (MBPO, Janner et al., NeurIPS 2019; the ensemble of PETS, Chua et al., NeurIPS 2018): an ensemble of... |
| [`Env`](#env) | A built-in environment (gymnasium-style reset / step). |
| [`Gaifo`](#gaifo) | The discriminator of Generative Adversarial Imitation from Observation (Torabi et al., 2018): imitation when the demonstrations have no actions. |
| [`Gail`](#gail) | The discriminator of Generative Adversarial Imitation Learning (Ho and Ermon, NeurIPS 2016): set_expert(obs, action) with a demonstrator's rows, reward(obs,... |
| [`HerRecorder`](#herrecorder) | Hindsight Experience Replay for any goal-reaching task (Andrychowicz et al., NeurIPS 2017): feed it every step of your environments; at the end of an... |
| [`Icm`](#icm) | Intrinsic Curiosity Module (Pathak et al., ICML 2017): an exploration bonus for transitions the agent cannot yet predict, measured in features learned by an... |
| [`Impala`](#impala) | IMPALA-style actor-critic with V-trace (Espeholt et al., ICML 2018) for discrete actions: rows may come from several actors and from older policy versions,... |
| [`Iql`](#iql) | Implicit Q-Learning (Kostrikov et al., ICLR 2022) for continuous actions, from a fixed dataset: add rows, train, act. |
| [`LevelReplay`](#levelreplay) | Which of many levels (maps, seeds) to practise in: goes back to those with most left to learn and to those not seen for long (prioritized level replay, ICML... |
| [`Maddpg`](#maddpg) | MADDPG (Lowe et al., NeurIPS 2017): several agents with continuous actions, each with its own actor (from its own observation) and its own centralized... |
| [`Mappo`](#mappo) | MAPPO (Yu et al., NeurIPS 2022): PPO for a team of agents with discrete actions. |
| [`Mpo`](#mpo) | MPO (Abdolmaleki et al., ICLR 2018): an off-policy actor-critic for continuous actions. |
| [`MuZero`](#muzero) | MuZero (Schrittwieser et al., Nature 2020) for discrete actions and one agent: a learned latent model (representation, dynamics, prediction networks)... |
| [`Pqn`](#pqn) | PQN (Gallici et al., ICLR 2025): Q-learning for discrete actions without a replay memory and without a target network. |
| [`PyFrameStack`](#pyframestack) | The last k observations of a Python environment (see FrameStack). |
| [`Qmix`](#qmix) | QMIX (Rashid et al., ICML 2018): cooperative multi-agent learning with discrete actions and one team reward. |
| [`R2d2`](#r2d2) | R2D2 (Kapturowski et al., ICLR 2019): a DQN whose Q-function is an LSTM, trained from a replay of sequences with their stored hidden state, a burn-in that... |
| [`RecurrentPpo`](#recurrentppo) | PPO with an LSTM policy and value function (discrete actions) trained by truncated backpropagation through time from stored states. |
| [`Rnd`](#rnd) | Random Network Distillation (Burda et al., ICLR 2019): an exploration bonus for any loop. |
| [`Trpo`](#trpo) | TRPO (Schulman et al., ICML 2015) with GAE: policy steps as large as possible while the mean KL between the old and the new policy stays below max_kl... |
| [`VMpo`](#vmpo) | V-MPO (Song et al., ICLR 2020): on-policy maximum a posteriori policy optimisation. |
| [`VecEnv`](#vecenv) | A batched environment: n_envs environments that step together in one call. |
| [`WideningConditions`](#wideningconditions) | Conditions to practise in (masses, winds, sensor noise), that spread by themselves as far as the agent still succeeds often enough (DORAEMON, ICLR 2024). |
| [`WrappedEnv`](#wrappedenv) | A Python environment behind a Shield or a Residual: reset / step like the original, plus action_masks() / action_bias() that Agent.train reads. |
| [`AuvInCurrent`](#auvincurrent) | A small thruster-driven underwater vehicle must reach a goal through a current: a batched environment. |
| [`BatchEnv`](#batchenv) | A batched environment written in Python (numpy): reset(indices, seeds) returns the first observations of the listed environments, shape (len(indices),... |
| [`BoatInWaves`](#boatinwaves) | A small twin-thruster boat must reach a goal across a wind-driven sea: a batched environment built from fosvirta.sim (the JONSWAP sea, its Stokes drift... |
| [`Box`](#box) | Continuous actions, one value per dimension in [low, high] (scalars with shape=n, or lists): e.g. Box([-1, 0], [1, 1]) for steering and throttle. |
| [`CartPole`](#cartpole) | Balance a pole on a cart: 4 observations, Discrete(2), reward 1 per step. |
| [`Discrete`](#discrete) | n choices: actions are integers 0..n-1. |
| [`DroneInWind`](#droneinwind) | A quadrotor must reach a goal in the air through wind and turbulence: a batched environment built from fosvirta.sim's air (log wind profile, Dryden... |
| [`FrameStack`](#framestack) | The last k observations of env (built-in or Python) as one (k, observation_size) sequence, zeros before the episode start: give the agent... |
| [`GridNavigation`](#gridnavigation) | Robots on 2D maps (obstacles, rooms, caves, maze or open) must reach a goal: a batched environment built from fosvirta.sim, so training runs without... |
| [`Navigation`](#navigation) | A vehicle in 2 or 3 dimensions reaches a goal among obstacles: observations = goal offset, velocity and `sensors` range finders (2\*dims + sensors values);... |
| [`Pendulum`](#pendulum) | Swing a pendulum up: 3 observations, Box([-2], [2]) torque. |
| [`Residual`](#residual) | A residual policy: base(obs) is a hand-written controller (continuous: the action; discrete: the action index) and the agent learns a correction. |
| [`Shield`](#shield) | A safety shield on a discrete-action environment: barrier(obs) returns (h_now, h_next per action) of a barrier h >= 0 when safe; only actions with h_next >=... |
| [`WithFaults`](#withfaults) | A copy of a batched environment (VecEnv) whose sensors and actuators break: faults are fosvirta.sim.Fault objects with effects on the ports 'observation'... |
| [`ars`](#ars) | Augmented Random Search (Mania et al., NeurIPS 2018, V2-t): a linear policy improved without gradients on a batched environment (BatchEnv or a built-in one). |
| [`cbf_mask`](#cbf_mask) | Control-barrier action mask: h_now (n rows, or a scalar) is a barrier h(x) >= 0 when safe (e.g. clearance - margin), h_next (n x actions) its prediction... |
| [`cem_rl`](#cem_rl) | CEM-RL (Pourchot and Sigaud, ICLR 2019): a cross-entropy search over the weights of a td3 or ddpg agent's actor, half of every generation improved by the... |
| [`load`](#load) | Load a saved Agent. |
| [`measure_speed`](#measure_speed) | Training speed in environment steps per second (after the replay warm-up): to size step budgets that fit a time budget. |
| [`student_t_quantile`](#student_t_quantile) | The q-quantile of Student's t distribution. |
| [`summarize`](#summarize) | Mean, sample standard deviation and Student-t confidence interval of the mean (e.g. one score per training seed). |
| [`train_her`](#train_her) | Train an off-policy agent (sac, td3, ddpg, the dqn family) with Hindsight Experience Replay on a batched environment: the observation holds the desired goal... |
| [`train_parallel`](#train_parallel) | Train independent runs at the same time, each on one thread (no oversubscription), on a built-in Env or a copyable VecEnv (GridNavigation; each run gets its... |
| [`vtrace`](#vtrace) | IMPALA's V-trace (Espeholt et al., ICML 2018) for one stream of n steps: log_rho = log pi(a\|x) - log mu(a\|x), values = V(x_t), next_values = V(x_{t+1}) (0... |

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
| `replay_size` |  | Transitions in the replay memory. |
| `stats` | `dict` | Training counters and recent averages, as a dict. |
| `training` |  | False: no learning and greedy actions (testing a trained agent). |

### Agent.act

```python
act(obs: object, explore: bool = True, mask: object | None = None, bias: object | None = None) -> object
```

Actions for the observations (one row per environment): an int / int array (Discrete) or floats in [low, high] (Box). explore=False: the greedy policy, nothing is recorded, and any number of rows is accepted (e.g. evaluate 8 robots with an agent trained on 16). Discrete only: mask (n_envs x n, truthy = allowed) restricts the choice (exploration included), bias (n_envs x n) is added to the Q-values / logits (residual policies).

### Agent.add_transitions

```python
add_transitions(obs: object, action: object, reward: object, next_obs: object, terminated: object, discount: object | None = None) -> None
```

Put rows (obs, action, reward, next_obs, terminated) into the replay memory of an off-policy agent without acting: demonstrations, a logged dataset, goals relabelled in hindsight, rollouts of a learned model. action: the index (discrete) or the vector in the environment's units. discount: the discount after each row (default gamma, 0 when terminated; gamma \*\* n for an n-step return). Nothing is learned: call learn().

### Agent.behaviour_clone

```python
behaviour_clone(obs: object, action: object, epochs: int = 10, batch_size: int = 0) -> float
```

Imitation: train the policy on (obs, action) rows of a demonstrator (supervised: cross-entropy for discrete actions, squared error of the mean action for continuous), epochs passes in shuffled batches. Works for every algorithm. Returns the loss of the last epoch. For DAgger, loop: act, label the visited states with the expert, add them, call again.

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

### Agent.learn

```python
learn(gradient_steps: int = 1) -> int
```

Gradient steps on the replay memory (off-policy agents), as the training loop does; nothing until it holds a batch. Returns the steps done.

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

## ArsPolicy

A linear policy from rl.ars: a = weights . ((obs - mean) / std), clipped and mapped to the action bounds (continuous) or the argmax (discrete).

**Attributes**

| name | type | description |
|---|---|---|
| `mean` | `list[float]` |  |
| `std` | `list[float]` |  |
| `weights` | `object` |  |

### ArsPolicy.act

```python
act(obs: object) -> object
```

Actions for n rows of observations (n x action dimension; discrete: n x 1 indices).

### ArsPolicy.evaluate

```python
evaluate(env: fosvirta.rl.VecEnv, episodes: int = 10, seed: int = 12345, max_steps: int = 1000) -> float
```

Mean return over episodes played on a batched environment.

## Dreamer

```python
Dreamer(observation_size: int, n_actions: int = 0, action_dim: int = 0, embed_dim: int = 32, lstm_units: int = 64, hidden: object | None = None, seq_len: int = 16, burn_in: int = 2, batch_size: int = 16, horizon: int = 12, gamma: float = 0.97, lam: float = 0.95, model_lr: float = 0.001, actor_lr: float = 0.0003, critic_lr: float = 0.001, entropy: float = 0.001, max_grad_norm: float = 10.0, log_std_init: float = -0.5, buffer_size: int = 50000, seed: int = 0, num_threads: int = 1) -> None
```

A Dreamer-style agent (after Hafner et al., ICLR 2020 and 2023): a recurrent world model (encoder, LSTM state, decoder, reward, termination and next-embedding heads) learned from experience, and an actor and a critic trained on imagined rollouts in it (lambda-returns, REINFORCE on normalised returns). The latent state is deterministic (no stochastic latent, no KL), see the docs. The model state of each environment is a row of `state` (shape n x state_size, float32, zeros at an episode's start), updated in place by act(). Discrete actions (n_actions) or continuous ones (action_dim, units of [-1, 1]; act returns raw samples, clip them).

**Attributes**

| name | type | description |
|---|---|---|
| `episodes` |  | Closed episodes kept. |
| `state_size` |  | Floats of model state per environment (h, c and the previous action). |
| `steps_stored` |  | Steps stored. |

### Dreamer.act

```python
act(obs: object, state: ndarray[dtype=float32, order='C', device='cpu'], explore: bool = True) -> object
```

Actions for n environments (discrete: n integers; continuous: n x action_dim raw samples, the mean when explore=False). Updates `state` in place.

### Dreamer.end_episode

```python
end_episode() -> None
```

Close the current episode (call it when a time limit cut it; terminated episodes close themselves).

### Dreamer.imagine

```python
imagine(obs: object, state: ndarray[dtype=float32, order='C', device='cpu'], actions: object) -> tuple
```

Predicted rewards and termination probabilities of a sequence of actions imagined in the world model from one observation and its state (not changed).

### Dreamer.learn

```python
learn(steps: int = 1) -> dict
```

Gradient steps (a world-model update, then an actor-critic update on imagined rollouts); none until an episode is stored. Returns the last step's losses.

### Dreamer.observe

```python
observe(obs: object, action: object, reward: float, terminated: bool = False) -> None
```

One step of the current episode (one environment): the observation you acted on, the action, the reward you received, whether the episode terminated after it (a terminated episode is closed).

### Dreamer.value

```python
value(obs: object, state: ndarray[dtype=float32, order='C', device='cpu']) -> float
```

The critic's value after seeing obs from `state` (not changed).

## Dynamics

```python
Dynamics(observation_size: int, n_actions: int = 0, action_low: Sequence[float] = [], action_high: Sequence[float] = [], ensemble: int = 5, hidden: object | None = None, lr: float = 0.001, batch_size: int = 256, predict_reward: bool = True, seed: int = 0, num_threads: int = 1) -> None
```

A learned model of the environment for model-based RL (MBPO, Janner et al., NeurIPS 2019; the ensemble of PETS, Chua et al., NeurIPS 2018): an ensemble of networks predicting the next observation and the reward from (observation, action). add(...) real rows, fit(), predict(...) one step, or rollout(...) short episodes with your own policy and put the rows into an off-policy agent with agent.add_transitions.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Rows stored. |

### Dynamics.add

```python
add(obs: object, action: object, reward: object, next_obs: object) -> None
```

### Dynamics.fit

```python
fit(epochs: int = 1) -> float
```

Passes of every member over the rows; returns the mean squared error (standardized) of the last pass.

### Dynamics.predict

```python
predict(obs: object, action: object, member: int = -1) -> dict
```

One step: a dict with next_obs, reward and disagreement (the spread of the members' predictions: large where the model has not seen data). member -1: a random member per row; -2: the mean.

### Dynamics.rollout

```python
rollout(start_obs: object, policy: object, horizon: int = 5, terminated: object | None = None) -> dict
```

Rollouts of `horizon` steps in the model from each start observation: policy(obs) returns one action row per observation row; terminated(next_obs) (optional) returns 1 where the episode ends. Returns the rows (obs, action, reward, next_obs, terminated) of every step, to give to agent.add_transitions.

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

## Gaifo

```python
Gaifo(observation_size: int, hidden: object | None = None, reward_form: str = 'gail', lr: float = 0.0003, batch_size: int = 256, normalize_obs: bool = True, difference_only: bool = False, seed: int = 0, num_threads: int = 1) -> None
```

The discriminator of Generative Adversarial Imitation from Observation (Torabi et al., 2018): imitation when the demonstrations have no actions. set_expert(obs, next_obs) with the demonstrator's consecutive observation pairs, reward(obs, next_obs) is the reward to give your own agent (any algorithm, any loop) instead of the environment's, and update(obs, next_obs) trains the discriminator on the agent's recent transitions against the expert's.

### Gaifo.probability

```python
probability(obs: object, next_obs: object) -> object
```

The probability that each transition is the demonstrator's.

### Gaifo.reward

```python
reward(obs: object, next_obs: object) -> object
```

The imitation reward of each transition.

### Gaifo.set_expert

```python
set_expert(obs: object, next_obs: object) -> None
```

### Gaifo.update

```python
update(obs: object, next_obs: object) -> dict
```

One step on the agent's transitions against a batch of the expert's; returns the loss and the accuracy.

## Gail

```python
Gail(observation_size: int, n_actions: int = 0, action_low: Sequence[float] = [], action_high: Sequence[float] = [], hidden: object | None = None, reward_form: str = 'gail', lr: float = 0.0003, batch_size: int = 256, normalize_obs: bool = True, seed: int = 0, num_threads: int = 1) -> None
```

The discriminator of Generative Adversarial Imitation Learning (Ho and Ermon, NeurIPS 2016): set_expert(obs, action) with a demonstrator's rows, reward(obs, action) is the reward to give your own agent (any algorithm, any loop) instead of the environment's, and update(obs, action) trains the discriminator on the agent's recent rows against the expert's.

### Gail.probability

```python
probability(obs: object, action: object) -> object
```

The probability that each row is the demonstrator's.

### Gail.reward

```python
reward(obs: object, action: object) -> object
```

The imitation reward of each row.

### Gail.set_expert

```python
set_expert(obs: object, action: object) -> None
```

### Gail.update

```python
update(obs: object, action: object) -> dict
```

One step on the agent's rows against a batch of the expert's; returns the loss and the accuracy.

## HerRecorder

```python
HerRecorder(agent: fosvirta.rl.Agent, goal_dim: int, desired_offset: int, achieved_offset: int = 0, k: int = 4, strategy: str = 'future', tolerance: float = 0.05, terminate_on_success: bool = False, relabel_original: bool = False, reward_fn: object | None = None, achieved_fn: object | None = None, seed: int = 0) -> None
```

Hindsight Experience Replay for any goal-reaching task (Andrychowicz et al., NeurIPS 2017): feed it every step of your environments; at the end of an episode it puts the original transitions and k copies of each with a goal the episode did reach (reward recomputed) into the replay memory of an off-policy agent.

**Attributes**

| name | type | description |
|---|---|---|
| `episodes` | `int` |  |

### HerRecorder.reset

```python
reset() -> None
```

Forget unfinished episodes.

### HerRecorder.step

```python
step(obs: object, action: object, reward: object, next_obs: object, terminated: object, truncated: object) -> int
```

One step of every environment (n_envs rows; the same agent): returns how many transitions the call stored in the replay memory.

### HerRecorder.success_rate

```python
success_rate(last: int = 100) -> float
```

Of the last episodes: the final achieved goal was within tolerance of the desired one.

## Icm

```python
Icm(observation_size: int, n_actions: int = 0, action_low: Sequence[float] = [], action_high: Sequence[float] = [], feature_dim: int = 32, hidden: object | None = None, forward_weight: float = 0.2, scale: float = 1.0, lr: float = 0.001, seed: int = 0, num_threads: int = 1) -> None
```

Intrinsic Curiosity Module (Pathak et al., ICML 2017): an exploration bonus for transitions the agent cannot yet predict, measured in features learned by an inverse model so that what the actions cannot influence (noise) does not count as new. Add bonus(obs, action, next_obs) to the reward you give the agent.

### Icm.bonus

```python
bonus(obs: object, action: object, next_obs: object) -> object
```

The bonus of each transition as the model is now; learns nothing.

### Icm.bonus_and_update

```python
bonus_and_update(obs: object, action: object, next_obs: object) -> object
```

The bonus the transitions had before the model saw them, then one gradient step.

### Icm.update

```python
update(obs: object, action: object, next_obs: object) -> dict
```

One gradient step on the transitions; returns the inverse and forward losses.

## Impala

```python
Impala(observation_size: int, n_actions: int, policy_hidden: object | None = None, value_hidden: object | None = None, gamma: float = 0.99, rho_bar: float = 1.0, c_bar: float = 1.0, correct: bool = True, lr_policy: float = 0.0005, lr_value: float = 0.001, ent_coef: float = 0.01, vf_coef: float = 0.5, seed: int = 0, num_threads: int = 1) -> None
```

IMPALA-style actor-critic with V-trace (Espeholt et al., ICML 2018) for discrete actions: rows may come from several actors and from older policy versions, each stored with the log-probability the acting policy gave. add() the rows (each call is its own stream), learn() takes one gradient step on all of them and clears them.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Rows stored since the last learn(). |

### Impala.act

```python
act(obs: object, explore: bool = True) -> tuple
```

Returns (actions, log_probs) for n observations: the log-probabilities an actor stores next to its rows.

### Impala.add

```python
add(obs: object, action: object, log_probs: object, reward: object, next_obs: object, terminated: object, truncated: object) -> None
```

### Impala.learn

```python
learn() -> dict
```

One gradient step on the stored rows (V-trace targets), then clears them. Returns a dict with the losses, the entropy and the mean clipped importance weight.

### Impala.probabilities

```python
probabilities(obs: object) -> object
```

### Impala.value

```python
value(obs: object) -> object
```

## Iql

```python
Iql(observation_size: int, action_low: Sequence[float], action_high: Sequence[float], hidden: object | None = None, gamma: float = 0.99, expectile: float = 0.7, beta: float = 3.0, tau: float = 0.005, lr: float = 0.0003, batch_size: int = 256, normalize_obs: bool = True, seed: int = 0, num_threads: int = 0) -> None
```

Implicit Q-Learning (Kostrikov et al., ICLR 2022) for continuous actions, from a fixed dataset: add rows, train, act. V(s) by expectile regression onto Q of the data's actions, critics by TD through V, the policy by advantage-weighted regression; no action outside the data is ever queried.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Rows stored. |

### Iql.act

```python
act(obs: object) -> object
```

### Iql.add

```python
add(obs: object, action: object, reward: object, next_obs: object, terminated: object) -> None
```

### Iql.train

```python
train(steps: int = 1000) -> dict
```

Gradient steps on random batches of the rows; returns the losses of the last step.

### Iql.value

```python
value(obs: object) -> object
```

## LevelReplay

```python
LevelReplay(levels: int, sharp: float = 10.0, stale: float = 0.1, fresh: float = 0.5, keep: float = 0.0, seed: int = 0) -> None
```

Which of many levels (maps, seeds) to practise in: goes back to those with most left to learn and to those not seen for long (prioritized level replay, ICML 2021).
Loop: level = r.next(), run an episode there, r.tell(level, score) with what is left to learn: e.g. the mean size of the value errors in the episode.
sharp: how strongly the first ranks are preferred. stale: the share of choices by how long a level hasn't been seen. fresh: the chance of a new level.

**Attributes**

| name | type | description |
|---|---|---|
| `chances` |  | Of each seen level to be played again. |
| `seen` | `int` |  |

### LevelReplay.next

```python
next() -> int
```

### LevelReplay.tell

```python
tell(level: int, score: float) -> None
```

## Maddpg

```python
Maddpg(n_agents: int, observation_size: int, state_size: int, action_low: Sequence[float], action_high: Sequence[float], actor_hidden: object | None = None, critic_hidden: object | None = None, gamma: float = 0.95, lr_actor: float = 0.001, lr_critic: float = 0.001, tau: float = 0.01, explore_noise: float = 0.1, batch_size: int = 128, buffer_size: int = 100000, seed: int = 0, num_threads: int = 1, current_policy_partners: bool = True) -> None
```

MADDPG (Lowe et al., NeurIPS 2017): several agents with continuous actions, each with its own actor (from its own observation) and its own centralized critic of the state and every agent's action; every agent can have its own reward (cooperative, competitive or mixed). A row is one joint step.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Joint steps stored. |

### Maddpg.act

```python
act(obs: object, explore: bool = False) -> object
```

Actions (n x n_agents x action_dim) for n joint observations (n x n_agents x observation_size); explore adds Gaussian noise.

### Maddpg.add

```python
add(obs: object, state: object, actions: object, rewards: object, next_obs: object, next_state: object, terminated: object) -> None
```

### Maddpg.learn

```python
learn(steps: int = 1) -> float
```

Gradient steps on random batches of the stored rows (none until a batch is stored); returns the mean critic loss of the last step.

### Maddpg.q_value

```python
q_value(agent: int, state: object, actions: object) -> object
```

Agent i's centralized critic of a state and the joint action.

## Mappo

```python
Mappo(n_agents: int, observation_size: int, state_size: int, n_actions: int, agent_id: bool = True, actor_hidden: object | None = None, critic_hidden: object | None = None, gamma: float = 0.99, gae_lambda: float = 0.95, clip_range: float = 0.2, lr_actor: float = 0.0005, lr_critic: float = 0.0005, ent_coef: float = 0.01, epochs: int = 10, minibatch_size: int = 0, normalize_advantages: bool = True, seed: int = 0, num_threads: int = 1) -> None
```

MAPPO (Yu et al., NeurIPS 2022): PPO for a team of agents with discrete actions. One policy is shared by all agents (own observation, optionally a one-hot agent id), one centralized value function sees the global state, the team gets one reward per step. On-policy: add() the consecutive joint steps, learn() trains on them and clears them.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Joint steps stored since the last learn(). |

### Mappo.act

```python
act(obs: object, explore: bool = True) -> tuple
```

Returns (actions, log_probs), each n x n_agents, for n joint observations (n x n_agents x observation_size). Actions are float arrays of whole numbers.

### Mappo.add

```python
add(obs: object, state: object, actions: object, log_probs: object, reward: object, next_state: object, terminated: object, truncated: object) -> None
```

### Mappo.learn

```python
learn() -> float
```

PPO epochs on the stored rows, then clears them; returns the critic's mean squared error of the last epoch.

### Mappo.probabilities

```python
probabilities(obs: object) -> object
```

Action probabilities, n x n_agents x n_actions.

### Mappo.value

```python
value(state: object) -> object
```

The centralized critic's V(state).

## Mpo

```python
Mpo(observation_size: int, action_low: Sequence[float], action_high: Sequence[float], actor_hidden: object | None = None, critic_hidden: object | None = None, gamma: float = 0.99, lr_actor: float = 0.0003, lr_critic: float = 0.0003, tau: float = 0.005, target_policy_interval: int = 50, n_samples: int = 20, epsilon: float = 0.1, epsilon_kl: float = 0.01, alpha_rate: float = 0.05, init_alpha: float = 1.0, batch_size: int = 128, buffer_size: int = 100000, seed: int = 0, num_threads: int = 1) -> None
```

MPO (Abdolmaleki et al., ICLR 2018): an off-policy actor-critic for continuous actions. E-step: N actions per state from the target policy are weighted by softmax(Q / eta) (eta from the dual); M-step: a Gaussian policy is fit to them by weighted maximum likelihood under a KL bound. Only the critic's values are used, not its gradient.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Transitions stored. |

### Mpo.act

```python
act(obs: object, explore: bool = False) -> object
```

Actions (n x action_dim): the policy's mean, or a Gaussian sample with explore=True.

### Mpo.add

```python
add(obs: object, action: object, reward: object, next_obs: object, terminated: object) -> None
```

### Mpo.learn

```python
learn(steps: int = 1) -> dict
```

Gradient steps on random batches (none until a batch is stored); returns a dict of the last step's critic_loss, eta, alpha, kl, policy_loss and the steps done.

### Mpo.q_value

```python
q_value(obs: object, action: object) -> object
```

The critic's Q(obs, action).

## MuZero

```python
MuZero(observation_size: int, n_actions: int, latent_dim: int = 32, hidden: object | None = None, num_simulations: int = 25, gamma: float = 0.997, c_init: float = 1.25, c_base: float = 19652.0, dirichlet_alpha: float = 0.3, noise_fraction: float = 0.25, temperature: float = 1.0, unroll_steps: int = 5, td_steps: int = 10, batch_size: int = 64, buffer_size: int = 50000, lr: float = 0.001, value_weight: float = 0.25, max_grad_norm: float = 5.0, seed: int = 0, num_threads: int = 1) -> None
```

MuZero (Schrittwieser et al., Nature 2020) for discrete actions and one agent: a learned latent model (representation, dynamics, prediction networks) planned with a Monte-Carlo tree search; trained by unrolling the model along real action sequences against the search's policy, the n-step value and the real rewards. The loop is yours: act(obs) returns (action, policy, value); after stepping the environment call observe(obs, action, reward, policy, value); end_episode(final_obs, terminated) closes an episode; learn(steps) trains.

**Attributes**

| name | type | description |
|---|---|---|
| `episodes` |  | Closed episodes kept. |
| `steps_stored` |  | Steps stored (closed episodes plus the open one). |

### MuZero.act

```python
act(obs: object, explore: bool = True) -> tuple
```

Search from one observation. Returns (action, policy, value): the policy is the search's visit distribution and the value its estimate; pass both to observe().

### MuZero.end_episode

```python
end_episode(final_obs: object | None = None, terminated: bool = True) -> None
```

Close the current episode. final_obs (the observation after the last step) is needed when it was cut by a time limit (terminated=False), to bootstrap its value.

### MuZero.learn

```python
learn(steps: int = 1) -> dict
```

Gradient steps on random positions of the closed episodes (none until some exist); returns the last step's losses.

### MuZero.observe

```python
observe(obs: object, action: int, reward: float, policy: object, value: float) -> None
```

One step of the current episode: the observation you acted on, the action, the reward you received, and the policy and value act() returned.

### MuZero.policy

```python
policy(obs: object) -> object
```

The prediction network's policy probabilities of one observation (no search).

### MuZero.value

```python
value(obs: object) -> float
```

The prediction network's value of one observation (no search).

## Pqn

```python
Pqn(observation_size: int, n_actions: int, n_envs: int = 1, hidden: object | None = None, gamma: float = 0.99, lambda_: float = 0.65, lr: float = 0.001, clip: float = 10.0, epochs: int = 4, batch: int = 128, explore_start: float = 1.0, explore_end: float = 0.05, explore_steps: int = 50000, seed: int = 0, num_threads: int = 1) -> None
```

PQN (Gallici et al., ICLR 2025): Q-learning for discrete actions without a replay memory and without a target network. Many environments step side by side; every few steps learn()
trains on just these rows and forgets them. Layer normalisation keeps it stable, so keep a LayerNorm in `hidden` (as it comes: twice Dense(128), LayerNorm, relu).
n_envs: the rows of each add(), one per environment, always in the same order. lambda_: how far rewards reach back at once. batch: rows per gradient; epochs: times learn() goes
through the rows. explore_start, explore_end, explore_steps: the share of random actions, falling in a straight line over so many rows.

**Attributes**

| name | type | description |
|---|---|---|
| `explore_share` |  | The share of random actions now. |
| `size` |  | Rows since the last learn(). |
| `steps` |  | Rows added in all. |

### Pqn.act

```python
act(obs: object, explore: bool = True) -> object
```

An action per row; explore=False: always the best one.

### Pqn.add

```python
add(obs: object, action: object, reward: object, next_obs: object, terminated: object, truncated: object) -> None
```

One step of all environments. next_obs: what came after the action, also where an episode ended.

### Pqn.learn

```python
learn() -> dict
```

Trains on the rows since the last time and forgets them. A dict: loss, mean_q, mean_return, rows.

### Pqn.q

```python
q(obs: object) -> object
```

The value of every action: rows x n_actions.

### Pqn.set_lr

```python
set_lr(lr: float) -> None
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

## Qmix

```python
Qmix(n_agents: int, observation_size: int, state_size: int, n_actions: int, hidden: object | None = None, mix_embed: int = 32, hyper_hidden: int = 64, gamma: float = 0.99, lr: float = 0.0005, tau: float = 0.01, batch_size: int = 64, buffer_size: int = 100000, seed: int = 0, num_threads: int = 1) -> None
```

QMIX (Rashid et al., ICML 2018): cooperative multi-agent learning with discrete actions and one team reward. One Q network shared by the agents (it also sees the agent's index) and a monotonic mixing network of the global state; agents act from their own observations, training sees the state. A row is a whole team step.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Team steps stored. |

### Qmix.act

```python
act(obs: object, epsilon: float = 0.0) -> object
```

Each agent's greedy action for n team observations (n x n_agents x observation_size); with probability epsilon an agent acts at random.

### Qmix.add

```python
add(obs: object, state: object, actions: object, reward: object, next_obs: object, next_state: object, terminated: object) -> None
```

### Qmix.learn

```python
learn(steps: int = 1) -> float
```

Gradient steps on random batches of the stored rows (none until a batch is stored); returns the mean TD loss of the last step.

### Qmix.q_values

```python
q_values(obs: object) -> object
```

### Qmix.team_value

```python
team_value(obs: object, state: object, actions: object) -> object
```

Q_tot of joint actions in states.

## R2d2

```python
R2d2(observation_size: int, n_actions: int, lstm_units: int = 64, head_hidden: object | None = None, burn_in: int = 4, seq_len: int = 16, n_step: int = 3, gamma: float = 0.99, lr: float = 0.001, target_update_interval: int = 100, batch_size: int = 32, buffer_size: int = 2000, double_q: bool = True, rescale: bool = True, prioritized: bool = False, priority_alpha: float = 0.9, priority_eta: float = 0.9, priority_beta: float = 0.6, max_grad_norm: float = 10.0, seed: int = 0, num_threads: int = 1) -> None
```

R2D2 (Kapturowski et al., ICLR 2019): a DQN whose Q-function is an LSTM, trained from a replay of sequences with their stored hidden state, a burn-in that warms the state up without gradient, n-step double-Q targets, a target network and value rescaling. Discrete actions. The state is yours: act() updates the (h, c) arrays of the environments in place (zeros at an episode's start); store sequences of total_length steps (burn_in + seq_len + n_step) with add_sequence.

**Attributes**

| name | type | description |
|---|---|---|
| `size` |  | Sequences stored. |
| `state_size` |  | The width of the hidden state h (and of c). |
| `total_length` |  | burn_in + seq_len + n_step: the steps of every stored sequence. |

### R2d2.act

```python
act(obs: object, h: ndarray[dtype=float32, order='C', device='cpu'], c: ndarray[dtype=float32, order='C', device='cpu'], epsilon: object | None = None) -> object
```

Epsilon-greedy actions for n environments (epsilon: None = greedy, a number, or one per environment); updates h and c in place.

### R2d2.add_sequence

```python
add_sequence(obs: object, actions: object, rewards: object, terminated: object, truncated: object, h0: object, c0: object) -> None
```

Store total_length consecutive steps of one environment (obs_t, a_t, the reward after it, the end flags after it) with the state it started from.

### R2d2.learn

```python
learn(steps: int = 1) -> dict
```

Gradient steps on random batches of stored sequences (none until batch_size sequences are stored); returns the last step's loss and mean Q.

### R2d2.q_values

```python
q_values(obs: object, h: ndarray[dtype=float32, order='C', device='cpu'], c: ndarray[dtype=float32, order='C', device='cpu']) -> object
```

Q-values (n x n_actions) given the states; the states are not changed.

## RecurrentPpo

```python
RecurrentPpo(observation_size: int, n_actions: int = 0, lstm_units: int = 64, action_dim: int = 0, init_log_std: float = -0.5, head_hidden: object | None = None, seq_len: int = 16, gamma: float = 0.99, gae_lambda: float = 0.95, clip_range: float = 0.2, lr: float = 0.0005, ent_coef: float = 0.01, vf_coef: float = 0.5, max_grad_norm: float = 0.5, epochs: int = 4, minibatch_sequences: int = 0, seed: int = 0, num_threads: int = 1) -> None
```

PPO with an LSTM policy and value function (discrete actions) trained by truncated backpropagation through time from stored states. The agent carries a hidden state: act() takes the (h, c) arrays of the environments it acts for (shape n x state_size, float32, zeros at an episode's start) and updates them in place. Store each environment's experience in sequences of seq_len steps with the state the sequence started from (add_sequence); learn() trains on them and clears them.

**Attributes**

| name | type | description |
|---|---|---|
| `log_std` |  | The learned log standard deviations of a continuous policy. |
| `sequences` |  | Sequences stored since the last learn(). |
| `state_size` |  | The width of the hidden state h (and of c). |

### RecurrentPpo.act

```python
act(obs: object, h: ndarray[dtype=float32, order='C', device='cpu'], c: ndarray[dtype=float32, order='C', device='cpu'], explore: bool = True) -> tuple
```

Returns (actions, log_probs) for n environments and updates their states h and c (n x state_size float32 arrays) in place.

### RecurrentPpo.add_sequence

```python
add_sequence(obs: object, actions: object, log_probs: object, rewards: object, terminated: object, truncated: object, h0: object, c0: object, bootstrap_value: float = 0.0, truncated_values: object | None = None) -> None
```

Store seq_len consecutive steps of one environment with the state it started from. bootstrap_value: V after the last step when the sequence does not end there; truncated_values: V of the final observation at truncated steps.

### RecurrentPpo.learn

```python
learn() -> dict
```

PPO epochs on the stored sequences, then clears them. Returns a dict of the last epoch's losses, entropy and clip fraction.

### RecurrentPpo.value

```python
value(obs: object, h: ndarray[dtype=float32, order='C', device='cpu'], c: ndarray[dtype=float32, order='C', device='cpu']) -> object
```

V of the observations given the states (the states are not changed): for the bootstrap values of add_sequence.

## Rnd

```python
Rnd(observation_size: int, feature_dim: int = 32, hidden: object | None = None, lr: float = 0.001, normalize_obs: bool = True, obs_clip: float = 5.0, scale: float = 1.0, seed: int = 0, num_threads: int = 1) -> None
```

Random Network Distillation (Burda et al., ICLR 2019): an exploration bonus for any loop. A fixed random network maps an observation to features; a second network is trained to copy it on the observations seen, and its error is large for new observations. Add bonus(next_obs) to the reward you give the agent.

**Attributes**

| name | type | description |
|---|---|---|
| `seen` |  | Observations the predictor has been trained on. |

### Rnd.bonus

```python
bonus(obs: object) -> object
```

The bonus of each row as it is now; learns nothing.

### Rnd.bonus_and_update

```python
bonus_and_update(obs: object) -> object
```

The bonus the rows had before the predictor saw them, then one gradient step on them.

### Rnd.update

```python
update(obs: object) -> float
```

One gradient step on the rows (they also update the statistics); returns the mean error.

## Trpo

```python
Trpo(observation_size: int, n_actions: int = 0, action_dim: int = 0, policy_hidden: object | None = None, value_hidden: object | None = None, gamma: float = 0.99, gae_lambda: float = 0.97, max_kl: float = 0.01, cg_iterations: int = 10, cg_damping: float = 0.1, line_search_steps: int = 10, backtrack: float = 0.8, value_lr: float = 0.001, value_epochs: int = 5, value_batch: int = 64, log_std_init: float = -0.5, seed: int = 0, num_threads: int = 1) -> None
```

TRPO (Schulman et al., ICML 2015) with GAE: policy steps as large as possible while the mean KL between the old and the new policy stays below max_kl (natural gradient by conjugate gradient, backtracking line search), a separate value network. Discrete actions (n_actions) or continuous ones (action_dim: diagonal Gaussian, learned log-std; act returns raw samples, clip them yourself). On-policy: add() the consecutive steps of a rollout, learn() trains on them and clears them.

**Attributes**

| name | type | description |
|---|---|---|
| `log_std` |  | Continuous: the log standard deviation of every action dimension. |
| `size` |  | Steps stored since the last learn(). |

### Trpo.act

```python
act(obs: object, explore: bool = True) -> object
```

Actions for n rows of observations: discrete: n indices (floats); continuous: n x action_dim raw samples (the mean when explore=False).

### Trpo.add

```python
add(obs: object, action: object, reward: object, next_obs: object, terminated: object, truncated: object) -> None
```

### Trpo.learn

```python
learn() -> dict
```

One TRPO step on the stored rows, then clears them. Returns a dict: kl and surrogate_gain of the accepted step, step_fraction (0: no step passed the line search), value_loss, rows.

### Trpo.policy_output

```python
policy_output(obs: object) -> object
```

Discrete: n x n_actions probabilities; continuous: n x action_dim means.

### Trpo.value

```python
value(obs: object) -> object
```

The value network's V(obs).

## VMpo

```python
VMpo(observation_size: int, n_actions: int = 0, action_dim: int = 0, policy_hidden: object | None = None, value_hidden: object | None = None, gamma: float = 0.99, gae_lambda: float = 0.95, epsilon_eta: float = 0.05, epsilon_alpha: float = 0.01, alpha_rate: float = 0.05, init_alpha: float = 1.0, policy_lr: float = 0.0003, value_lr: float = 0.001, policy_epochs: int = 10, value_epochs: int = 5, value_batch: int = 64, top_fraction: float = 0.5, log_std_init: float = -0.5, seed: int = 0, num_threads: int = 1) -> None
```

V-MPO (Song et al., ICLR 2020): on-policy maximum a posteriori policy optimisation. Keeps the half of the rollout rows with the largest advantages, weights them by softmax(A / eta) (eta from a dual that bounds the weights' KL by epsilon_eta), and fits the policy to them by weighted maximum likelihood with a KL leash (epsilon_alpha, multiplier alpha). A separate value network. Discrete actions (n_actions) or continuous ones (action_dim: diagonal Gaussian, learned log-std; act returns raw samples, clip them yourself). On-policy: add() the consecutive steps of a rollout, learn() trains on them and clears them.

**Attributes**

| name | type | description |
|---|---|---|
| `alpha` |  | The current KL multiplier alpha. |
| `log_std` |  | Continuous: the log standard deviation of every action dimension. |
| `size` |  | Steps stored since the last learn(). |

### VMpo.act

```python
act(obs: object, explore: bool = True) -> object
```

Actions for n rows of observations: discrete: n indices (floats); continuous: n x action_dim raw samples (the mean when explore=False).

### VMpo.add

```python
add(obs: object, action: object, reward: object, next_obs: object, terminated: object, truncated: object) -> None
```

### VMpo.learn

```python
learn() -> dict
```

One V-MPO update on the stored rows, then clears them. Returns a dict: eta, alpha, kl (mean KL from the old policy after the last M-step epoch), policy_loss, value_loss, effective_sample_size of the weights, rows, kept.

### VMpo.policy_output

```python
policy_output(obs: object) -> object
```

Discrete: n x n_actions probabilities; continuous: n x action_dim means.

### VMpo.value

```python
value(obs: object) -> object
```

The value network's V(obs).

## VecEnv

A batched environment: n_envs environments that step together in one call. Train with Agent(..., n_envs=env.n_envs).train(env, steps); the library resets finished episodes with fresh seeds.

**Attributes**

| name | type | description |
|---|---|---|
| `action_space` | `fosvirta.rl.ActionSpace` | The action space the agent acts in. |
| `currents` |  | BoatInWaves: the uniform current of each environment (n_envs, 2) in m/s (east, north). |
| `faults` |  | WithFaults: the fosvirta.sim.FaultInjector that breaks this environment (fault, level, start of every episode); None for other environments. |
| `goals` |  | GridNavigation: goals (n_envs, 2). |
| `n_envs` | `int` | Number of environments stepped together. |
| `observation_size` | `int` | Size (or shape) of one observation. |
| `outcomes` |  | GridNavigation: how each environment's episode stands, (n_envs,) integers: 0 running, 1 reached the goal, 2 crashed, 3 ran out of time (max_steps). Kept until the environment is reset. |
| `poses` |  | GridNavigation: robot poses (n_envs, 3) as (x, y, heading). |
| `state` |  | The environment's state as a dict of numpy arrays with a row per environment (for DroneInWind: poses (x, y, z, qw, qx, qy, qz), velocities, rates, goals, wind (mean wind speed at 10 m, direction it blows towards, the wind at the drone x, y, z) and outcomes: 0 running, 1 reached, 2 crashed, 3 ran out of time). |
| `velocities` |  | BoatInWaves: body velocities (n_envs, 3) as (surge u, sway v, yaw rate r). |
| `weather` |  | BoatInWaves: (n_envs, 3) as (wind speed m/s, direction the wind blows towards, significant wave height m). |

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

### VecEnv.sea

```python
sea(i: int) -> fosvirta.sim.Sea
```

BoatInWaves: a copy of environment i's sea (a fosvirta.sim.Sea; evaluate it at the boat's x, y and its time).

### VecEnv.step

```python
step(actions: object) -> tuple
```

Advance every environment one step: (obs, reward, terminated, truncated). Ended episodes are not reset here: call reset, or let Agent.train do it. GridNavigation: an ended environment stands still and returns reward 0 and the same end flags until it is reset.

## WideningConditions

```python
WideningConditions(ranges: dict, success: float = 0.5, change: float = 0.1, episodes: int = 256, start: float = 0.05, seed: int = 0) -> None
```

Conditions to practise in (masses, winds, sensor noise), that spread by themselves as far as the agent still succeeds often enough (DORAEMON, ICLR 2024).
ranges: a dict of names with (low, ordinary, high). Loop: x = c.sample(n) (rows, one column per name), run an episode in each, c.tell(x, success) with 1 or 0 for each.
success: the share that must go well. change: how far the spread may move at each update. episodes: for each update. start: the first spread, a share of each range.

**Attributes**

| name | type | description |
|---|---|---|
| `entropy` |  | 0: all conditions equally likely; below 0: narrower. |
| `mean` | `object` |  |
| `names` | `list[str]` |  |
| `sd` | `object` |  |
| `success_rate` |  | In the episodes of the last update. |
| `updates` | `int` |  |

### WideningConditions.between

```python
between(share: float = 0.9) -> dict
```

Where that share of the practice happens: a dict of (low, high).

### WideningConditions.sample

```python
sample(n: int = 1) -> object
```

Conditions for n episodes: rows, one column for each name.

### WideningConditions.tell

```python
tell(conditions: object, success: object) -> bool
```

How the episodes went (1 or 0, or between). True if the spread was updated.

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

## AuvInCurrent

```python
AuvInCurrent(n_envs: int = 16, dt: float = 0.1, max_steps: int = 400, arena: float = 30.0, depth_max: float = 30.0, goal_distance_min: float = 3.0, goal_distance_max: float = 15.0, goal_radius: float = 0.5, start_depth_min: float = 5.0, start_depth_max: float = 25.0, current_max: float = 0.4, current_decay_depth: float = 20.0, observe_current: bool = True, mass: float = 11.5, net_buoyancy: float = 0.01, bg: float = 0.02, max_force: float = 0.0, max_yaw_moment: float = 6.0, goal_reward: float = 10.0, crash_penalty: float = 5.0, step_penalty: float = 0.01, energy_penalty: float = 0.005, threads: int = 0) -> fosvirta.rl.VecEnv
```

A small thruster-driven underwater vehicle must reach a goal through a current: a batched environment. Each episode draws a current (surface speed, direction, exponential fall with depth), a start depth and a goal. Six degrees of freedom: Kirchhoff's equations of a body in a fluid with added mass, linear + quadratic damping (Fossen's model form), the weight and buoyancy with the centre of gravity bg below the centre of buoyancy (passive roll and pitch stiffness), thrust in surge, sway, heave and a yaw moment; the position moves with the current. Numbers of the order of a small ROV (11.5 kg, 1.4 m/s). max_force > 0 sets the surge and sway force (heave 1.25x). Observation (21): goal in the body frame / arena, distance, velocity relative to the water, the direction of down in the body frame, body rates, depth / depth_max, the current in the body frame (0 with observe_current=False), last action. Action: Box [-1, 1]^4: surge, sway, heave force, yaw moment. Reward: progress - step_penalty - energy_penalty |a|^2, + goal_reward, - crash_penalty on reaching the surface or the seabed or leaving the arena. env.state gives poses (x, y, depth, quaternion), velocities (6), goals, currents and outcomes.

## BatchEnv

```python
BatchEnv(n_envs: int, observation_size: int, action_space: fosvirta.rl.ActionSpace, reset: object, step: object, action_masks: object | None = None) -> fosvirta.rl.VecEnv
```

A batched environment written in Python (numpy): reset(indices, seeds) returns the first observations of the listed environments, shape (len(indices), observation_size); step(actions) advances every environment and returns (obs, reward, terminated, truncated) with one row per environment (actions: integers (n_envs,) for Discrete, floats (n_envs, dim) for Box). One Python call per step for all environments, instead of one per environment. action_masks() (optional, Discrete): the allowed actions of every environment now, shape (n_envs, n).

## BoatInWaves

```python
BoatInWaves(n_envs: int = 16, dt: float = 0.2, max_steps: int = 400, arena: float = 80.0, goal_distance_min: float = 15.0, goal_distance_max: float = 45.0, goal_radius: float = 2.0, wind_min: float = 4.0, wind_max: float = 12.0, fetch: float = 3000.0, current_max: float = 0.5, observe_current: bool = True, wave_bands: int = 6, wave_directions: int = 4, wave_force_scale: float = 1.0, mass: float = 80.0, inertia: float = 40.0, arm: float = 0.395, max_thrust: float = 60.0, goal_reward: float = 10.0, crash_penalty: float = 5.0, step_penalty: float = 0.01, energy_penalty: float = 0.005, threads: int = 0) -> fosvirta.rl.VecEnv
```

A small twin-thruster boat must reach a goal across a wind-driven sea: a batched environment built from fosvirta.sim (the JONSWAP sea, its Stokes drift and slopes). Each episode draws a wind (speed, direction), the sea that goes with it, a uniform current and a goal. 3-DOF rigid body (surge, sway, yaw) with drag, wind force and a force along the wave slope under it; heave, pitch and roll are not simulated. Observation (16): goal in the body frame / arena, distance, sin and cos of the bearing, u, v, r, wind and current (body frame; the current is 0 with observe_current=False), wave slope, last action. Action: Box [-1, 1]^2, the left and right thruster. Reward: progress - step_penalty - energy_penalty |a|^2, + goal_reward, - crash_penalty on leaving the arena. outcomes: 0 running, 1 reached, 2 left the arena, 3 ran out of time. An ended environment stands still with reward 0 until reset.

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

## DroneInWind

```python
DroneInWind(n_envs: int = 16, dt: float = 0.05, max_steps: int = 400, arena: float = 50.0, goal_distance_min: float = 5.0, goal_distance_max: float = 25.0, goal_radius: float = 1.0, start_height_min: float = 5.0, start_height_max: float = 20.0, wind_min: float = 0.0, wind_max: float = 8.0, roughness: float = 0.03, turbulence: bool = True, high_sigma: float = 1.0, observe_wind: bool = True, mass: float = 0.8, thrust_to_weight: float = 2.5, drag_x: float = 0.4, drag_y: float = 0.4, drag_z: float = 0.8, max_rate_roll_pitch: float = 4.0, max_rate_yaw: float = 2.0, rate_time_constant: float = 0.04, goal_reward: float = 10.0, crash_penalty: float = 5.0, step_penalty: float = 0.01, energy_penalty: float = 0.005, threads: int = 0, world: str = 'earth') -> fosvirta.rl.VecEnv
```

A quadrotor must reach a goal in the air through wind and turbulence: a batched environment built from fosvirta.sim's air (log wind profile, Dryden gusts, standard atmosphere). Each episode draws a mean wind (speed at 10 m, direction), its gusts, a start height and a goal. Six degrees of freedom (position, velocity, quaternion, body rates); the command is the collective thrust and the body rates (as in learned drone racing), the rates through a first-order lag; thrust, gravity and rotor drag linear in the air-relative velocity in the body frame (Faessler et al. 2018), both scaled by the air density. Observation (21): goal in the body frame / arena, distance, velocity in the body frame, direction of gravity in the body frame, body rates, height, wind in the body frame (0 with observe_wind=False), last action. Action: Box [-1, 1]^4: thrust (0 hovers), roll, pitch and yaw rate. Reward: progress - step_penalty - energy_penalty |a|^2, + goal_reward, - crash_penalty on touching the ground or leaving the arena (a cylinder of radius and height arena). env.state gives poses, velocities, rates, goals, wind and outcomes. world: 'mars', 'titan' or 'venus' for their gravity and air; thrust_to_weight then holds on that ground (a drone built for that place), and the gusts keep Earth's statistics.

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

## WithFaults

```python
WithFaults(env: fosvirta.rl.VecEnv, faults: Sequence[fosvirta.sim.Fault], p_fault: float = 0.5, dt: float = 1.0, hold: bool = True, show_level: bool = False, seed: int = 0, threads: int = 0) -> fosvirta.rl.VecEnv
```

A copy of a batched environment (VecEnv) whose sensors and actuators break: faults are fosvirta.sim.Fault objects with effects on the ports 'observation' (what the agent sees; channels are its columns, sizes in its units) and 'action' (what the environment gets instead of what the agent chose, clipped to the action box; discrete actions: only 'stuck', 'delay' and 'dropout'). Every episode gets one of the faults with probability p_fault, decided by the episode's seed. dt: seconds per step, for the faults' times (1: times count steps). hold: where a reading drops out, the last one stays (False: NaN). show_level: adds the level of every fault to the observation (for a teacher, or an estimator to learn from). Reward and episode ends come from what really happened. env.faults is the FaultInjector inside; env.state also has 'fault' and 'fault_level'.

## ars

```python
ars(env: fosvirta.rl.VecEnv, directions: int = 16, top: int = 8, noise: float = 0.05, step: float = 0.02, iterations: int = 100, max_steps: int = 1000, normalize_obs: bool = True, seed: int = 0, callback: object | None = None) -> tuple
```

Augmented Random Search (Mania et al., NeurIPS 2018, V2-t): a linear policy improved without gradients on a batched environment (BatchEnv or a built-in one). Each iteration plays 2 x directions episodes (all side by side on the environment's rows), keeps the `top` best directions and steps along them. Box actions are clipped to [-1, 1] and mapped to the bounds; Discrete ones take the argmax. Returns (policy, history dict). callback(iteration, mean_return) may return False to stop.

## cbf_mask

```python
cbf_mask(h_now: object, h_next: object, alpha: float = 0.6, legal: object | None = None) -> object
```

Control-barrier action mask: h_now (n rows, or a scalar) is a barrier h(x) >= 0 when safe (e.g. clearance - margin), h_next (n x actions) its prediction after each action. An action is allowed when h_next >= (1 - alpha) \* h_now; a row where none is keeps the least unsafe one(s). legal: the environment's own mask (the shield only removes from it). Returns a bool array.

## cem_rl

```python
cem_rl(agent: fosvirta.rl.Agent, env: fosvirta.rl.VecEnv, population: int = 10, elites: int = 0, generations: int = 50, gradient_individuals: int = -1, gradient_steps: int = 100, episodes: int = 1, max_steps: int = 1000, sigma_init: float = 0.001, sigma_end: float = 1e-05, sigma_decay: float = 0.95, seed: int = 0, callback: object | None = None) -> dict
```

CEM-RL (Pourchot and Sigaud, ICLR 2019): a cross-entropy search over the weights of a td3 or ddpg agent's actor, half of every generation improved by the agent's TD3 gradient steps (shared critic and replay). Each generation plays every individual (greedy, `episodes` episodes) on the batched environment, adds all transitions to the replay and refits the Gaussian to the elites. The agent needs n_envs equal to the environment's and normalize_obs=False; at the end its actor holds the best individual. gradient_individuals=0 is plain CEM. Returns a dict with the per-generation mean and best returns. callback(generation, best_return) may return False to stop.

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

## train_her

```python
train_her(agent: fosvirta.rl.Agent, env: fosvirta.rl.VecEnv, steps: int, goal_dim: int, desired_offset: int, achieved_offset: int = 0, k: int = 4, strategy: str = 'future', tolerance: float = 0.05, terminate_on_success: bool = False, relabel_original: bool = False, reward_fn: object | None = None, achieved_fn: object | None = None, train_every: int = 1, gradient_steps: int = 1, learning_starts: int = 1000, seed: int = 0, callback: object | None = None) -> dict
```

Train an off-policy agent (sac, td3, ddpg, the dqn family) with Hindsight Experience Replay on a batched environment: the observation holds the desired goal as the slice [desired_offset, desired_offset + goal_dim), the achieved goal is the slice at achieved_offset or achieved_fn(obs) -> (n, goal_dim); reward_fn(achieved, desired) -> reward or (reward, terminated) replaces the default sparse reward (0 within tolerance, else -1). Returns a dict with the episode returns and which episodes ended within tolerance.

## train_parallel

```python
train_parallel(env: object, runs: list, threads: int = 0, time_limit: float = 0.0) -> list
```

Train independent runs at the same time, each on one thread (no oversubscription), on a built-in Env or a copyable VecEnv (GridNavigation; each run gets its own copy with the run's n_envs, default env.n_envs): runs is a list of dicts with 'algorithm', 'steps', optional 'name', 'seed', 'n_envs', 'hidden', eval_every / eval_episodes / keep_best / time_limit and any Agent option. Runs start in list order (put the slowest first). time_limit: seconds for the whole set; runs still going stop and keep what they learned. Returns one dict per run: name, seed, agent, error, stats, evaluations, best_return, timed_out, seconds.

## vtrace

```python
vtrace(log_rho: object, rewards: object, values: object, next_values: object, end: object, gamma: float = 0.99, rho_bar: float = 1.0, c_bar: float = 1.0) -> tuple
```

IMPALA's V-trace (Espeholt et al., ICML 2018) for one stream of n steps: log_rho = log pi(a|x) - log mu(a|x), values = V(x_t), next_values = V(x_{t+1}) (0 where the episode terminated), end = 1 where the episode ends after the step. Returns (vs, advantages): the value targets and the policy-gradient advantages rho_t (r_t + gamma v_{t+1} - V(x_t)).
