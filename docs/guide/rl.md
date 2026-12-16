# Reinforcement learning

An **agent** learns by trial and error: it observes an **environment**, chooses an action, receives a reward, and
learns the actions that collect the most reward over time. `fosvirta.rl` provides the agents; the environment can be
built in, your own Python class, or any simulator you drive step by step.

```python
import numpy as np
import fosvirta as fv
rl = fv.rl

env = rl.CartPole()
agent = rl.Agent("ppo", 4, rl.Discrete(2), seed=0)     # algorithm, observation size, action space
agent.train(env, 50_000)
print("score:", agent.evaluate(env, episodes=10))        # 500 is the maximum
```

## The agent

`rl.Agent(algorithm, observation_size, action_space, ...)`:

- **What it sees** (`observation_size`): a number for a flat vector (sensor readings, LiDAR rays, positions);
  `(steps, features)` for a sequence; `(height, width, channels)` for an image.
- **What it controls** (`action_space`): `rl.Discrete(n)` for n choices, or `rl.Box(low, high)` for continuous
  controls, each with its own range. `rl.Box([-1, 0, 0], [1, 1, 1])` could be steering, throttle and brake.
- **How many environments run together:** `n_envs`.
- **The networks:** `hidden=[256, 256]`, or a list of [`fosvirta.nn`](nn.md) layers.

## Algorithms

| Name | Actions | Family |
|---|---|---|
| `dqn`, `double_dqn`, `dueling_dqn` | Discrete | value-based |
| `qr_dqn` | Discrete | distributional (quantiles); `cvar=0.25` gives risk-averse actions |
| `c51`, `rainbow` | Discrete | distributional (categorical); Rainbow combines double, dueling, prioritized replay, 3-step returns and C51 |
| `sac` | Box or Discrete | off-policy actor-critic with automatic entropy temperature |
| `td3`, `ddpg` | Box | off-policy deterministic actor-critic |
| `ppo`, `a2c` | Box or Discrete | on-policy policy gradient with GAE |

Every part can be switched on separately: for example, `dqn` with `prioritized=True, n_step=5, dueling=True`.

## Continuous actions

```python
pendulum = rl.Pendulum()
sac = rl.Agent("sac", 3, rl.Box([-2.0], [2.0]), seed=0, learning_starts=1000)
sac.train(pendulum, 10_000)
print("score:", round(sac.evaluate(pendulum, episodes=5)))     # about -150 is good, -1500 is random
```

## Your own environment

Any object with gymnasium-style `reset()` and `step(action)` works with `train`. Both the 5-tuple
`(obs, reward, terminated, truncated, info)` and the older 4-tuple forms are accepted.

```python
class Walk:
    """Walk from 0 to 10 on a line. Action 1 steps right, 0 steps left."""
    def reset(self, seed=None):
        self.x, self.t = 0, 0
        return np.array([self.x / 10], np.float32), {}

    def step(self, action):
        self.x += 1 if action == 1 else -1
        self.t += 1
        done = self.x >= 10
        return np.array([self.x / 10], np.float32), (10.0 if done else -0.1), done, self.t >= 100, {}

walker = rl.Agent("dqn", 1, rl.Discrete(2), seed=0, learning_starts=200)
walker.train(Walk(), 5000)
print("score:", walker.evaluate(Walk(), episodes=3))             # the best possible is 9.1
```

## Driving the loop yourself

For a simulator that runs elsewhere (a game engine, a robot), call `act` for an action and `observe` with the result.
The agent learns when it is due.

```py
agent = rl.Agent("sac", observation_size=5, action_space=rl.Box([-1, 0], [1, 1]), hidden=[128, 128], seed=0)
obs = my_sim.reset()
for step in range(100_000):
    action = agent.act(obs)                       # [steering, throttle], inside the bounds
    obs2, reward, crashed, time_up = my_sim.step(action)
    agent.observe(reward, obs2, terminated=crashed, truncated=time_up)
    obs = my_sim.reset() if (crashed or time_up) else obs2
```

- `terminated=True` means the episode really ended (a crash, the goal). `truncated=True` means a time limit cut it
  short; the agent still values the future it did not see.
- With `n_envs=8`, give `act` one row per environment and `observe` one value per environment.

## Built-in environments

| Environment | |
|---|---|
| `CartPole()` | balance a pole on a cart; 4 observations, 2 actions |
| `Pendulum()` | swing a pendulum up and hold it; 3 observations, a torque in [-2, 2] |
| `Navigation(dims, sensors, obstacles, continuous)` | reach a goal among obstacles in 2-D or 3-D, with range sensors |
| `GridNavigation(n_envs, map, ...)` | robots on 2-D maps (obstacles, rooms, caves, maze) with LiDAR, many at once |

Training on built-in environments runs entirely outside Python, which is much faster.

## Memory and images

- **Partially observed worlds:** `rl.FrameStack(env, k)` shows the agent the last k observations as a `(k, n)`
  sequence; give it recurrent layers:

    ```py
    env = rl.FrameStack(my_env, 4)
    agent = rl.Agent("ppo", (4, n), rl.Discrete(2), hidden=[nn.GRU(64), nn.Dense(64, "relu")])
    ```

- **Images:** set `observation_size=(H, W, C)` and use convolutional layers. The output layer is added for you.

    ```py
    cnn = [nn.Conv2D(16, 3, padding="same", activation="relu"), nn.MaxPool2D(2),
           nn.Conv2D(32, 3, activation="relu"), nn.Flatten(), nn.Dense(128, "relu")]
    agent = rl.Agent("dqn", (84, 84, 4), rl.Discrete(6), hidden=cnn)
    ```

## Evaluating, keeping the best, saving

- `agent.evaluate(env, episodes=10)` returns the mean return of greedy episodes.
- **Keep the best policy:** policies can get worse with more training. `agent.train(env, steps, eval_every=5000)`
  evaluates every 5,000 steps and, with `keep_best=True` (the default), ends with the best weights.
- `agent.act(obs, explore=False)` takes the greedy action without learning.
- `agent.save(path)` and `rl.load(path)` save and restore everything; `include_replay=True` also saves the replay
  memory and optimizer state, so training continues exactly where it stopped.
- The same `seed` gives identical results on any number of threads.

## Comparing algorithms fairly

Results differ much more between training seeds than between test episodes, so compare over several seeds.
`train_parallel` trains many runs at once, one per thread; `summarize` gives the mean and a confidence interval.

```python
runs = [dict(algorithm="ppo", steps=20_000, seed=s) for s in range(4)]
results = rl.train_parallel(env, runs)
scores = [r["agent"].evaluate(env, episodes=5) for r in results]
s = rl.summarize(scores, confidence=0.95)
print(f"mean {s['mean']:.0f}, 95% interval {s['ci_low']:.0f} to {s['ci_high']:.0f}")
```

- `time_limit` (seconds) bounds the whole set; runs still going at the deadline stop and keep what they learned.
- `rl.measure_speed(env, "sac", seconds=2)` measures training speed in steps per second, to size runs to a time budget.
- Each result has `name`, `seed`, `error`, `agent`, `stats`, `evaluations`, `timed_out` and `seconds`.

## Useful options

| Area | Options |
|---|---|
| inputs | `normalize_obs`, `reward_scale` |
| replay | `buffer_size`, `batch_size`, `learning_starts`, `train_every`, `gradient_steps`, `n_step`, `prioritized` |
| exploration | `exploration="epsilon"` with `eps_start`, `eps_end`, `eps_decay_steps`; or `"boltzmann"` |
| target networks | `target_update_interval` (hard copies) or `tau` (soft updates) |
| SAC | `init_alpha`, `auto_alpha`, `target_entropy` |
| TD3 | `policy_delay`, `explore_noise`, `target_noise`, `noise_clip` |
| PPO / A2C | `n_steps`, `epochs`, `minibatch_size`, `gae_lambda`, `clip_range`, `ent_coef`, `vf_coef`, `target_kl` |
| priors | `explore_probs` (how often each action is drawn when exploring), `init_action` (the untrained policy's mean action) |
| learning rates | `lr`, or `optimizer=`, `actor_optimizer=`, `critic_optimizer=` with any `fosvirta.nn` optimizer |

`help(fv.rl.Agent)` lists them all.

## Safety and action masks

- `act(obs, mask=...)` forbids actions (discrete); environments can supply masks with `action_masks()`.
- `rl.Shield(env, barrier)` (discrete actions) allows only actions that keep a safety value `h >= 0`, such as
  clearance from obstacles, from dropping too fast (a control barrier function). The agent never takes another
  action, even while exploring. `rl.cbf_mask` computes the same mask for your own loop.
- `rl.Residual(env, base)` learns a correction on top of an existing controller.

## Exporting a policy

Trained agents export to ONNX (with optional action masks), to a self-contained header file, and to the browser. See
[Deploying models](deploy.md).

Next: [Anomaly detection](anomaly.md).
