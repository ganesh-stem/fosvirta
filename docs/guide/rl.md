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
| `xqc`, `simbav2`, `flashsac` | Box | [relatives of `sac`](#steadier-relatives-of-sac-xqc-simbav2-flashsac) that need fewer steps and stay steady, and compute much longer |
| `td3`, `ddpg` | Box | off-policy deterministic actor-critic |
| `ppo`, `a2c` | Box or Discrete | on-policy policy gradient with GAE |

Every part can be switched on separately: for example, `dqn` with `prioritized=True, n_step=5, dueling=True`.

More learners have a class of their own and leave the loop to you. For continuous actions:

| You have | Try |
|---|---|
| many fast environments | [`rl.Reppo`](#fresh-rows-and-a-learned-action-value-reppo), or `ppo` |
| few, slow or real environments | [`rl.TdMpc`](#planning-in-a-learned-model-td-mpc2) or [`simbav2`](#steadier-relatives-of-sac-xqc-simbav2-flashsac) |
| rows recorded from people, scripts or other controllers | [`rl.ChunkQ`](offline.md#several-actions-at-once-chunkq) |
| a machine that learns by itself while it runs | [`rl.StreamAc`](#learning-on-the-machine-itself-stream-ac) |
| costs that must stay below a limit | [`rl.SafePpo`](#the-most-reward-within-limits-safeppo) |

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
| `DroneInWind(n_envs, ...)` | a quadrotor reaching a goal in the air through wind and Dryden turbulence ([Air and flight](air.md)) |
| `AuvInCurrent(n_envs, ...)` | a thruster-driven underwater vehicle reaching a goal through a current ([Underwater](underwater.md)) |
| `BoatInWaves(n_envs, ...)` | a twin-thruster boat reaching a goal across a wind-driven sea with a current; the sea, its slopes and Stokes drift come from `fv.sim.Sea` |
| `RaftInRapids(n_envs, ...)` | a raft with a paddler in wild rivers with rocks, falls and white water ([below](#rafts-in-rapids-and-buoys-in-waves)) |
| `BuoyInWaves(n_envs, ...)` | a buoy that turns waves into electricity: when to brake, when to push ([below](#rafts-in-rapids-and-buoys-in-waves)) |

Training on built-in environments runs entirely outside Python, which is much faster.

**Broken sensors and motors:** `rl.WithFaults(env, faults)` wraps any of the environments that take `n_envs`, and your own
`BatchEnv`: rotors lose thrust, gyros freeze, readings come late, so that an agent meets faults in training and not for the
first time in use. See [Faults](faults.md#training-agents-with-faults).

### Rafts in rapids and buoys in waves

`RaftInRapids` makes its own wild rivers, or takes rivers you built with [`sim.River`](water.md). The raft sees the water and the rocks ahead, and
its two actions are the paddle strokes along and across the hull. Here it practises for about ten seconds:

```python
env = rl.RaftInRapids(n_envs=256, maps=2, map_seed=3)

def play(policy):
    obs = env.reset(np.arange(256) + 1000)
    for _ in range(600):
        obs, reward, terminated, truncated = env.step(policy(obs))
        if np.all(terminated | truncated):
            break
    ends = env.state["outcomes"].ravel()                       # 1: arrived, 2: flipped over
    return f"{100 * np.mean(ends == 1):.0f} % arrive, {100 * np.mean(ends == 2):.0f} % flip"

print("drifting:", play(lambda obs: np.zeros((256, 2), np.float32)))
paddler = rl.Agent("ppo", env.observation_size, env.action_space, n_envs=256, n_steps=64, minibatch_size=2048,
                   epochs=6, lr=5e-4, hidden=[128, 128], seed=0)
paddler.train(env, 500_000)
print("paddling:", play(lambda obs: paddler.act(obs, explore=False)))
```

`rl.wild_river(seed=5)` returns such a river as a `sim.River`, to look at. `BuoyInWaves` works in the same way with one action, the force of the
machine. The best constant brake takes 31 kW out of its sea; a policy that has practised for 2.5 million steps (about 20 seconds) takes 65 kW.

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

## Several agents, each with its own reward: MADDPG

`fv.rl.Maddpg` (Lowe et al., NeurIPS 2017) is for agents with continuous actions that may have different rewards (cooperating, competing or both). Each agent acts from its own observation, but its critic sees the state and every agent's action while training. A row is one joint step.

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
m = fv.rl.Maddpg(n_agents=2, observation_size=1, state_size=1, action_low=[-1.0], action_high=[1.0], seed=0)
for _ in range(3000):
    s = rng.uniform(-0.9, 0.9)
    obs = np.array([[[s], [s]]], np.float32)             # 1 step x 2 agents x 1 value
    a = m.act(obs, explore=True)                          # 1 x 2 x 1
    r = -(a.sum() - s) ** 2                               # the team is paid for the SUM of the actions
    m.add(obs, [[s]], a, np.array([[r, r]], np.float32), obs, [[s]], [1])
    m.learn(1)
print(m.act(np.array([[[0.6], [0.6]]], np.float32)).sum())    # close to 0.6
```

`current_policy_partners=True` (default) computes the other agents' actions in each agent's update from their current policies. With `False` the replayed actions are used, which is the paper's formula: on old or random data the partner's action is then noise, and in a cooperative game each agent ignores its partner (both played the target value in a test, so their sum was twice too large). Only one-step games have been tested.

## A team with one reward: MAPPO

`fv.rl.Mappo` (Yu et al., NeurIPS 2022) is PPO for several agents with discrete actions that share one policy and one team reward. A centralized value function sees the global state; each agent acts from its own observation (plus a one-hot id by default, so identical agents can take different roles). It is on-policy: `add` the consecutive joint steps of a rollout, then `learn` trains on them and clears them.

```python
import numpy as np
import fosvirta as fv

# contextual game: both agents see a context c in {0, 1, 2} and the team is paid when both play action c
m = fv.rl.Mappo(n_agents=2, observation_size=3, state_size=3, n_actions=3, lr_actor=3e-3, lr_critic=3e-3, epochs=4, seed=0)
rng = np.random.default_rng(0)
for _ in range(100):
    for _ in range(128):
        c = np.eye(3, dtype=np.float32)[rng.integers(3)]
        obs = np.stack([c, c])[None]                       # 1 step x 2 agents x 3 values
        a, lp = m.act(obs)                                 # actions and log-probabilities, 1 x 2
        r = float((a[0] == c.argmax()).all())
        m.add(obs, c[None], a, lp, [r], c[None], [1], [0])   # terminated
    m.learn()
print(m.act(np.stack([np.eye(3, dtype=np.float32)[1]] * 2)[None], explore=False)[0])    # [[1. 1.]]
```

Pass `terminated=1` when an episode really ends and `truncated=1` when it is cut (the value of `next_state` is then used). It was tested on small team games only, not on a standard multi-agent benchmark.

## Evolution plus gradients: CEM-RL

`fv.rl.cem_rl` (Pourchot and Sigaud, ICLR 2019) searches the weights of a TD3 (or DDPG) actor with the cross-entropy method, and lets the agent's critic improve half of every generation by gradient steps. All transitions of all individuals go into the agent's replay. It works on a batched environment (`BatchEnv` or a built-in one) with continuous actions; the agent needs the same `n_envs` and `normalize_obs=False`.

```python
import numpy as np
import fosvirta as fv

N = 4
class Reach:                                  # a point on a line, reward -distance to a goal
    def __init__(self): self.x, self.g, self.t = np.zeros(N), np.zeros(N), np.zeros(N, int)
    def obs(self, i=slice(None)): return np.stack([self.x[i], self.g[i]], 1).astype(np.float32)
    def reset(self, idx, seeds):
        for i, s in zip(idx, seeds):
            r = np.random.default_rng(int(s)); self.x[i], self.g[i], self.t[i] = r.uniform(-1, 1), r.uniform(-1, 1), 0
        return self.obs(idx)
    def step(self, a):
        self.x = np.clip(self.x + 0.3 * np.clip(a[:, 0], -1, 1), -1.5, 1.5); self.t += 1
        return self.obs(), -np.abs(self.x - self.g), np.zeros(N, bool), self.t >= 15

e = Reach()
env = fv.rl.BatchEnv(N, 2, fv.rl.Box([-1.0], [1.0]), e.reset, e.step)
agent = fv.rl.Agent("td3", 2, fv.rl.Box([-1.0], [1.0]), n_envs=N, normalize_obs=False, learning_starts=0, seed=0)
hist = fv.rl.cem_rl(agent, env, population=8, generations=10, episodes=4, gradient_steps=50, max_steps=15, sigma_init=0.05, seed=0)
print(len(hist["generation_best"]), hist["env_steps"])    # 10 generations, 10 * 8 * 4 * 15 steps
```

The agent ends holding the mean of the search distribution. `gradient_individuals=0` gives plain CEM. On Pendulum (3 seeds, 50,000 steps) it reached -602 on average against -1464 for plain CEM, but one of the three seeds did not learn, and it was not compared with TD3 alone.

## A step that cannot change the policy too much: TRPO

`fv.rl.Trpo` (Schulman et al., ICML 2015) takes the largest policy-gradient step whose mean KL divergence from the old policy stays below `max_kl` (a natural-gradient step found by conjugate gradient, shrunk by a line search until the limit holds), with a separate value network and GAE. Actions are discrete (`n_actions`) or continuous (`action_dim`: a Gaussian with a learned log-std; `act` returns raw samples, so clip them to your bounds). It is on-policy: `add` the consecutive steps of a rollout, `learn` trains on them and clears them.

```python
import numpy as np
import fosvirta as fv

# a one-step game: the context is one of 3 values, the agent is paid 1 for playing the same number
m = fv.rl.Trpo(3, n_actions=3, max_kl=0.02, value_lr=5e-3, gamma=0.9, policy_hidden=[fv.nn.Dense(16, "tanh")], value_hidden=[fv.nn.Dense(16, "tanh")], seed=0)
rng = np.random.default_rng(0)
for it in range(40):
    ctx = rng.integers(3, size=400)
    obs = np.eye(3, dtype=np.float32)[ctx]
    a = m.act(obs)                                  # 400 action indices
    r = (a == ctx).astype(np.float32)
    m.add(obs, a, r, obs, np.ones(400), np.zeros(400))
    stats = m.learn()                               # kl, surrogate_gain, step_fraction, value_loss
print(m.policy_output(np.eye(3, dtype=np.float32)).round(2))     # close to the identity: the right action in each context
```

`learn()` returns the KL of the accepted step (about `max_kl`) and `step_fraction`, the part of the full natural-gradient step the line search allowed (0 means no step was taken: none was safe, or, as at the end of the example above, the policy had converged and every advantage was zero). On CartPole it reached the maximum return of 500 on all three seeds tested; PPO reaches the same there, so this does not rank them.

## Weighted maximum likelihood: MPO

`fv.rl.Mpo` (Abdolmaleki et al., ICLR 2018) improves a Gaussian policy without the critic's gradient. For every state of a replay batch it draws actions from the target policy, weights them by `softmax(Q / eta)` (with `eta` chosen so the weights stay within `epsilon` of uniform in KL), and fits the policy to the weighted samples under a KL bound `epsilon_kl`. It is off-policy and for continuous actions. This version has one KL bound for the whole Gaussian and one-step critic targets.

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
m = fv.rl.Mpo(1, [-2.0], [2.0], gamma=0.9, lr_actor=2e-3, lr_critic=3e-3, tau=0.05, batch_size=128, seed=0)
x = rng.uniform(-1, 1, (3000, 1)).astype(np.float32)
a = rng.uniform(-2, 2, (3000, 1)).astype(np.float32)             # random actions: a logged dataset
r = (-(a - 1.5 * x) ** 2)[:, 0]                                     # best action is 1.5 x
m.add(x, a, r, x, np.ones(3000))                                    # every row ends its episode
for _ in range(8):
    stats = m.learn(250)                                            # critic_loss, eta, alpha, kl, policy_loss
print(m.act(np.array([[0.6]], np.float32)))                         # close to 0.9
```

`learn` returns the temperature `eta`, the multiplier `alpha` and the KL of the last step. On Pendulum with the default settings it learned (about -390 after 12,000 steps) but was behind the built-in TD3 (about -170), and the settings were not tuned.

## Learning from older policies: V-trace

Actors that act with a slightly old copy of the policy produce rows from a different policy than the one being trained. IMPALA (Espeholt et al., ICML 2018) corrects this with V-trace: each row's importance weight `min(rho_bar, pi(a|x) / mu(a|x))` scales the value targets and the policy gradient. `fv.rl.vtrace` is the correction on plain arrays; `fv.rl.Impala` is a discrete actor-critic built on it. `act` returns the log-probability that goes into each row, `add` takes one stream of consecutive steps (each call is its own stream, so it can come from any actor), and `learn` takes a gradient step on everything stored.

```python
import numpy as np
import fosvirta as fv

# two steps of one episode: the policy that acted played its actions with probability 0.5; the learner's policy plays them with 0.25 and 0.9
log_rho = np.log([0.25 / 0.5, 0.9 / 0.5])
vs, adv = fv.rl.vtrace(log_rho, rewards=[1.0, 2.0], values=[1.0, 1.5], next_values=[1.5, 0.0], end=[0, 1], gamma=0.9)
print(vs, adv)              # the value targets and the policy-gradient advantages

agent = fv.rl.Impala(4, 2, seed=0)
obs = np.random.default_rng(0).standard_normal((8, 4)).astype(np.float32)
a, logp = agent.act(obs)                                       # what an actor stores next to its rows
agent.add(obs, a, logp, np.ones(8), obs, np.zeros(8), np.zeros(8))
print(agent.learn()["mean_rho"])                                # 1.0: the learner's policy is the one that acted
```

The weights are clipped at `rho_bar` (default 1), so a row from a policy that is much older counts at most as much as a fresh one. On CartPole with six actors whose rows were 0 to 5 updates old, V-trace averaged 434 against 331 without the correction over three seeds; that difference is within the spread between seeds, so treat it as a hint. `correct=False` switches the correction off for your own comparison.

## Remembering: recurrent PPO

Frame stacking (`make_frame_stack`) lets an agent see the last few observations; for longer memory, `fv.rl.RecurrentPpo` carries an LSTM hidden state from step to step. The state is yours: `act` takes the `(h, c)` arrays of the environments it acts for and updates them in place (zero a row when its episode starts). For learning, store each environment's experience in sequences of `seq_len` steps with the state the sequence started from; `learn` replays them from that state (resetting it where an episode ended) and runs PPO epochs. Discrete actions, or continuous ones: pass `action_dim=A` (and `n_actions=0`) and `act` returns an `n x A` array of raw Gaussian samples with a learned, state-independent log standard deviation (`log_std`); clip them in your environment but store the raw ones.

```python
import numpy as np
import fosvirta as fv

# a memory task: a cue (+1 or -1) is shown at step 0 only, then 4 blank steps; at step 5 the agent must pick the action that matches the cue
N, EP, SEQ = 16, 6, 12
rng = np.random.default_rng(0)
cue, t = rng.integers(2, size=N), np.zeros(N, int)
def obs():
    o = np.zeros((N, 3), np.float32)
    o[:, 0] = np.where(t == 0, 2.0 * cue - 1.0, 0.0); o[:, 1] = (t == EP - 1); o[:, 2] = 1.0
    return o

m = fv.rl.RecurrentPpo(3, 2, lstm_units=24, seq_len=SEQ, gamma=0.95, lr=3e-3, seed=0)
h, c = np.zeros((N, m.state_size), np.float32), np.zeros((N, m.state_size), np.float32)
o, wins = obs(), []
for _ in range(120):
    h0, c0 = h.copy(), c.copy()
    O, A, LP, R, TE = [], [], [], [], []
    for _ in range(SEQ):
        a, lp = m.act(o, h, c)                                   # h and c are updated in place
        end = t == EP - 1
        r = np.where(end, (a == cue), 0.0).astype(np.float32)
        O.append(o); A.append(a); LP.append(lp); R.append(r); TE.append(end.astype(np.float32))
        t[:] = np.where(end, 0, t + 1); cue[end] = rng.integers(2, size=int(end.sum()))
        h[end] = 0.0; c[end] = 0.0                                # a new episode: forget
        o = obs()
    boot = m.value(o, h, c)
    for e in range(N):
        m.add_sequence(np.stack([x[e] for x in O]), [x[e] for x in A], [x[e] for x in LP], [x[e] for x in R], [x[e] for x in TE], np.zeros(SEQ), h0[e], c0[e], float(boot[e]))
    m.learn()
    wins.append(float(np.sum(R)) / (SEQ * N / EP))
print(np.mean(wins[-10:]))                                         # 1.0: it remembers the cue; without memory the best is 0.5
```

On this task three seeds of recurrent PPO reached a success rate of 1.00, and the feed-forward PPO agent with the same number of steps stayed at 0.46 to 0.50, as it must. The LSTM is a cell written for this module with its backward pass checked against finite differences, not the `fv.nn.LSTM` layer, which always starts from a zero state. The task is small and synthetic; the standard partially observed control tasks below were run as well.

## Remembering with Q-values: R2D2

`fv.rl.R2d2` (Kapturowski et al., ICLR 2019) is the value-based counterpart of `RecurrentPpo`: a DQN whose Q-function is an LSTM, trained from a replay of sequences. Each stored sequence carries the state the actor had when it started; the learner replays it from there, first through `burn_in` steps that only warm the state up (no gradient, because the stored state is stale), then through `seq_len` learning steps with `n_step` double-Q targets and value rescaling. A sequence holds `total_length` = `burn_in + seq_len + n_step` steps. As with `RecurrentPpo`, the `(h, c)` arrays are yours: `act` updates them in place and you zero a row when its episode starts. Replay is uniform by default; `prioritized=True` switches on the paper's prioritised sequence replay (a sequence's priority is `priority_eta` times its largest absolute TD error plus `1 - priority_eta` times the mean, drawn with probability proportional to `priority ** priority_alpha`, with importance weights `priority_beta`).

```python
import numpy as np
import fosvirta as fv

# the same memory task: a cue (+1 or -1) at step 0 only, the matching action is paid at step 5
N, EP = 16, 6
rng = np.random.default_rng(0)
cue, t = rng.integers(2, size=N), np.zeros(N, int)
def obs():
    o = np.zeros((N, 3), np.float32)
    o[:, 0] = np.where(t == 0, 2.0 * cue - 1.0, 0.0); o[:, 1] = (t == EP - 1); o[:, 2] = 1.0
    return o

m = fv.rl.R2d2(3, 2, lstm_units=24, burn_in=4, seq_len=8, n_step=3, gamma=0.95, lr=2e-3, target_update_interval=50, batch_size=32, seed=0)
L = m.total_length                                                     # 15 steps per stored sequence
eps = 0.4 ** (1 + 7 * np.arange(N) / (N - 1))                          # one exploration rate per environment
h, c = np.zeros((N, m.state_size), np.float32), np.zeros((N, m.state_size), np.float32)
o = obs()
for _ in range(150):
    h0, c0 = h.copy(), c.copy()
    O, A, R, E = [], [], [], []
    for _ in range(L):
        a = m.act(o, h, c, eps)                                       # epsilon-greedy; h and c updated in place
        end = t == EP - 1
        r = np.where(end, (a == cue), 0.0).astype(np.float32)
        O.append(o); A.append(a); R.append(r); E.append(end.astype(np.float32))
        t[:] = np.where(end, 0, t + 1); cue[end] = rng.integers(2, size=int(end.sum()))
        h[end] = 0.0; c[end] = 0.0
        o = obs()
    for e in range(N):
        m.add_sequence(np.stack([x[e] for x in O]), [x[e] for x in A], [x[e] for x in R], [x[e] for x in E], np.zeros(L), h0[e], c0[e])
    m.learn(8)
# greedy evaluation on fresh episodes
wins = 0.0
for _ in range(50):
    h[:], c[:], t[:] = 0.0, 0.0, 0
    cue[:] = rng.integers(2, size=N)
    for step in range(EP):
        a = m.act(obs(), h, c)
        if step == EP - 1:
            wins += float((a == cue).mean())
        t += 1
print(wins / 50)                                                      # close to 1.0: it remembers the cue (a memoryless agent gets 0.5)
```

Over three seeds R2D2 reached a greedy success rate of 1.00 on this task and the feed-forward DQN agent with the same number of steps stayed at 0.47 to 0.51. The task is small and synthetic; the paper's distributed actors are not part of it. Atari was not run (it needs an emulator and game files that fosvirta does not include); the standard partially observed control tasks below were run instead.

## Partially observed control benchmarks

The "-V" tasks of Ni, Eysenbach and Salakhutdinov (ICML 2022, arXiv:2110.05038; originally Meng et al. 2021) hide the velocities of a classic control task: **CartPole-V** shows the cart position and pole angle only, **Pendulum-V** shows cos and sin of the angle only. Without velocities a memoryless policy cannot tell which way things move. The dynamics are those of the Gymnasium CartPole and Pendulum, re-implemented in numpy (200-step episodes, 16 environments, greedy evaluation on 32 fresh episodes, 3 seeds, `python/check_pomdp_benchmarks.py` in the source tree):

| Task | Agent | Mean return | Per seed |
|---|---|---|---|
| CartPole-V (max 200) | `RecurrentPpo`, 614k steps | 76 | 200, 16, 13 |
| CartPole-V | `R2d2` uniform replay, 74k steps | 189 | 200, 186, 181 |
| CartPole-V | `R2d2` prioritised replay, 74k steps | 171 | 189, 200, 125 |
| CartPole-V | feed-forward `Agent("ppo")`, 614k steps | 42 | 42, 43, 43 |
| CartPole-V | feed-forward `Agent("dqn")`, 74k steps | 40 | 43, 34, 44 |
| Pendulum-V (random about -1200) | `RecurrentPpo`, continuous, 768k steps | -446 | -278, -717, -342 |
| Pendulum-V | feed-forward `Agent("ppo")`, 768k steps | -1104 | -1121, -1096, -1094 |

Read it with care. R2D2 solved CartPole-V on every seed; recurrent PPO solved it on one seed of three (it needs many more steps, and its settings were tuned on seed 1 only); prioritised replay did not beat uniform replay on this task. Pendulum-V is not solved by recurrent PPO in this budget, though it is far better than the feed-forward agent, which learns nothing useful. The rewards of Pendulum-V were scaled by 0.1 for both agents. Atari and other image benchmarks were not run.

## Weighted maximum likelihood on-policy: V-MPO

`fv.rl.VMpo` (Song et al., ICLR 2020) is the on-policy member of the MPO family. From a rollout it keeps the half of the rows with the largest advantages, weights them by `softmax(A / eta)` (the temperature `eta` comes from a dual problem that bounds how far the weights stray from the sampling distribution) and fits the policy to them by weighted maximum likelihood, with the KL divergence from the policy that collected the data held near `epsilon_alpha` by a multiplier `alpha`. It has the same interface as `Trpo`: discrete actions (`n_actions`) or Gaussian ones (`action_dim`), `add` the steps in time order, `learn` trains and clears them. Deviations from the paper: GAE returns, a multiplicative update of `alpha`, and a soft KL leash (in the CartPole runs the largest mean KL after an update was 0.06 against `epsilon_alpha` 0.01, so treat `epsilon_alpha` as a pull, not a hard limit; use `Trpo` when you need a hard one).

```python
import numpy as np
import fosvirta as fv

# a contextual game: the observation is a one-hot context, the action must equal it
rng = np.random.default_rng(0)
m = fv.rl.VMpo(3, n_actions=3, policy_lr=1e-2, value_lr=5e-3, gamma=0.9, seed=0)
for _ in range(60):
    ctx = rng.integers(3, size=400)
    obs = np.eye(3, dtype=np.float32)[ctx]
    a = m.act(obs)
    r = (a == ctx).astype(np.float32)
    m.add(obs, a, r, obs, np.ones(400), np.zeros(400))
    stats = m.learn()
print(np.argmax(m.policy_output(np.eye(3, dtype=np.float32)), axis=1))   # [0 1 2]: every context gets its own action
print(stats["kept"], stats["rows"])                                     # 200 of 400 rows kept
```

## Q-learning without a memory: PQN

`fv.rl.Pqn` (Gallici et al., ICLR 2025) needs no replay memory and no target network. Many environments step side by side, and every few steps the network learns from just these rows and forgets
them. That is simple and quick; layer normalisation keeps it stable. The environments may be anything that steps in rows:

```python
rng = np.random.default_rng(0)
cells, walkers = 12, 32                                              # a corridor: only its far end pays
agent = fv.rl.Pqn(cells, 2, n_envs=walkers, gamma=0.95, explore_steps=30_000, seed=0)
at, look = np.zeros(walkers, int), np.eye(cells, dtype=np.float32)
while agent.steps < 60_000:
    for _ in range(32):
        action = agent.act(look[at])
        after = np.clip(at + np.where(action == 1, 1, -1), 0, cells - 1)
        there = after == cells - 1
        agent.add(look[at], action, there.astype(float), look[after], there, np.zeros(walkers, bool))
        at = np.where(there, 0, after)
    agent.learn()
print("value at the start", agent.q(look[:1]).max().round(3), "of", round(0.95 ** (cells - 2), 3), "; always to the right:", (agent.act(look[:-1], explore=False) == 1).all())
```

On CartPole with 32 carts it reaches the full 500 on three of three seeds after 150,000 steps, in 3 seconds on a laptop. In the same time the `dqn` agent with its default options, which steps one cart, makes
50,000 steps and reaches 80 to 170.

## Fresh rows and a learned action value: REPPO

`fv.rl.Reppo` (Voelcker et al., 2025) learns from fresh rows only and forgets them, like PPO, but its policy follows the slope of a learned action value
instead of guessing from the actions it happened to try. It suits many fast environments and continuous actions. In our tests it needed fewer steps than PPO.

```python
class Pendulums:
    """n pendulums to swing up, 200 steps a round. Best is about -150 a round, random is about -1300."""
    def __init__(self, n, seed):
        self.rng, self.n, self.age = np.random.default_rng(seed), n, np.zeros(n, int)
        self.angle, self.speed = self.rng.uniform(-np.pi, np.pi, n), self.rng.uniform(-1, 1, n)
    def look(self):
        return np.stack([np.cos(self.angle), np.sin(self.angle), self.speed / 8], 1).astype(np.float32)
    def step(self, action):
        torque = np.clip(action.reshape(self.n), -2, 2)
        off = (self.angle + np.pi) % (2 * np.pi) - np.pi
        reward = -(off ** 2 + 0.1 * self.speed ** 2 + 0.001 * torque ** 2)
        self.speed = np.clip(self.speed + (15 * np.sin(self.angle) + 3 * torque) * 0.05, -8, 8)
        self.angle = self.angle + self.speed * 0.05
        self.age += 1
        after, cut = self.look(), self.age >= 200
        self.angle = np.where(cut, self.rng.uniform(-np.pi, np.pi, self.n), self.angle)
        self.speed = np.where(cut, self.rng.uniform(-1, 1, self.n), self.speed)
        self.age[cut] = 0
        return after, reward, np.zeros(self.n, bool), cut

def score(act, n=32):
    env, total = Pendulums(n, 777), 0
    for _ in range(200):
        total = total + env.step(act(env.look()))[1]
    return float(total.mean())

env = Pendulums(64, seed=1)
reppo = rl.Reppo(3, rl.Box([-2.0], [2.0]), n_envs=64, epochs=4, batch=512, lr=1e-3, gamma=0.98,
                 actor_hidden=[64, 64], critic_hidden=[64, 64], seed=1)
for round_ in range(40):
    for _ in range(64):
        obs = env.look()
        action = reppo.act(obs)
        after, reward, over, cut = env.step(action)
        reppo.add(obs, action, reward, after, over, cut)       # over: a real end; cut: only the time was up
    stats = reppo.learn()
print(f"after {reppo.steps:,} steps: {score(lambda o: reppo.act(o, explore=False)):.0f}")
```

A width in `actor_hidden` or `critic_hidden` stands for a dense layer, a layer normalisation and `silu`; the method needs the normalisation. The critic sees an
action as steps away from what the policy meant, which learned faster here than the paper's plain actions (`relative=False`).

## Steadier relatives of SAC: XQC, SimbaV2, FlashSAC

`sac` computes little per step, but what it has learned comes and goes. Three newer variants keep the numbers inside their networks at a fixed size. They compute much more for each step, and in return luck plays a smaller part.

```python
agent = rl.Agent("simbav2", 3, rl.Box([-2.0], [2.0]), hidden=[32, 32], lr=1e-3, gamma=0.98, gradient_steps=2, batch_size=128, seed=0)
agent.train(rl.Pendulum(), 6000)                               # about 30 seconds
print("score:", round(agent.evaluate(rl.Pendulum(), episodes=5)))
```

| | How | Made for |
|---|---|---|
| `xqc` (Palenicek et al. 2025) | a small network with batch normalisation | one environment and two updates a step |
| `simbav2` (Lee et al., ICML 2025) | residual blocks; every row and all weights have length 1 | few steps, and large networks |
| `flashsac` (2026) | residual blocks with batch normalisation, large batches, exploring noise that is held for some steps | hundreds of environments with few updates |

For `simbav2` and `flashsac` every number in `hidden` is one residual block, four times as wide inside, so all numbers must be the same: `hidden=[128, 128]` is the default. All three scale the rewards themselves.

How many of 16 learners, each from another start, swing the pendulum up (better than -200; -145 is the best, -1,500 random), with the settings of the example above:

| | after 3,000 steps | after 6,000 steps | the worst of the 16 then | computing for 6,000 steps |
|---|---|---|---|---|
| `sac` | 8 | 15 | -1,002 | 3 s |
| `xqc` | 0 | 14 | -485 | 14 s |
| `simbav2` | 14 | 16 | -147 | 30 s |
| `flashsac` | 15 | 16 | -144 | 38 s |

With 128 pendulums and only two updates for each step of them all, `simbav2` and `flashsac` reach -161 to -210 after 4,000 updates, `sac` and `xqc` no better than -850.

**Count the computing too.** Where a step costs nothing, the simple ones win: after 30 seconds of learning on 256 [buoys](#rafts-in-rapids-and-buoys-in-waves) `sac` earns 172 and 177, `simbav2` 71 and 68, `flashsac` 54 and 11, and
`xqc` starts well (114 and 103) and then forgets it again. So take `sac`, `rl.Reppo` or `ppo` for quick simulations, and `simbav2` where every step costs time or money. The papers show the strength of these three on machines with dozens of joints and
on graphics cards; that was not measured here.

Three of their parts work with other agents too:

- `noise_hold=16` (`sac`, `td3`, `ddpg` and the relatives): the noise of exploring stays the same for 1 to 16 steps, mostly few. It is meant for machines with inertia, which fresh noise at every step hardly moves.
- `lr_decay_steps=100_000, lr_end=0.3` (all agents): the learning rate falls in a straight line to 0.3 times its first value.
- the [layers](nn.md#deep-networks) `nn.Residual`, `nn.UnitNorm`, `nn.RMSNorm` and `nn.Scale`.

## Learning on the machine itself: Stream AC

`fv.rl.StreamAc` (Elsayed, Vasan and Mahmood, 2024) learns from each step once, the moment it happens, and forgets it. It keeps no memory of earlier steps and needs no batches, only
a few hundred kilobytes, so a small machine can go on learning for as long as it runs. That helps when the machine changes. Here eight motors, each with a learner of its own,
must hold still at a target; after a while somebody swaps their wires, and full power to the left means full power to the right:

```python
import numpy as np
from fosvirta import rl

rng, n, power = np.random.default_rng(0), 8, 3.0
agent = rl.StreamAc(2, rl.Box([-1.0], [1.0]), n_envs=n, hidden=[64, 64], gamma=0.9, seed=0)     # every row is a learner of its own
at, speed, away = rng.uniform(-1, 1, n), np.zeros(n), []
for step in range(40_000):
    if step == 20_000:
        power = -power                                         # the wires are swapped
    obs = np.stack([at, speed], 1)
    push = agent.act(obs)
    speed = speed + 0.1 * (power * push[:, 0] - speed)
    at = at + 0.1 * speed
    lost, over = np.abs(at) > 2, np.full(n, step % 100 == 99)
    reward = -at ** 2 - 0.01 * push[:, 0] ** 2 - 20 * lost
    agent.learn(obs, push, reward, np.stack([at, speed], 1), terminated=lost, truncated=over & ~lost)
    away.append(np.abs(at))
    at, speed = np.where(lost | over, rng.uniform(-1, 1, n), at), np.where(lost | over, 0, speed)

away = np.median(np.reshape(away, (400, 100, n))[:, 50:], axis=(1, 2))       # rounds of 100 steps, the second half of each
print(f"away from the target: {away[:5].mean():.2f} at first, {away[180:200].mean():.2f} after 20,000 steps")
print(f"with swapped wires: {away[200:205].mean():.2f} at first, {away[-20:].mean():.2f} after 20,000 more")
```

A step of one learner takes about 20 microseconds, so it keeps up with any real machine. The price is that it needs more steps than learners with a memory: a pendulum is swung up after
100,000 to 200,000 steps, against 2,000 to 8,000 with `simbav2` or `rl.TdMpc`. Now and then a single learner stays stuck for a long time, so run a few side by side if you can.

If time cuts your episodes off, give the learner the time that is left as one of its observations.

## The most reward within limits: SafePpo

Some things must not be traded against reward: heat, wear, a speed limit, the distance to people. `fv.rl.SafePpo` takes costs beside the reward, each with a
`rl.SafeLimit`:

- `SafeLimit("price", limit=0.25)`: the mean cost a step stays below 0.25. A controller raises the price of the cost until the limit holds (Stooke et al., 2020).
- `SafeLimit("end")`: a cost above 0 should not happen at all. The further a line is crossed, the likelier the learner treats the future as ended (Chane-Sane et al., 2024).
  Rewards should be mostly above 0 for this.

```python
class Runners:
    """Faster is better (at most 2), but above 1 it gets dangerous."""
    def __init__(self, n):
        self.speed, self.age = np.zeros(n), np.zeros(n, int)
    def look(self):
        return np.stack([self.speed, np.ones(len(self.speed))], 1).astype(np.float32)
    def step(self, action):
        self.speed = 0.8 * self.speed + 0.4 * np.clip(action.ravel(), -1, 1)
        self.age += 1
        after, reward, cut = self.look(), self.speed.copy(), self.age >= 100
        self.speed[cut], self.age[cut] = 0, 0
        return after, reward, np.maximum(after[:, 0] - 1.0, 0), np.zeros(len(cut), bool), cut

def top_speed(limits):
    env = Runners(64)
    agent = rl.SafePpo(2, rl.Box([-1.0], [1.0]), limits, n_envs=64, policy_hidden=[32, 32], value_hidden=[32, 32], lr=1e-3,
                       gamma=0.95, cost_gamma=0.95, batch=512, seed=3)
    for _ in range(60):
        for _ in range(64):
            obs = env.look()
            action = agent.act(obs)
            after, reward, cost, over, cut = env.step(action)
            agent.add(obs, action, reward, cost[:, None], after, over, cut)
        agent.learn()
    env = Runners(64)
    for _ in range(50):
        env.step(agent.act(env.look(), explore=False))
    return env.speed.mean()

print(f"without a limit it runs {top_speed([rl.SafeLimit('price', limit=1e9)]):.2f}, with one {top_speed([rl.SafeLimit('end')]):.2f}")
```

This is a learned policy, not a proof: for hard guarantees put a [safety filter](planning.md#a-safety-filter-for-many-agents) behind it.

## Planning in a learned model: TD-MPC2

`fv.rl.TdMpc` (Hansen et al., ICLR 2024) learns a small model of the environment: how a compressed state goes on, which rewards come, what the future is worth. For every
action it tries many plans in that model and takes the best. It needs few steps in the real world and much computing for each, so it suits slow simulations and real machines.

```python
env = Pendulums(8, seed=1)
planner = rl.TdMpc(3, rl.Box([-2.0], [2.0]), n_envs=8, latent=32, encoder_hidden=[64], hidden=[64, 64],
                   samples=128, iterations=3, start=800, lr=1e-3, seed=1)
while planner.rows < 4000:
    obs = env.look()
    action = planner.act(obs)
    after, reward, over, cut = env.step(action)
    planner.observe(obs, action, reward, after, over, cut)
    planner.learn(4)                                           # one update for every two rows

plans = np.random.default_rng(0).uniform(-2, 2, (100, 5, 1)).astype(np.float32)
test = Pendulums(100, seed=5)
dreamt = planner.imagine(test.look(), plans)                   # rewards of the next five steps, without the environment
real = np.stack([test.step(plans[:, k])[1] for k in range(5)], 1)
print(f"rewards foreseen to {np.abs(dreamt - real).mean():.2f}, they differ by {real.std():.2f}")
```

The defaults are smaller than the paper's: for hard tasks raise `latent`, `samples` and the widths, and expect hours without a graphics card.

**Give it numbers of about -1 to 1.** Divide every value of the observation by its usual largest size. This learner is sensitive to it, as the table shows.

**Without thinking.** `act(obs, plan=False)` asks only the learned policy: 60 microseconds instead of 2 milliseconds. It learns from the critics, not from the plans. With `imitate=True` (Bootstrapped MPC,
Wang et al., ICLR 2025) it learns to do what the plans did, and old rows are thought about again from time to time, as the model gets better. So learn with plans, and then let the policy run alone on the
small computer of the machine. Pendulum, 8,000 steps, means of four learners (-150 is good, -1,200 random):

| | the policy alone | with planning |
|---|---|---|
| speed as it is, up to 8 | -680 | -322 |
| the same with `imitate=True` | -321 | -196 |
| speed divided by 8 | -283 | -265 |
| the same with `imitate=True` | **-221** | -238 |

Learning takes 5 to 30% longer with it.

## Planning with a learned model: MuZero

`fv.rl.MuZero` (Schrittwieser et al., Nature 2020) learns a model that is used only for planning. Three networks: a representation `h(obs)` that makes a latent state, a dynamics `g(latent, action)` that predicts the next latent state and the reward, and a prediction `f(latent)` that gives a policy and a value. Acting runs a Monte-Carlo tree search in the latent space, with PUCT selection. The search's visit counts become the policy target, and the model is trained by unrolling it along the actions really taken. The loop is yours: `act` returns `(action, policy, value)`; after stepping the environment you pass them to `observe`, close the episode with `end_episode`, and call `learn`. Discrete actions and one agent; values and rewards are regressed as scalars after the `sign(x)(sqrt(|x|+1)-1)` rescaling instead of the paper's categorical supports, and replay is uniform.

```python
import numpy as np
import fosvirta as fv

# a corridor of 7 cells: start at 3, actions left / right, reward 1 at cell 6
def obs(pos):
    return np.array([pos / 6.0], np.float32)

m = fv.rl.MuZero(1, 2, latent_dim=8, hidden=[32], num_simulations=12, gamma=0.9, unroll_steps=3, td_steps=5, batch_size=32, lr=3e-3, seed=4)
for episode in range(80):
    pos, t, done = 3, 0, False
    while not done and t < 20:
        a, policy, value = m.act(obs(pos))
        new = int(np.clip(pos + (1 if a else -1), 0, 6))
        done = new == 6
        m.observe(obs(pos), a, 1.0 if done else 0.0, policy, value)
        pos, t = new, t + 1
    m.end_episode(obs(pos), terminated=done)                   # a cut episode (terminated=False) bootstraps from its last observation
    m.learn(8)
pos, steps = 3, 0
while pos != 6 and steps < 20:                                   # greedy search with the learned model
    pos = int(np.clip(pos + (1 if m.act(obs(pos), explore=False)[0] else -1), 0, 6))
    steps += 1
print(steps)                                                     # 3: straight to the goal
print(m.value(obs(5)) > m.value(obs(0)))                         # True: the value rises toward the goal
```

`gumbel=True` switches to a better search for few simulations (Danihelka et al., ICLR 2022): it tries promising actions in a knock-out and always improves on the policy. With 2 to 4
simulations a move, 34 of 40 runs in a corridor like this one learned the way, against 19 with the older search; from 16 simulations on there is little difference. `random_share` (0.05) of the
explored steps then take any action, so that a policy that is sure of the wrong one finds out.

**When steps are expensive**, add the two parts of EfficientZero (Ye et al., NeurIPS 2021):

- `reanalyse=8`: before every step of training, 8 old positions are searched again with the model of today, and teach that better policy and value. Not with the older search and few simulations: that made it worse.
- `consistency=2.0`: what the model foresees should look like what really came. So it learns from every observation, not only from rewards.

CartPole, 8,000 steps, mean and worst of twelve learners (200 is the best):

| | 20 simulations a move | 5 simulations |
|---|---|---|
| the older search | 92 (9) | 43 (9) |
| `gumbel=True` | 127 (50) | 121 (33) |
| `gumbel=True, reanalyse=8, consistency=2.0` | **184** (116) | **170** (136) |

They cost two to three times the time for learning.

As it comes, without these options, three learners reached 111, 177 and 184 of 200 on CartPole after 400 episodes (31k to 57k steps; a random policy scores 27). That is not sample-efficient: the built-in DQN with the same number of steps scored 500, 486 and 118 on its own CartPole (500-step limit, so only a rough context). Atari and board games were not run.

## Learning in imagination: a Dreamer-style agent

`fv.rl.Dreamer` learns a recurrent world model from the agent's own experience and trains its policy and value function only on rollouts imagined inside that model (Hafner et al., ICLR 2020, arXiv:1912.01603; the REINFORCE actor with normalised returns follows arXiv:2301.04104). The model: an encoder, an LSTM whose state is everything the agent remembers, and heads that predict the observation, the reward, whether the episode terminates, and the next embedding. Imagining a step needs no observation: the predicted embedding stands in for it. The actor and critic then train on `horizon`-step imagined rollouts from the states of real stored sequences (lambda-returns with the predicted rewards and terminations).

**It is not the paper's agent.** The latent state is deterministic (an LSTM state, no stochastic latent and no KL term), values and rewards are regressed directly (no symlog or two-hot), and there is no slow target critic. Treat it as a recurrent world model plus actor-critic in imagination, in the spirit of PlaNet and Dreamer.

The model state of each environment is a row of `state` (`state_size` floats, zeros at an episode's start), updated in place by `act`. `observe` records one step (a terminated episode closes itself; call `end_episode` for one cut by a time limit). `imagine` rolls a sequence of actions through the model and returns the predicted rewards and termination probabilities, which also makes the model usable for planning of your own.

```python
import numpy as np
import fosvirta as fv

# a corridor of 7 cells: start at 3, actions left / right, reward 1 at cell 6 (the episode ends there)
def obs(pos):
    return np.array([pos / 6.0], np.float32)

m = fv.rl.Dreamer(1, n_actions=2, embed_dim=8, lstm_units=24, hidden=[32], seq_len=8, burn_in=1, batch_size=12, horizon=8,
                  gamma=0.9, model_lr=3e-3, actor_lr=3e-3, critic_lr=3e-3, seed=5)
for episode in range(120):
    state = np.zeros((1, m.state_size), np.float32)
    pos, t, done = 3, 0, False
    while not done and t < 20:
        a = int(m.act(obs(pos)[None], state)[0])
        new = int(np.clip(pos + (1 if a else -1), 0, 6))
        done = new == 6
        m.observe(obs(pos), [a], 1.0 if done else 0.0, done)
        pos, t = new, t + 1
    m.end_episode()
    m.learn(6)
state = np.zeros((1, m.state_size), np.float32)
pos, steps = 3, 0
while pos != 6 and steps < 20:                                   # greedy policy, never trained on a real step directly
    pos = int(np.clip(pos + (1 if m.act(obs(pos)[None], state, explore=False)[0] else -1), 0, 6))
    steps += 1
print(steps)                                                     # 3: straight to the goal
rewards, term = m.imagine(obs(3), np.zeros(m.state_size, np.float32), np.ones((3, 1), np.float32))
print(rewards[2] > 0.5)                                          # True: the model foresees the reward after three steps to the right
```

On CartPole (200-step limit, standard dynamics in numpy), three seeds each reached the maximum greedy return of 200 after 300 episodes (54k to 57k environment steps; random policy 27), with settings chosen once and not tuned. It is slow: about 9 minutes per run on one CPU thread, since every environment step brings a world-model update and an imagined rollout; the built-in DQN with the same number of steps scored 80, 474 and 132 on its own CartPole (500-step limit, so only rough context). Atari, image observations and the DeepMind Control Suite were not run.

## Useful options

| Area | Options |
|---|---|
| inputs | `normalize_obs`, `reward_scale` |
| replay | `buffer_size`, `batch_size`, `learning_starts`, `train_every`, `gradient_steps`, `n_step`, `prioritized` |
| exploration | `exploration="epsilon"` with `eps_start`, `eps_end`, `eps_decay_steps`; or `"boltzmann"` |
| exploration across environments | `apex_epsilon=True` (dqn family, `n_envs > 1`): environment `i` keeps its own fixed epsilon `apex_base ** (1 + apex_alpha * i / (n_envs - 1))` (0.4 and 7: from 0.4 down to 0.0007 with 4 environments), as the actors of Ape-X do |
| noisy nets | `noisy_nets=True` (dqn family) turns every dense layer of the Q network into a `fv.nn.NoisyDense`, learned weight noise redrawn at every acting and learning step (`noisy_sigma`, 0.5, is the initial scale); set `exploration="none"`. On CartPole they learn (92) but do worse than epsilon-greedy (138) and than no exploration (189) at 40,000 steps: they are for tasks where exploration is the bottleneck |
| offline | `bc_weight` (TD3+BC), `cql_alpha` (conservative Q-learning; dqn family and continuous sac, with `cql_samples`), see [Offline learning](offline.md) |
| target networks | `target_update_interval` (hard copies) or `tau` (soft updates) |
| SAC | `init_alpha`, `auto_alpha`, `target_entropy`; `noise_hold` (also TD3) |
| TD3 | `policy_delay`, `explore_noise`, `target_noise`, `noise_clip` |
| PPO / A2C | `n_steps`, `epochs`, `minibatch_size`, `gae_lambda`, `clip_range`, `ent_coef`, `vf_coef`, `target_kl` |
| priors | `explore_probs` (how often each action is drawn when exploring), `init_action` (the untrained policy's mean action) |
| learning rates | `lr`, or `optimizer=`, `actor_optimizer=`, `critic_optimizer=` with any `fosvirta.nn` optimizer; `lr_decay_steps`, `lr_end` |

`help(fv.rl.Agent)` lists them all.

## Safety and action masks

- `act(obs, mask=...)` forbids actions (discrete); environments can supply masks with `action_masks()`.
- `rl.Shield(env, barrier)` (discrete actions) allows only actions that keep a safety value `h >= 0`, such as
  clearance from obstacles, from dropping too fast (a control barrier function). The agent never takes another
  action, even while exploring. `rl.cbf_mask` computes the same mask for your own loop.
- `rl.Residual(env, base)` learns a correction on top of an existing controller.

## Sparse goals: Hindsight Experience Replay

When the reward is 1 only on reaching a goal, an agent rarely sees a reward. Hindsight Experience Replay
(Andrychowicz et al., NeurIPS 2017) stores each episode again with a goal the episode did reach, so even a failed
episode shows how to reach somewhere. Nothing about your task is built in: the observation holds the goal as a slice
(`desired_offset`, `goal_dim`), the goal reached is another slice or your `achieved_fn`, and the reward is the sparse
default (0 within `tolerance`, else -1) or your `reward_fn(achieved, desired)`.

```python
import numpy as np
from fosvirta import rl

N = 8
class Reach:                                    # a point moves 0.1 per step to a goal; observation (x, y, goal_x, goal_y)
    def __init__(self): self.p, self.g, self.t = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros(N, int)
    def obs(self, i=slice(None)): return np.hstack([self.p[i], self.g[i]]).astype(np.float32)
    def reset(self, idx, seeds):
        for i, s in zip(idx, seeds):
            r = np.random.default_rng(int(s)); self.p[i], self.g[i], self.t[i] = r.uniform(-.8, .8, 2), r.uniform(-.8, .8, 2), 0
        return self.obs(idx)
    def step(self, a):
        self.p = np.clip(self.p + 0.1 * np.clip(a, -1, 1), -1, 1); self.t += 1
        ok = np.linalg.norm(self.p - self.g, axis=1) <= 0.05
        return self.obs(), np.where(ok, 0.0, -1.0), np.zeros(N, bool), self.t >= 30

e = Reach()
env = rl.BatchEnv(N, 4, rl.Box([-1, -1], [1, 1]), e.reset, e.step)
agent = rl.Agent("sac", 4, rl.Box([-1, -1], [1, 1]), n_envs=N, hidden=[64, 64], gamma=0.9, learning_starts=500)
out = rl.train_her(agent, env, 3000, goal_dim=2, desired_offset=2, achieved_offset=0, k=4, tolerance=0.05)
print(out["episodes"], "episodes, reached the goal in", int(out["episode_success"].sum()))
```

In your own loop use `rl.HerRecorder(agent, goal_dim=..., desired_offset=...)` and call `recorder.step(...)` after every
step. The same hooks take any other data: `agent.add_transitions(obs, action, reward, next_obs, terminated)` puts
rows from demonstrations, logs or a model into an off-policy agent's replay memory, and `agent.learn(n)` runs `n`
gradient steps on it.

## Exploration bonus: Random Network Distillation

When rewards are rare or a small reward lures the agent into staying put, add a bonus for going somewhere new.
`rl.Rnd` (Burda et al., ICLR 2019) is a separate module, not tied to an agent: a fixed random network maps an
observation to features, a second network learns to copy it on the observations seen, and its error is large for
observations that are new. Add `rnd.bonus(next_obs)` to the reward you give `observe`:

```python
import numpy as np
from fosvirta import rl

rnd = rl.Rnd(1, seed=0, lr=3e-3)
visited = np.linspace(0, 0.3, 64, dtype=np.float32)[:, None]      # places the agent has been
for _ in range(200):
    rnd.update(visited)
new_place = np.array([[0.9]], np.float32)
print("known place:", float(rnd.bonus(visited[:1])[0]), " new place:", float(rnd.bonus(new_place)[0]))
```

`bonus_and_update(obs)` returns the bonus the rows had before the predictor saw them, then learns from them. In a
60-cell corridor with a small lure at the left end and +1 at the right end, a DQN agent with `0.1 * bonus` reached
the end in 2, 10 and 75 episodes (three seeds) and was at cell 59 every time; the same agent without it got no
further than cell 25, 23 and 37 and never finished.

### Curiosity about what you can change: ICM

`rl.Icm` (Pathak et al., ICML 2017) gives a bonus for transitions the agent cannot yet predict, measured in features
learned by an inverse model (guess the action from two observations), so parts of the observation that the actions
cannot change, such as noise, do not count as new. It takes the action too:
`icm.bonus_and_update(obs, action, next_obs)`. The bonus is a raw squared error, so its scale needs tuning: on the
corridor above, `rl.Icm(1, n_actions=2)` with `10 * bonus` reached the end in 34, 94 and 43 episodes (three seeds), `1 * bonus`
changed nothing (0 episodes).

## Learning a model of the environment

`rl.Dynamics` is an ensemble of networks that predict the next observation and the reward from an observation and an
action. You feed it real rows, `fit` it, ask for one step (`predict`, with `disagreement`, the spread of the members,
large where the model has not seen data) or short episodes in the model (`rollout`, with a policy function and an
optional termination function). The rows go to an off-policy agent with `agent.add_transitions`, which is the model-based
loop of MBPO (Janner et al., NeurIPS 2019); nothing about your task is built in.

```python
import numpy as np
from fosvirta import rl

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, (2000, 1)).astype(np.float32)
a = rng.uniform(-1, 1, (2000, 1)).astype(np.float32)
x2 = x + 0.3 * a                                                    # the real dynamics: x' = x + 0.3 a
model = rl.Dynamics(1, action_low=[-1], action_high=[1], ensemble=3, hidden=[32, 32], lr=2e-3, seed=0)
model.add(x, a, -(x2 ** 2)[:, 0], x2)
model.fit(60)
print("predicted next x for x=0.5, a=1:", model.predict(np.array([[0.5]], np.float32), np.array([[1.0]], np.float32), member=-2)["next_obs"].ravel(), "(true 0.8)")
rows = model.rollout(np.array([[0.9], [-0.7]], np.float32), lambda o: np.clip(-o, -1, 1), horizon=4)
print(len(rows["reward"]), "model rows; x shrinks:", rows["next_obs"][-2:].ravel())
```

The members are deterministic networks, so `disagreement` is their spread rather than a learned variance. On the pendulum
the model's one-step error was 0.001 on the angle's cosine and sine and 0.007 on the angular velocity (reward error 0.032
against a spread of 3.88). In a loop with SAC and 2,500 real steps, MBPO reached a return of -216 against -992 for plain SAC,
but plain SAC with 4 gradient steps per step reached -209: on this task the gain comes from the extra updates, not from
the model's rows.

## Several agents, one team reward: QMIX

`rl.Qmix` (Rashid et al., ICML 2018) is for teams with discrete actions and one shared reward. One Q network, shared by
the agents (it also sees the agent's index), scores each agent's actions from its own observation. A mixing network
combines the chosen values into one team value using the global state, with non-negative weights, so the greedy
joint action is every agent's own greedy action: agents act from their own observations, and only training sees
the state. A row is a whole team step.

```python
import numpy as np
from fosvirta import rl

L, C = 9, 4                                      # two agents on a line of 9 cells; +1 when both stand on the centre
q = rl.Qmix(2, 1, 2, 3, hidden=[32, 32], mix_embed=16, hyper_hidden=32, gamma=0.95, lr=2e-3, tau=0.02, seed=1)
team = lambda p: (np.array([[[p[0] / 8], [p[1] / 8]]], np.float32), np.array([[p[0] / 8, p[1] / 8]], np.float32))
rng = np.random.default_rng(0)
for episode in range(600):
    p = list(rng.integers(0, L, 2))
    for t in range(20):
        obs, state = team(p)
        a = q.act(obs, epsilon=max(0.05, 1 - episode / 360))[0]       # each agent: 0 left, 1 stay, 2 right
        p = [int(np.clip(p[i] + int(a[i]) - 1, 0, L - 1)) for i in range(2)]
        done = p == [C, C]
        obs2, state2 = team(p)
        q.add(obs, state, a[None], [1.0 if done else -0.01], obs2, state2, [done])
        q.learn(2)
        if done:
            break
obs, state = team([0, 8])
print("greedy actions from the two ends:", q.act(obs)[0], "(0 = left or 2 = right: towards the centre)")
```

On this task, with each agent seeing only its own position, the team met on the centre in 100% of 100 greedy
episodes after 1,500 episodes (4 s), against 25% for random actions.

## Search without gradients: Augmented Random Search

`rl.ars` (Mania, Guy and Recht, NeurIPS 2018) improves a linear policy by random search: each iteration plays
perturbed copies of the policy, keeps the best directions and steps along them. It needs a batched environment
(`rl.BatchEnv` or a built-in one) and no network, no replay and no gradients, so a run takes seconds, and the result
depends on the seed only, not on the number of environments or threads.

```python
import numpy as np
from fosvirta import rl

N = 8
class Reach:                                   # a point moves 0.1 per step to a goal; reward = minus the distance
    def __init__(self): self.p, self.g, self.t = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros(N, int)
    def obs(self, i=slice(None)): return np.hstack([self.p[i], self.g[i]]).astype(np.float32)
    def reset(self, idx, seeds):
        for i, s in zip(idx, seeds):
            r = np.random.default_rng(int(s)); self.p[i], self.g[i], self.t[i] = r.uniform(-.8, .8, 2), r.uniform(-.8, .8, 2), 0
        return self.obs(idx)
    def step(self, a):
        self.p = np.clip(self.p + 0.1 * np.clip(a, -1, 1), -1, 1); self.t += 1
        return self.obs(), -np.linalg.norm(self.p - self.g, axis=1), np.zeros(N, bool), self.t >= 40

e = Reach()
env = rl.BatchEnv(N, 4, rl.Box([-1, -1], [1, 1]), e.reset, e.step)
policy, history = rl.ars(env, iterations=30, max_steps=40, noise=0.1, step=0.1)
print("return:", round(policy.evaluate(env, 32, max_steps=40), 1), "(first iteration:", round(history["iteration_return"][0], 1), ")")
print(policy.act(np.array([[0, 0, 0.5, 0.0]], np.float32)))   # moves right, towards the goal
```

Discrete action spaces take the argmax of the linear outputs. `normalize_obs=True` (default) keeps a running mean and
deviation of every state seen, as the paper does.

## In which conditions to practise

An agent that has only ever flown one drone in still air fails with another drone in wind. So masses, winds and sensor noise should vary while it learns, but not faster than it can follow.
`WideningConditions` starts near the ordinary and spreads each number as far as the agent still succeeds often enough (DORAEMON, ICLR 2024):

```python
c = fv.rl.WideningConditions({"mass": (0.5, 1.0, 3.0), "wind": (0.0, 1.0, 12.0)}, success=0.7, seed=0)   # low, ordinary, high
strength = 13.0
while c.updates < 60:
    x = c.sample(64)                                                     # conditions for 64 episodes
    went_well = 9.81 * x[:, 0] + 0.5 * x[:, 1] < strength                # stands for running them
    if c.tell(x, went_well):
        strength += 0.15                                                 # stands for the agent's learning
print("90% of the practice:", {k: (round(a, 1), round(b, 1)) for k, (a, b) in c.between(0.9).items()}, "; success", round(c.success_rate, 2))
```

For numbered levels (maps, seeds) there is `LevelReplay`: it goes back to the levels with most left to learn and to those not seen for long (prioritized level replay, ICML 2021).

```python
levels = fv.rl.LevelReplay(200, sharp=1.0, seed=0)
for _ in range(500):
    level = levels.next()
    left_to_learn = 1.0 if level % 10 == 0 else 0.1                      # e.g. the mean size of the value errors in the episode
    levels.tell(level, left_to_learn)
print("seen", levels.seen, "levels; chance that a hard one comes next", levels.chances[::10].sum().round(2))
```

Neither knows anything about the agent, so they work with every algorithm here and with your own.

## Exporting a policy

Trained agents export to ONNX (with optional action masks), to a self-contained header file, and to the browser. See
[Deploying models](deploy.md).

Next: [Anomaly detection](anomaly.md).
