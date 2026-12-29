# Offline learning and imitation

Sometimes you have rows from a controller, a person or an old policy, and no safe way to run the environment while
learning. An off-policy agent (`dqn` family, `sac`, `td3`, `ddpg`) takes rows from any source with
`agent.add_transitions(obs, action, reward, next_obs, terminated)`, learns from them with `agent.learn(steps)`, and can be
cloned from a demonstrator with `agent.behaviour_clone(obs, actions)`. Actions are as the agent acts: the index
(discrete) or the vector in the environment's units.

## Why plain learning fails on a fixed dataset

The critic is asked about actions the data never took, extrapolates, and the policy walks to where the critic is
wrong. Two options in `rl.Agent` correct that:

| Option | Algorithm | What it does |
|---|---|---|
| `bc_weight=2.5` (`td3`, `ddpg`) | TD3+BC, Fujimoto and Gu, NeurIPS 2021 | the actor also pays for leaving the data's actions: maximize `lambda Q - (pi(s) - a)^2`, `lambda = bc_weight / mean|Q|` |
| `cql_alpha=1.0` (`dqn`, `double_dqn`, `dueling_dqn`; and `sac` with continuous actions, see below) | Conservative Q-learning, Kumar et al., NeurIPS 2020 | adds `alpha (logsumexp Q(s, .) - Q(s, a_data))`, which keeps Q low on actions the data never took |

On the pendulum, from 20,000 rows of a half-trained policy (mean return -681, one seed), plain offline TD3 collapses to
-1069, behaviour cloning copies the data (-687), and TD3+BC does better than the data it learned from (-444). On
CartPole, plain offline DQN gets 10, CQL and cloning get 169.

```python
import numpy as np
from fosvirta import rl

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, (2000, 1)).astype(np.float32)
a = np.clip(-x + rng.uniform(-0.5, 0.5, x.shape), -1, 1).astype(np.float32)   # the data: a noisy good action
reward = -((a + x) ** 2)[:, 0]                                                 # best action is -x
agent = rl.Agent("td3", 1, rl.Box([-1], [1]), hidden=[32, 32], bc_weight=2.5, normalize_obs=False, seed=0)
agent.add_transitions(x, a, reward, np.zeros_like(x), np.ones(2000))
agent.learn(1500)
probe = np.array([[-0.6], [0.0], [0.6]], np.float32)
print(np.round(agent.act(probe, explore=False), 2).ravel(), "(best actions: 0.6, 0.0, -0.6)")
```

## Cloning a demonstrator

`agent.behaviour_clone(obs, actions, epochs=10)` trains the policy by supervised learning (cross-entropy for discrete
actions, squared error of the mean action for continuous ones), for every algorithm. For DAgger (Ross et al.,
AISTATS 2011) the learner drives, the expert labels the states it visits, and you call `behaviour_clone` again on all
the rows so far:

```python
import numpy as np
from fosvirta import rl

cart = rl.CartPole()
expert = lambda o: 1 if (o[2] + 0.5 * o[3]) > 0 else 0        # a hand-written balancer
learner = rl.Agent("dqn", 4, rl.Discrete(2), seed=4)
O, A = [], []
o, _ = cart.reset(seed=3)
for round_ in range(6):
    for _ in range(1500):
        a = expert(o) if round_ == 0 else int(learner.act(o[None], explore=False)[0])
        O.append(o); A.append(expert(o))                      # the expert labels the visited state
        o, r, terminated, truncated, _ = cart.step(a)
        if terminated or truncated:
            o, _ = cart.reset()
    learner.behaviour_clone(np.array(O, np.float32), np.array(A, np.float32)[:, None], epochs=15)
print("return of the cloned learner:", learner.evaluate(cart, 5))
```

For a dueling or plain `dqn` the Q-values are the logits after cloning, so they are not returns: fine for acting, but
continue with `learn` only from rows with rewards.

### Conservative Q-learning with continuous actions

For `sac` with a `Box` action space, `cql_alpha` adds the CQL(H) penalty: the log-sum-exp of Q over `cql_samples` (10) uniform actions and `cql_samples` actions of the current policy at `s` and at `s'` each (importance-weighted by their sampling density), minus Q of the dataset action, times `cql_alpha`. Q is pushed down on actions the data never contains, so the policy stays near them. Not implemented: the Lagrangian version that tunes `alpha` by itself.

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
n = 2000
x = rng.uniform(-1, 1, (n, 1)).astype(np.float32)
a = (-0.5 + 0.1 * rng.uniform(-1, 1, (n, 1))).astype(np.float32)       # the data only ever plays actions near -0.5
agent = fv.rl.Agent("sac", 1, fv.rl.Box([-1.0], [1.0]), hidden=[32, 32], normalize_obs=False, auto_alpha=False,
                    init_alpha=0.01, batch_size=64, cql_alpha=5.0, seed=1)
agent.add_transitions(x, a, np.zeros(n, np.float32), np.zeros((n, 1), np.float32), np.ones(n, np.float32))
agent.learn(1500)
print(agent.act(np.array([[-0.7], [0.3], [0.8]], np.float32), explore=False).ravel())    # all close to -0.5
```

On the pendulum dataset above (20,000 rows of the -681 policy, 20,000 steps, three seeds), plain offline SAC collapses to -1614, worse than random; `cql_alpha=1` reaches -445 (-454, -538, -343), better than the policy that produced the data, and `cql_alpha=5` -666, more conservative. On 20,000 rows of a hand-written controller with soft actions (mean return -170; 6,000 steps, three seeds), `cql_alpha=1` reaches -165 and `cql_alpha=5` -168, plain offline SAC -1384. On the narrow-action game, the greedy action of plain SAC is up to 1.0 away from the data's band on one of three seeds (0.28, 0.15, 1.01); with CQL it stays within 0.03.

It depends on the data. From the rows of another controller, one that jumps between the limits of the action (mean return -178), SAC with CQL gets no further than -1265 in 10,000 steps, and other learning rates or a smaller scale of the rewards did not help; TD3+BC reaches -152 from the same rows. So try `bc_weight` and `Iql` (below) on your rows as well.

## Implicit Q-learning

`rl.Iql` (Kostrikov et al., ICLR 2022) is a separate class for continuous actions that learns from rows alone and
never asks the critic about an action outside the data. A value network `V(s)` is fitted to the upper end (the
`expectile`) of the critic's values of the data's own actions, the critics learn through `V(s')`, and the policy copies
the data's actions weighted by `exp(beta (Q - V))`. So it can pick the good actions out of data that is mostly poor,
which cloning cannot do.

```python
import numpy as np
from fosvirta import rl

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, (3000, 1)).astype(np.float32)
a = rng.uniform(-1, 1, (3000, 1)).astype(np.float32)                 # random actions
reward = (-4 * (a + x) ** 2)[:, 0]                                    # the best action is -x
iql = rl.Iql(1, [-1], [1], hidden=[32, 32], lr=1e-3, batch_size=128, seed=0, num_threads=1)
iql.add(x, a, reward, np.zeros_like(x), np.ones(3000))
iql.train(3000)
probe = np.array([[-0.6], [0.6]], np.float32)
print(iql.act(probe).ravel().round(2), "(random data, so cloning would give about 0; the best are 0.6 and -0.6)")
```

On the pendulum rows above, IQL reached -450 against -687 for cloning (one seed). `iql.value(obs)` gives `V(s)`.

## Several actions at once: ChunkQ

People and scripts do not decide anew twenty times a second. They choose a way, "around the tree on the left", and keep to
it for a while. `rl.ChunkQ` (Q-chunking; Li, Zhou and Levine, NeurIPS 2025) learns from recorded rows in the same manner:
it decides on `chunk` actions at once and plays them one after the other. A flow model learns how the recorded data act,
several ways side by side where there are several, and the critic picks the best of 16 draws. For continuous actions.

Here a script has walked around a tree 400 times, half of them on each side; to come by below pays 1, above 0.5:

```python
import numpy as np
from fosvirta import rl

def step(at, action):
    """A tenth of the action; a tree of radius 0.2 stands at (0.5, 0), the goal behind it at x = 1"""
    at = at + 0.1 * np.clip(action, -1, 1)
    tree, there = np.hypot(at[:, 0] - 0.5, at[:, 1]) < 0.2, at[:, 0] >= 1
    return at, np.where(tree | ~there, 0.0, np.where(at[:, 1] < 0, 1.0, 0.5)), tree | there

rng, rows = np.random.default_rng(0), []
for walk in range(400):
    at, side, pace, ended = np.zeros((1, 2)), rng.choice([-1, 1]), rng.uniform(0.5, 0.9), False
    while not ended:
        way = (np.array([[0.5, 0.45 * side]]) if at[0, 0] < 0.45 else np.array([[1.1, 0.2 * side]])) - at
        action = pace * way / np.linalg.norm(way) + 0.1 * rng.normal(size=(1, 2))
        after, reward, over = step(at, action)
        rows.append((at[0], action[0], reward[0], after[0], over[0]))
        at, ended = after, over[0]
obs, action, reward, next_obs, terminated = map(np.array, zip(*rows))

learner = rl.ChunkQ(2, rl.Box([-1, -1], [1, 1]), chunk=5, gamma=0.97, lr=1e-3, batch=128, hidden=[64, 64], critic_hidden=[64, 64])
learner.add(obs, action, reward, next_obs, terminated, truncated=np.zeros(len(reward)))
learner.learn(1500)

at, paid, ended = np.zeros((200, 2)), np.zeros(200), np.zeros(200, bool)
for _ in range(40):
    after, reward, over = step(at, learner.act(at, explore=False))
    paid[~ended] += reward[~ended]
    at, ended = np.where(ended[:, None], at, after), ended | over
print(f"mean reward of a walk: recorded {sum(r[2] for r in rows) / 400:.2f}, learned {paid.mean():.2f}")
```

The mean of the two ways would lead straight into the tree. The same learner with `chunk=1` ends there, too, in 95 to 100 %
of its walks after 6,000 steps of training: it cuts the corner a little with every single decision and soon stands where
nobody has ever been, and where its critic is only guessing. With chunks of 5 none of 900 walks (three sets of data) hit the
tree, and all came by on the better side.

To go on with steps of its own, which the paper found better than starting anew, use the same object in a loop, with one row
for each of the `n_envs` environments. The recorded rows stay in the memory:

```py
action = learner.act(obs)                                                        # draws a new chunk when the old one is used up
learner.observe(obs, action, reward, next_obs, terminated, truncated)            # next_obs: also where an episode ended
learner.learn(1)
```

| Option | Meaning |
|---|---|
| `chunk` | actions of one decision. As long as things may go without looking; within a chunk it does not react |
| `best_of` | draws for each decision (16). It never does what the data do not do |
| `alpha` | above 0 (say 3; more for good data, less for poor data): a second, fast policy makes the same draws in one step and climbs the critic from there. It decides about twice as fast, and with `best_of=1` in 28 µs. It can go a little beyond the data, also where that is a mistake nobody has recorded: 0 to 4 % of the walks above ended in the tree |
| `truncated` | rows where an episode was only cut off. A chunk that crosses such a cut teaches the flow model, not the critic |

`learner.behaviour(obs)` shows what the recorded data do in a situation, `learner.values(obs, chunks)` what the critics expect of
your own suggestions.

With networks of 256 x 256 and rows of 256 a step of training takes about 31 ms on a laptop with 16 threads.

## Imitation by a discriminator: GAIL

`rl.Gail` (Ho and Ermon, NeurIPS 2016) is the discriminator of generative adversarial imitation. It learns to tell
a demonstrator's `(observation, action)` rows from your agent's; the agent, any algorithm in any loop, is rewarded with
`gail.reward(obs, action)` instead of the environment's reward, and every so often you call `gail.update` with the
agent's recent rows. The environment's reward is never needed.

```python
import numpy as np
from fosvirta import rl

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, (1000, 1)).astype(np.float32)
expert_a = np.clip(-x, -1, 1).astype(np.float32)                      # the demonstrator: action = -observation
gail = rl.Gail(1, action_low=[-1], action_high=[1], reward_form="logit", lr=2e-3, seed=0)
gail.set_expert(x, expert_a)
for _ in range(300):                                                    # rows from an agent that acts at random
    ox = rng.uniform(-1, 1, (128, 1)).astype(np.float32)
    gail.update(ox, rng.uniform(-1, 1, (128, 1)).astype(np.float32))
probe = np.array([[0.5], [0.5]], np.float32)
print(gail.reward(probe, np.array([[-0.5], [0.8]], np.float32)))        # the demonstrator's action pays more
```

With `reward_form="logit"` (signed) a SAC agent on the pendulum, rewarded only by the discriminator, reached a true
return of -150 against its expert's -163 in 16,000 steps (random: about -1200).

## Imitation without the demonstrator's actions: GAIfO

Sometimes the demonstrations have no actions (video, motion capture, another robot's sensors). `rl.Gaifo` (Torabi, Warnell and Stone, 2018) is the same kind of discriminator over `(observation, next observation)` pairs: it learns to tell the demonstrator's transitions from your agent's, and `gaifo.reward(obs, next_obs)` replaces the environment's reward. With `difference_only=True` it looks only at `next_obs - obs`, so it does not care where in the state space the motion happens.

```python
import numpy as np
from fosvirta import rl

rng = np.random.default_rng(0)
s = rng.uniform(-1, 1, (1000, 2)).astype(np.float32)
expert_next = s + np.array([0.1, 0.0], np.float32)                      # the demonstrator always moves right by 0.1
gaifo = rl.Gaifo(2, hidden=[32], reward_form="logit", lr=3e-3, difference_only=True, seed=0)
gaifo.set_expert(s, expert_next)
for _ in range(400):                                                    # transitions of an agent that moves at random
    o = rng.uniform(-1, 1, (128, 2)).astype(np.float32)
    gaifo.update(o, o + rng.uniform(-1, 1, (128, 2)).astype(np.float32))
here = np.zeros((2, 2), np.float32)
print(gaifo.reward(here, here + np.array([[0.1, 0.0], [-0.8, 0.7]], np.float32)))   # the demonstrator's move pays more
```

A SAC agent on the pendulum, rewarded only by `gaifo.reward(obs, next_obs)` and never shown the expert's actions, reached a true return of -150 against its expert's -163 in 16,000 steps (random: about -1200; one run).

Next: [Reinforcement learning](rl.md).
