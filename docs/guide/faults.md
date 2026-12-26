# Faults: find them, name them, make them

[Anomaly detection](anomaly.md) says that something is not normal. This page is about machines: what is broken, since
when, and what to do about it. The parts work together or alone.

- **Residuals**: what a machine measures against what a model says it should measure.
- **`FaultDetector`**: an alarm when readings stop looking normal, with a false alarm rate that *you* choose, and the name
  of the fault.
- **`ResponsePlan`**: an action for each fault, with tries and a last resort.
- **`FaultInjector`**: breaks simulated sensors and actuators on purpose, so that you have faults to test with.

## Breaking a machine on purpose

Real faults are rare, so the examples come from a simulation. This one has water heaters, each with a pump and a coil that
get commands, and four gauges. The injector sits in the loop: commands go through it on their way to the machine, readings
on their way back.

```python
import numpy as np
import fosvirta as fv
an, sim = fv.anomaly, fv.sim

RATE = 5.0                                                              # readings a second
FAULTS = [
    sim.Fault("pump", sim.Effect("loss", "command", (0.3, 0.8), channels=[0]), start=(20, 60), ramp=(0.5, 5)),
    sim.Fault("coil", sim.Effect("loss", "command", (0.4, 0.9), channels=[1]), start=(20, 60), ramp=(0.5, 5)),
    sim.Fault("level gauge", sim.Effect("stuck", "reading", channels=[2]), start=(20, 60)),
    sim.Fault("thermometer", sim.Effect("drift", "reading", (0.02, 0.06), channels=[1]), start=(20, 60), ramp=2)]

def heaters(n, seconds, seed, faults=None):
    """n heaters at once: what they measure, what a simple model expects, and the injector."""
    rng = np.random.default_rng(seed)
    broken = sim.FaultInjector({"command": 2, "reading": 4}, FAULTS, n=n, dt=1 / RATE, p_fault=0, seed=seed)
    if faults:
        broken.assign(faults)                                           # one per heater, by name
    command, warm, waves = rng.uniform(0.3, 1, (n, 2)), np.full(n, 40.0), np.zeros(n)
    measured, expected = [], []
    for _ in range(int(seconds * RATE)):
        command = np.clip(command + rng.normal(0, 0.03, (n, 2)), 0.2, 1)
        pump, coil = broken.apply("command", command).T                 # what they really do
        warm += (0.8 * coil - 0.02 * (warm - 20) + rng.normal(0, 0.05, n)) / RATE
        waves = 0.9 * waves + rng.normal(0, 0.02, n)
        true = np.stack([10 * pump, warm, 1.5 + waves, 4 * coil + 2 * pump], 1) + rng.normal(0, [0.3, 0.1, 0.01, 0.1], (n, 4))
        seen = broken.apply("reading", true)                            # what the gauges show
        pump, coil = command.T                                          # what the model believes
        measured.append(seen)                                           # flow, temperature, level, current
        expected.append(np.stack([10 * pump, 0.8 * coil - 0.02 * (seen[:, 1] - 20), np.full(n, 1.5), 4 * coil + 2 * pump], 1))
        broken.step()
    return np.array(measured), np.array(expected), broken
```

A `Fault` has one `Effect` or several, and times in seconds: `start`, `ramp` (until its full size), `duration`. A number, or
`(from, to)` to draw it for every run. The same `seed` gives the same faults. Without `assign`, each run gets one of the
faults with probability `p_fault`.

| Effect | What a channel `x` becomes (size `s`) |
|---|---|
| `"bias"` | `x + s` |
| `"drift"` | `x + s t`: wanders off by `s` a second |
| `"scale"` | `x (1 + s)` |
| `"loss"` | `x (1 - s)`: a weak motor, a clogged pump |
| `"noise"` | `x + s N(0, 1)` |
| `"stuck"` | the value at the moment it began |
| `"dropout"` | `NaN` with probability `s` |
| `"delay"` | the value from `s` seconds ago |

`nuisance=True` marks things that are part of normal life, such as spray or a gust. They happen in every run and are not
reported as faults, so a detector can learn to leave them alone. For recorded data there is `run({port: values})`.

!!! note
    You choose the sizes of the faults. A detector that finds 95 of 100 injected faults finds 95 of 100 faults *of these
    sizes*. How big real ones are, only the real machine can tell.

## Residuals

Raw readings change all the time, because the commands do. The difference to a model stays near zero while all is well.
`ResidualMonitor` computes five kinds of difference:

| Kind | Difference | Finds |
|---|---|---|
| `"level"` | measured − expected | a wrong value |
| `"change"` | how much faster it changes than expected, per second | a push, a loss of thrust |
| `"drift"` | the movement that an expected *rate* does not explain, summed up | sensors that wander slowly |
| `"integral"` | the sum of (measured − expected) | small lasting errors under noise |
| `"silence"` | seconds since the last reading | a dead sensor |

```python
SIGNALS = [an.ResidualSignal("flow"), an.ResidualSignal("warming", "drift", forget=10),
           an.ResidualSignal("level"), an.ResidualSignal("current")]

def residuals(measured, expected):                                      # (readings, machines, signals)
    return an.ResidualMonitor(SIGNALS, measured.shape[1]).run(measured, expected, 1 / RATE)

normal, more = (residuals(*heaters(120, 150, seed)[:2]) for seed in (1, 2))
print("shape", normal.shape, "; spread of each signal:", normal.std((0, 1)).round(2))
```

For the thermometer the model gives a rate of warming, not a temperature: `"drift"` compares the two. For angles set
`wrap=360` (or `2 * np.pi`). Missing readings are `NaN`. Until the next one the last difference stands, so a gauge that stops
answering soon looks frozen, and that is an alarm; to leave a signal out, see [below](#leaving-something-out). A model is not a
must: `FaultDetector` takes any signals, raw readings too.

## An alarm

```python
detector = an.FaultDetector(["flow", "warming", "level", "current"])
detector.fit(normal)                                                    # what is normal
detector.calibrate(more, RATE, per_hour=1.0)                            # on other normal data: one false alarm an hour

quiet = residuals(*heaters(120, 150, 3)[:2])
result = detector.run(quiet)
alarms = (result["alarm"][1:] & ~result["alarm"][:-1]).sum()
print(f"{alarms} false alarms in {result['alarm'].size / RATE / 3600:.0f} hours")
```

The detector looks back over a `window` of 15 readings and makes five checks. The score is the largest of them, each divided
by its limit. Above 1 for `hold` readings in a row is an alarm.

| Check | Asks |
|---|---|
| `level` | is the mean of a signal too high or too low? |
| `lasting` | has it been a little off for five windows? |
| `rough` | does a signal jump about more than usual? |
| `still` | does it move less than usual? A frozen gauge |
| `patterns` | do the signals still move together as they used to? |

`calibrate` finds the limits for the rate you ask for, also a rate lower than your data could show by counting: 0.01 an hour
from 30 hours of data. It then fits the shape of the highest peaks and reads the limit off that curve. That is an estimate:
in tests that asked for 0.01 an hour, between 0.003 and 0.010 came out. Use normal data that `fit` has not seen.

## Naming the fault

Show the detector a few runs of each fault you know, and when each began:

```python
shown = ["pump", "coil", "level gauge"] * 30                            # nobody has ever seen the thermometer fail
measured, expected, broken = heaters(90, 150, 4, shown)
print("found:", detector.learn_names(residuals(measured, expected), shown, np.ceil(broken.start * RATE).astype(int)))

truth = ["pump", "coil", "level gauge", "thermometer"] * 25
measured, expected, broken = heaters(100, 150, 5, truth)
series = residuals(measured, expected)
result = detector.run(series)
for fault in ("pump", "coil", "level gauge", "thermometer"):
    i = [k for k in range(100) if truth[k] == fault and result["first"][k] >= 0]
    said = [result["name"][k] for k in i]
    wait = np.median(result["first"][i] / RATE - broken.start[i])
    print(f"{fault}: {len(i)} of 25 found after {wait:.1f} s; named {({s: said.count(s) for s in set(said)})}")
```

A fault that was never shown is called `"unknown"`, not squeezed into the nearest known name. The rule behind it: the signal
furthest from normal must be one that the likeliest fault shows in (`detector.signs`). More about each alarm: `check` is the
one that raised it, `signal` the signal it is about, `how` what is wrong with it (`high`, `low`, `rough`, `still`, or `apart`:
it no longer goes with the others) and `probability` that of the likeliest known fault.

## Live

`watch()` takes one reading at a time and gives the same scores as `run`, to the last bit. One machine takes a few
microseconds per reading; `watch(n)` follows `n` machines at once.

```python
k = truth.index("coil")
watch = detector.watch()
for t, reading in enumerate(series[:, k]):
    if watch.step(reading):                                             # an alarm began
        print(f"after {t / RATE - broken.start[k]:.1f} s: {watch.name}, {watch.signal} is {watch.how} ({watch.probability:.0%})")
        break
```

## Leaving something out

**0 is a reading like any other.** A signal that you set to 0 to silence it looks like a frozen gauge, and raises the very
alarm that you wanted to avoid. Do this instead:

| To leave out | Write |
|---|---|
| a reading that is missing | `NaN` in its place, in what the detector is given |
| a signal, for now | `watch.step(reading, ignored=["level"])`, or a mask of `True` and `False` |
| a signal, for good | `detector.switch_off("level")` |
| one check of a signal | `detector.switch_off("level", "rough")` |

```python
k = truth.index("level gauge")                                          # this one freezes
for ignored in (None, ["level"]):
    watch = detector.watch()
    began = sum(watch.step(reading, ignored=ignored) for reading in series[:, k])
    print(f"ignored: {ignored}; alarms: {began}", f"({watch.signal}, by the check '{watch.check}')" if began else "")
```

What is left out raises no alarm and is never blamed. For the question whether the signals move together it counts as whatever
fits the others best, so a fault in the others is still found as long as they show it. But the more is left out, the less the
detector sees.

Too many false alarms of one kind? `detector.switch_off(watch.signal, watch.check)` ends just that kind. Often there is a
better cure: a signal that is `rough` all the time shakes more in real life than in the data you gave to `fit`, so give it
data from real life. Switch off before `calibrate`, and the other checks share the false alarm rate you ask for.
`switch_on` brings a check back with the limits that it had, `detector.switched_off` lists what is off, and `save` keeps it.

## Doing something about it

```python
plan = an.ResponsePlan({
    "pump": an.Response("switch to the spare pump", seconds=3, tries=2, then="shut down", stop=True),
    "level gauge": an.Response("do without the gauge", ignore=["level"]),
    "*": "call someone"}, detector)

k, watch = truth.index("pump"), detector.watch()
for t, reading in enumerate(series[:, k]):
    watch.step(reading)
    action = plan.step(1 / RATE, watch)
    if action:
        print(f"{t / RATE - broken.start[k]:5.1f} s after it began: {action}")
```

While an action runs, and for its `quiet` time afterwards, alarms are not answered. Then the watch starts afresh: is the
fault still there (here it is, because nothing really gets repaired), a new alarm begins and the next try follows. After
`tries` comes `then`; `stop=True` makes it the last action, until `plan.reset()`. `"unknown"` answers alarms without a name,
`"*"` every fault without a response of its own. A signal in `ignore` is left out from then on: the plan tells the watch, and
you keep passing the readings as they are.

## Training agents with faults

`fv.rl.WithFaults` wraps any [batched environment](rl.md). The ports are `"action"` and `"observation"`:

```python
rl = fv.rl
weak = sim.Fault("weak rotor", sim.Effect("loss", "action", (0.2, 0.5), channels=[0]), start=(1, 3))
noisy = sim.Fault("noisy gyro", sim.Effect("noise", "observation", 0.3, channels=[8, 9, 10]), start=(1, 3))
env = rl.WithFaults(rl.DroneInWind(n_envs=64), [weak, noisy], p_fault=0.5, dt=0.05)
agent = rl.Agent("ppo", observation_size=env.observation_size, action_space=env.action_space, n_envs=env.n_envs, seed=0)
agent.train(env, 4096)
print(env, "faults now:", np.bincount(env.faults.fault + 1, minlength=3), "(none, weak rotor, noisy gyro)")
```

`show_level=True` adds the size of each fault to the observation, for a teacher or for an estimator to learn from.

## A limit for any score

`alarm_line` works on its own. Give it scores of normal data, and it returns the line that they cross only so often:

```python
scores = np.abs(np.random.default_rng(6).normal(size=(5000, 40)))       # 40 machines, one score a second
line = an.alarm_line(scores, rate=1.0, per_hour=0.1, hold=3)
print("three in a row above", round(line, 2), "happen once in ten hours; highest single score", scores.max().round(2))
```

## Settings

| Setting | Default | |
|---|---|---|
| `window` | 15 readings | longer finds smaller faults, later |
| `hold` | 4 readings | how long the score must stay above 1 |
| `lasting` | 5 windows | the longer mean, for small shifts that stay; 1: off |
| `patterns` | `"pca"` | whether signals move together as usual; `None`: only the limits of each signal, two to four times as fast |
| `per_hour` | 0.1 | false alarms per hour and machine |

Your own limits: `limits = detector.limits` gives a copy, a dict of arrays `level`, `lasting`, `rough` and `still` in standard
deviations; change it, then assign it back. `detector.save(path)` and `an.FaultDetector.load(path)` store everything, names included.

Next: [Simulation and control](sim.md), or [camera pictures](image.md) and their dirty lenses.
