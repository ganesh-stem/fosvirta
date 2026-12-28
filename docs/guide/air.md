# Air and flight

`fv.sim` has the pieces of an atmosphere that a drone, a glider or a plane flies in, and `fv.rl.DroneInWind` is a
reinforcement-learning environment built from them: a quadrotor that has to reach a goal in the air through wind and
turbulence.

## The air

```python
import numpy as np
import fosvirta as fv
sim = fv.sim

a = sim.isa([0, 1000, 5000, 11000])             # the International Standard Atmosphere
print("density (kg/m3):", np.round(a["density"], 4), "  speed of sound:", np.round(a["sound_speed"], 1))
print("a hot day at 1000 m, density:", round(float(sim.isa(1000, delta_t=15)["density"]), 4))

z = np.array([2.0, 10.0, 50.0, 100.0])           # the wind climbs with height over open grass
print("wind (m/s) at", z, "from 6 m/s at 10 m:", np.round(sim.log_wind(z, 6.0, z_ref=10.0, z0=0.03), 2))
```

`isa` gives temperature, pressure, density, speed of sound and viscosity from the ISO 2533 atmosphere (troposphere and the
isothermal layer to 20 km). `delta_t` shifts the temperature for a hot or cold day. `log_wind` is the usual logarithmic wind
profile near the ground, with the roughness length `z0` of the surface (0.0002 m water, 0.03 m open grass, 0.3 m suburbs).

## Turbulence

`sim.Dryden` makes gusts with the Dryden spectra of MIL-F-8785C and MIL-HDBK-1797. The gusts are noise passed through the
standard filters. The filters' time constants are the scale length over the vehicle's airspeed, so a faster vehicle meets
faster gusts. Call `step` along the flight with the height and the airspeed, or `series` for a straight run.

```python
gust = sim.Dryden(w20=8.0, seed=1)               # the wind at 6 m is 8 m/s
g = gust.series(20000, 0.05, 100.0, 20.0)        # 20000 steps of 0.05 s at 100 m height and 20 m/s airspeed
print("gust intensity (along, across, vertical):", np.round(g.std(axis=0), 2), "m/s")
print("the standard says:", np.round(sim.dryden_scales(100.0, 8.0)["sigma"], 2))
```

Below 305 m the scale lengths and intensities follow the height and the wind at 6 m. Above 610 m they are 533 m and `high_sigma`.
Between the two they are interpolated.

## Thermals

`sim.ThermalField` is a set of columns of rising air in a convective boundary layer, after Allen (2006, AIAA 2006-1510, the
model NASA developed for autonomous soaring). The strength comes from the convective velocity scale `w_star` and the height
of the mixing layer `z_i`. A thermal is strongest at about a quarter of `z_i`, and it widens with height. The columns are
spread at random over a box that repeats, and they drift with the wind.

```python
th = sim.ThermalField(w_star=2.5, z_i=1400.0, count=8, size=4000.0, wind_x=3.0, seed=2)
x, y = th.centres[0]
print("mean updraft in a thermal at 350 m:", round(th.mean_updraft(350.0), 2), "m/s; radius", round(th.outer_radius(350.0)), "m")
print("lift on the axis at 350 m:", round(float(th.vertical_wind(x, y, 350.0, 0.0)), 2), "m/s; 300 m away:", round(float(th.vertical_wind(x + 300, y, 350.0, 0.0)), 2))
```

The model has no downdraught ring around the column and no thermals that form or die; the lift is the trapezoid across
the column of Allen's Fig. 7, not his smoothed bell.

## A drone in wind (reinforcement learning)

`fv.rl.DroneInWind` is a batched environment. Each episode draws a mean wind, its Dryden gusts, a start height and a goal
in the air. The drone has six degrees of freedom. Its command is the thrust and the three body rates, the interface that
learned drone racing uses. Thrust, gravity and a drag linear in the velocity through the air act on it. Both thrust and
drag scale with the air density at the height. The numbers are those of a 0.8 kg quadrotor with a thrust-to-weight ratio
of 2.5: assumptions, not a fitted vehicle.

```python
rl = fv.rl
env = rl.DroneInWind(n_envs=16, wind_min=2.0, wind_max=8.0)
obs = env.reset(np.arange(16))
print("observation", obs.shape, "action space", env.action_space)

def hover_to_goal(obs, arena=50.0):
    # a hand-written pilot: aim the thrust along the wanted acceleration (it sees the wind at the drone in obs[14:17])
    rel = obs[:, 0:3] * arena; vb = obs[:, 4:7] * 5; up = -obs[:, 7:10]; wind = obs[:, 14:17] * 10
    f = np.clip(1.5 * rel - 2.2 * vb, -8, 8) + 9.80665 * up + (0.4 / 0.8) * (vb - wind) * np.array([1, 1, 2.0])
    ratio = np.linalg.norm(f, axis=1) / 9.80665
    thrust = np.where(ratio >= 1, (ratio - 1) / 1.5, ratio - 1)
    rates = np.stack([-f[:, 1], f[:, 0]], 1) / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9) * 2.0
    return np.concatenate([np.clip(thrust, -1, 1)[:, None], np.clip(rates, -1, 1), np.zeros((len(obs), 1))], 1).astype(np.float32)

for _ in range(400):
    obs, reward, terminated, truncated = env.step(hover_to_goal(obs))
print("reached the goal in", int((env.state["outcomes"] == 1).sum()), "of 16 episodes")
```

`world="mars"`, `"titan"` or `"venus"` gives the drone the gravity and the air of that world ([Space](space.md)). The thrust-to-weight ratio then holds on
that ground: it is a drone built for the place. On Mars hardly any air slows it down; on Titan it weighs little, and every breeze carries it along.

```python
there = rl.DroneInWind(n_envs=16, world="mars")
obs = there.reset(np.arange(16))
for _ in range(20):
    obs, *_ = there.step(np.tile(np.float32([1, 0, 0, 0]), (16, 1)))                     # full thrust for a second
print("climbing on Mars with", there.state["velocities"][:, 2].mean().round(2), "m/s")
```

Observation (21 numbers): the goal in the body frame, the distance, the velocity in the body frame, the direction of gravity in the
body frame, the body rates, the height, the wind at the drone in the body frame, and the last action. `observe_wind=False` hides
the wind, so the agent has to infer it from how the drone drifts. Action: thrust (0 hovers), roll, pitch and yaw rate, each
in [-1, 1]. The reward is progress towards the goal minus small penalties, plus a bonus for reaching it, and a penalty for
touching the ground or leaving the arena. `env.state` gives the poses (position and quaternion), velocities, rates, goals,
wind and outcomes (0 running, 1 reached, 2 crashed, 3 ran out of time) for drawing and checking. The results are the same on any
number of threads.

On the library's checks a hand-written pilot that reads the wind reaches the goal in all 64 test episodes with wind up to
8 m/s and gusts. The same pilot without the wind in its observation reaches it in 23 of 64, and random actions in none.
