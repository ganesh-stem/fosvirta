# Underwater

`fv.sim` has the sound speed of sea water, rays that bend with it and the loss of a sound with distance.
`fv.rl.AuvInCurrent` is a reinforcement-learning environment for a small thruster-driven underwater vehicle that must reach a goal
through a current.

## Sound speed and absorption

```python
import numpy as np
import fosvirta as fv
sim = fv.sim

# Mackenzie's nine-term equation (J. Acoust. Soc. Am. 1981): temperature in C, salinity in ppt, depth in m
print("sound speed (m/s):", np.round(sim.mackenzie_sound_speed([2.0, 10.0, 25.0], 35.0, [0.0, 500.0, 1000.0]), 2))
# Munk's canonical deep-ocean profile: a minimum of 1500 m/s at 1300 m, the sound channel
z = np.array([0.0, 500.0, 1300.0, 3000.0, 5000.0])
print("Munk profile (m/s) at", z, ":", np.round(sim.munk_sound_speed(z), 1))
# Thorp's absorption in dB per km: it grows quickly with frequency
print("absorption at 1, 10, 50 kHz (dB/km):", np.round(sim.thorp_absorption([1.0, 10.0, 50.0]), 3))
```

## Rays

`sim.SoundSpeedProfile` interpolates a measured profile with a cubic spline. `sim.trace_rays` follows rays from a point
source through it. Rays bend towards the slow water, and they are reflected at the surface and the flat bottom. A ray
in the Munk profile that starts away from the axis oscillates about it and never touches the boundaries.

```python
depths = np.arange(0, 5001, 25.0)
profile = sim.SoundSpeedProfile(depths, sim.munk_sound_speed(depths))
ray = sim.trace_rays(profile, [0.02], source_depth=1400.0, max_range=120000.0, bottom_depth=5000.0, step=5.0)[0]
d = ray["depth"]
up = ray["range"][1:][(d[:-1] - 1300) * (d[1:] - 1300) < 0][::2]       # where it crosses the axis going up
print("the ray crosses the channel axis every", round(float(np.mean(np.diff(up))) / 1000, 1), "km")
print("travel time over", round(ray["range"][-1] / 1000), "km:", round(float(ray["time"][-1]), 1), "s; bounces:", ray["surface_bounces"], ray["bottom_bounces"])
```

A small-angle ray about the axis of the Munk channel has the cycle length 2 pi / sqrt(c''/c), 47.6 km; the traced ray gives
47.7 km.

## Transmission loss

`sim.transmission_loss` gives the loss in dB relative to 1 m from the source on a grid of ranges and depths from a fan of
rays. It adds up the power each pair of neighbouring rays carries through its tube (incoherent), and it adds the Thorp absorption.
In a uniform sea it is exactly spherical spreading. Where the rays focus the loss is much lower than spreading in free water.

```python
angles = np.linspace(-0.12, 0.12, 1201)
ranges = np.array([5e3, 2e4, 1e5])
tl = sim.transmission_loss(profile, angles, ranges, [1300.0], source_depth=1300.0, bottom_depth=5000.0, frequency_khz=0.1, step=10.0)
print("loss on the axis at", ranges / 1000, "km:", np.round(tl[:, 0], 1), "dB;  free spreading:", np.round(20 * np.log10(ranges), 1))
```

This is geometric acoustics: no phase, so no interference fringes, no diffraction into shadow zones and no surface or bottom
reflection loss; at a caustic the tube width goes to zero and the loss is held by `min_width`. It suits sonar-range questions
and environments, not a full wave solution.

## A vehicle in a current (reinforcement learning)

`fv.rl.AuvInCurrent` is a batched C++ environment. Each episode draws a current (a speed at the surface that falls off with depth,
and a direction), a start depth and a goal in the water. The vehicle has six degrees of freedom: Kirchhoff's equations of a body in a
fluid with added mass, damping linear and quadratic in the velocity through the water (the model form of Fossen's handbook),
weight and buoyancy with the centre of gravity a little below the centre of buoyancy (so it stays upright), and thrust in
surge, sway and heave plus a yaw moment. The position moves with the current. The numbers are of the order of a small ROV
(11.5 kg, a top surge speed of 1.4 m/s): assumptions, not a fitted vehicle.

```python
rl = fv.rl
env = rl.AuvInCurrent(n_envs=16, current_max=0.4)
obs = env.reset(np.arange(16))
print("observation", obs.shape, "action space", env.action_space)

def pilot(obs, arena=30.0):
    # aim for a ground speed towards the goal: the velocity through the water is that minus the current (obs[14:17])
    g = obs[:, 0:3] * arena; v = obs[:, 4:7] * 1.5; down = obs[:, 7:10]; cur = obs[:, 14:17] * 0.5
    want = np.clip(0.5 * g, -0.8, 0.8) - cur
    drag = np.array([4.03, 6.22, 5.18]) * want + np.array([18.18, 21.66, 36.99]) * np.abs(want) * want
    force = drag + 12.0 * (want - v) - 0.01 * 11.5 * 9.80665 * down
    return np.concatenate([np.clip(force / np.array([40.0, 40.0, 50.0]), -1, 1), np.zeros((len(obs), 1))], 1).astype(np.float32)

for _ in range(400):
    obs, reward, terminated, truncated = env.step(pilot(obs))
print("reached the goal in", int((env.state["outcomes"] == 1).sum()), "of 16 episodes")
```

Observation (21 numbers): the goal in the body frame, the distance, the velocity relative to the water, the direction of "down" in the body
frame, the body rates, the depth, the current in the body frame (`observe_current=False` hides it) and the last action. Action: surge, sway and
heave force and a yaw moment, each in [-1, 1]. The reward is progress towards the goal minus small penalties, plus a bonus for reaching it,
and a penalty for reaching the surface or the seabed or leaving the arena. `env.state` gives the poses, velocities, goals, currents and
outcomes. The results are the same on any number of threads.
