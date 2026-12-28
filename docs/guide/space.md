# Space: orbits, other worlds, landing

`fosvirta.space` has the mechanics for flying above other worlds and landing on them: gravity and air of five worlds (Earth, Moon, Mars, Venus, Titan), orbits,
transfers between them, meeting another craft, the gravity of asteroids, and the landing that needs the least effort. Everything
works on one craft or on many rows at once.

```python
import numpy as np
import fosvirta as fv
space = fv.space

for name in ("earth", "mars", "titan", "venus", "moon"):
    world = space.World(name)
    air = world.air(0)
    print(f"{name:6} gravity {world.gravity():5.2f} m/s2, air {air['pressure']:10.1f} Pa, {air['temperature']:5.0f} K, {air['density']:7.4f} kg/m3")
```

`world.air(height)` gives temperature, pressure, density, speed of sound and viscosity at any height, `space.worlds()` the names.

What does it take to hover elsewhere? The power for a rotor grows with weight^1.5 and falls with the square root of the air's density:

```python
earth, mars, titan = (space.World(n) for n in ("earth", "mars", "titan"))
def hover(world):
    return world.gravity()**1.5 / np.sqrt(world.air(0)["density"])
print("power to hover against Earth: Mars", round(hover(mars) / hover(earth), 2), " Titan", round(hover(titan) / hover(earth), 3))
```

## Orbits

`kepler` moves a craft along its orbit by any time, forwards or backwards, in one step. `elements` turns position and velocity into
the orbit's shape and orientation, `from_elements` back.

```python
r, v = np.array([7000e3, 0, 0]), np.array([0, 5.5e3, 5.2e3])                             # m and m/s about the Earth's centre
r1, v1 = space.kepler(r, v, 3600.0, earth.mu)                                            # an hour later
back, _ = space.kepler(r1, v1, -3600.0, earth.mu)
print("there and back:", np.linalg.norm(back - r).round(6), "m off")
```

`fly` integrates the motion where Kepler's laws do not hold exactly: the flattening of the world, drag, a steady push.

```python
low = np.array([earth.radius + 200e3, 0, 0])
round_speed = np.array([0, np.sqrt(earth.mu / low[0]), 0])
day = np.linspace(0, 86400, 25)
path, _ = space.fly(low, round_speed, day, world=earth, drag=0.01)                       # drag: area x coefficient / mass, m2/kg
print("height in km at the start, after 12 and 24 hours:", ((np.linalg.norm(path[[0, 12, 24]], axis=1) - earth.radius) / 1e3).round(1))
```

## From one orbit to another

`lambert` finds the velocities that lead from one place to another in a given time: the core of planning a transfer.

```python
here, there = np.array([7000e3, 0, 0]), np.array([0, 12000e3, 1000e3])
start, arrive = space.lambert(here, there, 2400.0, earth.mu)
print("leave with", np.linalg.norm(start).round(1), "m/s; Kepler agrees to",
      np.linalg.norm(space.kepler(here, start, 2400.0, earth.mu)[0] - there).round(4), "m")
```

Close to another craft the motion is almost linear. `rendezvous` gives the two pushes that bring a craft to it, `relative_motion` the
matrix of the motion in between (x outwards, y along the orbit, z across):

```python
rate = np.sqrt(earth.mu / 6780e3**3)                                                     # rad/s of the target's orbit
r0, v0 = np.array([0.0, -2000.0, 100.0]), np.zeros(3)                                    # 2 km behind it
first, second = space.rendezvous(r0, v0, rate, 1800.0)                                   # half an hour later at the target
print("push", first.round(2), "m/s now and", second.round(2), "m/s there")
```

## Landing

`landing` gives the acceleration that brings a craft from where it is to a place with a given speed, with the least effort; ask again at
every step, and errors correct themselves.

```python
position, velocity = np.array([1500.0, 400.0, 2500.0]), np.array([-60.0, 0.0, -80.0])    # above Mars, z up
g, target, touch, dt = np.array([0, 0, -mars.gravity()]), np.zeros(3), np.array([0, 0, -1.0]), 0.05
seconds = 0.0
while position[2] > 0.01 and seconds < 200:
    push, left = space.landing(position, velocity, g, target, touch)
    velocity = velocity + (push + g) * dt
    position = position + velocity * dt
    seconds += dt
print("down after", round(seconds, 1), "s,", np.linalg.norm(position[:2]).round(2), "m from the target, at", np.linalg.norm(velocity).round(2), "m/s")
```

`nav.landing_map` finds a safe place to aim at: see [Navigation without GPS](navigation.md#where-to-land). For learning to fly there, `rl.DroneInWind(world="mars")` is a drone in
that world's gravity and air: see [Air and flight](air.md).

## Asteroids

A small body is no ball, and neither is its gravity. `ShapeGravity` takes a closed shape of triangles with one density and gives the exact pull
anywhere outside and inside it.

```python
corners = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * [900.0, 500.0, 400.0]
faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
rock = space.ShapeGravity(corners, faces, density=2000)
print(f"mass {rock.mass:.2e} kg; pull 1 km above the long end {1e6 * np.linalg.norm(rock.acceleration([1900, 0, 0])):.1f}",
      f"and above the pole {1e6 * np.linalg.norm(rock.acceleration([0, 0, 1400])):.1f} millionths of a m/s2")
```

## Air you can trust, and how far

Compared with what probes measured on the way down: Mars at 100 km lies between the two Viking landers; Venus is 7 to 8% above Pioneer's
probe at 60 km and 1% off on the ground; Titan's ground agrees with Huygens. The profiles are rounded means, good
for games, training and first plans, not for a mission: real air changes with the season, the hour and the place. Earth's thin air up to 1000 km is for a medium active Sun; it can be ten times thinner or thicker.

| What | Time |
|---|---|
| One orbit moved by `kepler` | 0.4 µs, 0.1 µs with all threads |
| One transfer by `lambert` | 0.35 µs, 0.08 µs with all threads |
| A craft's day with flattening and drag | 1 ms; SciPy's integrator 211 ms |
| The pull of a shape with 5120 triangles at one place | 0.11 ms |
