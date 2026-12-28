# fosvirta.space

Gravity and air of other worlds, orbits, transfers, meeting another craft, the gravity of asteroids, and landing with the least effort.

```python
from fosvirta import space
```

| name | summary |
|---|---|
| [`ShapeGravity`](#shapegravity) | The gravity of a body of any shape and even density, an asteroid: vertices (rows of x, y, z in m) and faces (rows of three vertex numbers, counter-clockwise... |
| [`World`](#world) | A world: World('mars'). |
| [`elements`](#elements) | The six numbers of an orbit: semi-major axis (negative: open), eccentricity, inclination, longitude of the ascending node, argument of the lowest point,... |
| [`fly`](#fly) | Flies crafts for the given times (s, growing) round a world (a World or its name): with its flattening (j2=0: without), its air for drag = drag coefficient... |
| [`from_elements`](#from_elements) | Place and velocity, (r, v), from the six numbers of elements(). |
| [`kepler`](#kepler) | Where bodies are `time` seconds later (or earlier: negative) on their orbits, and how fast: (r, v). |
| [`lambert`](#lambert) | Lambert's problem: the velocities at r1 and at r2, (v1, v2), of the orbit that takes `time` seconds from one place to the other. |
| [`landing`](#landing) | Landing guidance: the engine's acceleration now, and the seconds to go, that bring a lander from r, v to the place `to` with the speed `end` with the least... |
| [`relative_motion`](#relative_motion) | Motion next to a craft on a round orbit that turns with `rate` rad/s: the 6 x 6 matrix that moves (x outwards, y along the way, z across; their speeds) by... |
| [`rendezvous`](#rendezvous) | Two burns, (now, on arrival), changes of speed in m/s, that bring a craft from r, v (as in relative_motion, seen from the other craft) to the place `to` in... |
| [`worlds`](#worlds) | The names World() knows. |

## ShapeGravity

```python
ShapeGravity(vertices: object, faces: object, density: float) -> None
```

The gravity of a body of any shape and even density, an asteroid: vertices (rows of x, y, z in m) and faces (rows of three vertex numbers, counter-clockwise seen from outside) of a closed surface; density in kg/m^3. Exact right down to the surface and inside.

**Attributes**

| name | type | description |
|---|---|---|
| `center` |  | Centre of mass. |
| `mass` |  | kg. |
| `volume` |  | m^3. |

### ShapeGravity.acceleration

```python
acceleration(points: object, num_threads: int = 0) -> object
```

m/s^2 at points in the body's own axes.

### ShapeGravity.inside

```python
inside(points: object, num_threads: int = 0) -> object
```

Whether points are inside the body.

### ShapeGravity.potential

```python
potential(points: object, num_threads: int = 0) -> object
```

m^2/s^2, positive: a craft at rest far away falls to a point with the speed sqrt(2 potential).

## World

```python
World(name: str) -> None
```

A world: World('mars'). gravity(height) and air(height) are what simulations made for Earth need to run there: pass them on as gravity, density, sound_speed and viscosity.

**Attributes**

| name | type | description |
|---|---|---|
| `day` |  | Seconds for one turn against the stars; negative: it turns backwards. |
| `equator` |  | Radius at the equator, m. |
| `j2` |  | How much its flattening changes its gravity. |
| `mu` |  | Gravitational parameter, m^3/s^2: what the functions for orbits take. |
| `name` |  | 'earth', 'moon', 'mars', 'venus' or 'titan'. |
| `radius` |  | Mean radius, m. |
| `turn_rate` |  | rad/s. |

### World.air

```python
air(height: object = 0.0) -> dict
```

The air at a height in metres (a number or an array), a dict: temperature (K), pressure (Pa), density (kg/m^3), sound_speed (m/s), viscosity (Pa s). All 0 on the Moon.

### World.gravity

```python
gravity(height: object = 0.0) -> object
```

m/s^2 at a height in metres (a number or an array).

## elements

```python
elements(r: object, v: object, mu: float) -> object
```

The six numbers of an orbit: semi-major axis (negative: open), eccentricity, inclination, longitude of the ascending node, argument of the lowest point, true anomaly (rad).

## fly

```python
fly(r: object, v: object, times: object, world: object | None = None, mu: float | None = None, j2: float | None = None, drag: float = 0.0, push: object = (0.0, 0.0, 0.0), tolerance: float = 1e-10, num_threads: int = 0) -> tuple
```

Flies crafts for the given times (s, growing) round a world (a World or its name): with its flattening (j2=0: without), its air for drag = drag coefficient x area / mass (m^2/kg), and a steady `push` along the way, outwards and across it (m/s^2). Returns (r, v): times x crafts x 3. NaN once a craft has come down.

## from_elements

```python
from_elements(elements: object, mu: float) -> tuple
```

Place and velocity, (r, v), from the six numbers of elements().

## kepler

```python
kepler(r: object, v: object, time: object, mu: float, num_threads: int = 0) -> tuple
```

Where bodies are `time` seconds later (or earlier: negative) on their orbits, and how fast: (r, v). Rows of x, y, z; one orbit with many times, or many orbits, at once. Any orbit: round, long, open.

## lambert

```python
lambert(r1: object, r2: object, time: object, mu: float, backwards: bool = False, revolutions: int = 0, high: bool = False, num_threads: int = 0) -> tuple
```

Lambert's problem: the velocities at r1 and at r2, (v1, v2), of the orbit that takes `time` seconds from one place to the other. backwards: against the turn of the z axis; revolutions: whole turns before arriving, for which there are two orbits: high=True gives the larger. NaN where there is none. Many at once (rows): a chart of all departure and arrival days takes milliseconds.

## landing

```python
landing(r: object, v: object, gravity: object, to: object = (0.0, 0.0, 0.0), end: object = (0.0, 0.0, 0.0), time: float | None = None, haste: float = 0.0) -> tuple
```

Landing guidance: the engine's acceleration now, and the seconds to go, that bring a lander from r, v to the place `to` with the speed `end` with the least effort (the integral of the acceleration squared). gravity: a number (downwards along z) or a vector. time: seconds to go, if they are fixed (None: the best; haste, in m^2/s^3, is what a second costs). Ask again at every step: errors correct themselves. It knows no limit of the engine and no ground: check both.

## relative_motion

```python
relative_motion(rate: float, time: float) -> object
```

Motion next to a craft on a round orbit that turns with `rate` rad/s: the 6 x 6 matrix that moves (x outwards, y along the way, z across; their speeds) by `time` seconds.

## rendezvous

```python
rendezvous(r: object, v: object, rate: float, time: float, to: object = (0.0, 0.0, 0.0)) -> tuple
```

Two burns, (now, on arrival), changes of speed in m/s, that bring a craft from r, v (as in relative_motion, seen from the other craft) to the place `to` in `time` seconds, at rest there.

## worlds

```python
worlds() -> list[str]
```

The names World() knows.
