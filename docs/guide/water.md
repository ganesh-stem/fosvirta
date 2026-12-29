# Rivers, waterfalls and beaches

`sim.River` is water on any ground: a height map goes in, and the water finds its own way over it. Rivers, floods,
broken dams, rapids with white water, waterfalls, surf on a beach, tsunamis and harbours are all the same class with
other options. Things can float on it, and it can carry its bed along. Where water splashes, pours and hits things,
[`sim.Splash`](#water-that-splashes) follows it in all three directions. The sea far from the shore, with its waves over
deep water, is in [Simulation and control](sim.md#ocean-waves).

## A river

```python
import numpy as np
import fosvirta as fv
sim = fv.sim

rows, cols, cell = 60, 300, 2.0
x = np.arange(cols) * cell
y = (np.arange(rows) - rows / 2) * cell
bed = -0.004 * x + 0.004 * y[:, None] ** 2          # m: a valley that falls 4 m in a kilometre

river = sim.River(bed, cell, manning=0.03)          # manning: how rough the bed is
river.side("left", flow=60.0)                       # 60 m3 of water a second come in on the left
river.run(1200)                                     # 20 minutes
middle = river.depth[30, 200]
print(f"{middle:.2f} m deep, {river.speed[30, 200]:.2f} m/s, Froude {river.froude[30, 200]:.2f}")
print(f"{abs(river.flow_through((0, 200), (59, 200))):.1f} m3/s flow through the valley at 400 m")
```

Columns run along x and rows along y. `depth`, `level`, `velocity`, `speed`, `froude` and `foam` are arrays like the bed.
`top_depth`, `top_speed` and `arrival` remember the worst moment of every cell, which is what a flood map shows.

| What | How |
|---|---|
| a side of the map | `side(which, "open")` (as it comes), `"wall"`, `flow=` m³/s, or `level=` for a lake or the sea |
| walls, houses, piers | `walls(mask)` |
| springs and rain | `spring(cells, flow)`, `rain(mm_per_hour)` |
| water at the start | `fill(level)`, `set(depth, u, v)` |
| the force on something | `force(mask)`, in newtons |

Still water stays still over rough ground, no water gets lost, and the result does not depend on the number of
threads. A map of a million cells takes about 8 ms a step on a laptop; `order=1` halves that and blurs more.

## A flood

```python
yy, xx = np.mgrid[0:200, 0:300]
hill = np.where(xx < 60, 0.0, -0.01 * (xx - 60)) + 0.01 * np.abs(yy - 100)
town = np.zeros(hill.shape, bool)
for i in range(5):
    for j in range(5):
        town[55 + 20 * i:65 + 20 * i, 160 + 25 * j:175 + 25 * j] = True

flood = sim.River(hill, 5.0, manning=0.04)
flood.walls(town)
flood.side("left", "wall")
flood.set(np.where(xx < 60, 6.0, 0.0))              # a lake of 6 m, and its dam is gone
flood.run(600)
print(f"the first house is reached after {np.nanmin(flood.arrival[:, 158]):.0f} s")
print(f"up to {flood.top_depth[:, 158].max():.1f} m deep and {flood.top_speed[:, 158].max():.1f} m/s there")
along, across = flood.force(town)
print(f"after 10 minutes it still pushes the houses with {along / 1000:.0f} kN")
```

## White water

With `roller=True` the river also carries the energy of its own tumbling. Where fast, shallow water runs into slow,
deep water, a hydraulic jump forms, with a roller and foam:

```python
steps = np.where(np.arange(400) < 200, 1.0 - 0.005 * np.arange(400), 0.0) * np.ones((8, 1))
chute = sim.River(steps, 0.25, manning=0.015, roller=True)
chute.side("top", "wall"), chute.side("bottom", "wall")
chute.side("left", flow=4.0, depth=0.3)
chute.side("right", level=1.25)
chute.run(60)
row = 4
jump = int(np.argmax(chute.froude[row] < 1))
print(f"Froude {chute.froude[row, :jump].max():.1f} before the jump at {jump * 0.25:.0f} m, "
      f"foam {chute.foam[row, jump:].max():.2f} behind it, {chute.foam[row, :jump - 3].max():.2f} before")
```

## Waterfalls

With `fall=` (metres) water that runs over an edge higher than that flies through the air as a sheet and lands further
out, some time later. `falls` says where, how much and how hard. `sim.waterfall` answers the same questions
without a map, for one fall or for arrays of them:

```python
ledge = np.where(np.arange(200) < 80, 15.0, -2.0) * np.ones((10, 1))
f = sim.River(ledge, 0.5, manning=0.02, fall=3.0)
f.side("top", "wall"), f.side("bottom", "wall")
f.side("left", flow=10.0), f.side("right", level=0.5)
f.run(120)
print(f"{len(f.falls['flow'])} cells of the edge, {f.falls['time'].mean():.2f} s in the air, {f.airborne:.0f} m3 on the way down")

fall = sim.waterfall(flow=2.0, drop=17.0, pool=2.5)          # 2 m3/s for every metre of the edge
print(f"hits the pool with {fall['speed']:.1f} m/s, {fall['distance']:.1f} m from the edge")
print(f"the sheet has broken into drops after {fall['breaks_at']:.1f} m of its way")
picture = sim.waterfall_path(2.0, 17.0, n=50)                # the sheet's two faces, to draw it
```

## Things that float

`sim.Rafts` puts any number of bodies on a river. The current carries and turns them, they run aground, bump into rocks
and into each other, and push the water back:

```python
w = sim.River(-0.001 * np.arange(400) * 0.5 * np.ones((40, 1)), 0.5, manning=0.03)
rock = np.zeros((40, 400), bool)
rock[14:26, 200:212] = True
w.walls(rock)
w.side("top", "wall"), w.side("bottom", "wall"), w.side("left", flow=24.0)
w.set(1.2, 1.2)
w.run(120)

rafts = sim.Rafts(w)
for start in (4, 8, 10.2, 12, 16):
    rafts.add(10, start, length=3, width=1.5, mass=500)
rafts.push(0, 200.0)                                         # one has a motor: 200 N along its hull
rafts.run(60)                                                # moves the river as well
print("after a minute they are at", rafts.poses[:, 0].round(), "m")
```

An agent can learn to steer a raft: see [`rl.RaftInRapids`](rl.md#rafts-in-rapids-and-buoys-in-waves).

## Waves on a beach

`waves=True` adds what shallow-water models leave out: short waves that keep their shape, get steeper towards the shore
and break. Waves come in through a side; `foam` and `breaking` show the surf.

```python
dx, T, d0 = 0.5, 8.0, 5.0
x = (np.arange(600) + 0.5) * dx
beach = np.tile(np.maximum(-d0, (x - 130) / 30 - d0), (4, 1))     # 5 m deep, then a slope of 1 : 30

shore = sim.River(beach, dx, manning=0.015, waves=True)
shore.fill(0.0)                                              # the sea stands at height 0
shore.side("top", "wall"), shore.side("bottom", "wall")
shore.waves("left", amplitude=0.6, period=T, level=0.0)
shore.run(20 * T)

high, low = np.full(600, -9.0), np.full(600, 9.0)
for _ in range(96):                                          # four waves, 24 pictures each
    shore.run(T / 24)
    high, low = np.maximum(high, shore.level[1]), np.minimum(low, shore.level[1])
height = high - low
peak = int(height[:560].argmax())
print(f"{height[60:200].mean():.2f} m high in deep water, {height[peak]:.2f} m where they break, in {-beach[1, peak]:.1f} m of water")
```

- A whole sea instead of one wave: `shore.waves("left", **sim.random_waves(height=0.8, period=9.0, seed=5), level=0.0)`.
- A tsunami: `solitary_wave("left", height=2.0, at=6.0, level=0.0)`.
- Waves that should leave the map quietly: `waves("right", level=0.0, width=80)`, a side with a level and no waves.
- `direction=` lets them come in at an angle. They bend towards the shore, round a breakwater and into a harbour.

Waves with a period below about 4.8·√(depth / 9.81) are too short for this model: they are refused, or left out of a
random sea. For those, and for deep water, use [the ocean models](sim.md#ocean-waves). White water (`roller`)
and `waves` can't be used together.

## Water that splashes

`sim.River` knows one water level for each place. `sim.Splash` is water in three dimensions: it breaks over a wall, shoots up,
pours out of a tap and falls back. A dam breaks and hits a post:

```python
tank = sim.Splash(nx=80, ny=20, nz=60, cell=0.05)            # 4 x 1 x 3 m, walls all around, open at the top
post = tank.box(centre=(2.9, 0.5, 0.5), size=(0.3, 0.3, 1.0))
tank.fill((0, 0, 0), (1.2, 1.0, 1.2))                        # the water behind the dam, which is gone now

hardest, highest = 0.0, 0.0
while tank.time < 1.5:
    tank.run(0.01)
    hardest = max(hardest, tank.force(post)[0])              # N, (x, y, z)
    highest = max(highest, np.quantile(tank.places[:, 2], 0.99))
print(f"{len(tank)} drops push the post with up to {hardest / 1000:.1f} kN; a hundredth of the water gets higher than {highest:.1f} m")
```

And a jet on a plate, in a tank without walls:

```python
yard = sim.Splash(40, 40, 32, cell=0.02, open=("left", "right", "front", "back", "floor"))
plate = yard.box((0.4, 0.4, 0.1), (0.5, 0.5, 0.08))
tap = yard.tap(centre=(0.4, 0.4, 0.6), radius=0.12, velocity=(0, 0, -5))
yard.run(0.3)                                                # until it flows evenly
yard.run(0.3)
print(f"the jet pushes with {-yard.force(plate)[2]:.0f} N, density x area x speed^2 is {1000 * np.pi * 0.12 ** 2 * 5 * (25 + 2 * 9.81 * 0.46) ** 0.5:.0f}")
print(f"{1000 * yard.came:.0f} l came, {1000 * yard.left:.0f} l have flowed off")
```

| What | How |
|---|---|
| water at once, drops of your own, a tap | `fill(low, high, velocity)`, `add(places, speeds)`, `tap(centre, radius, velocity)` |
| solids | `box(centre, size, turn)`, `ball(centre, radius)`, `ground(heights)`; `remove(solid)` opens a gate |
| a solid that moves and pushes the water | `move(solid, centre, velocity)`, then `run` lets it travel |
| what the water does to things | `force(solid)`, `wall_force()`, `pressure(points)` |
| pictures | `fullness` with the surface at 0.5; `places` where `crowd` is small are the spray |
| calm or lively water | `lively=`: 1 keeps every swirl, 0.9 is calmer |
| bubbles and foam | `air=True`, then `bubbles`, `foam`, `air`, `air_came`; `air_tap(low, high, flow)` blows air in |

Still water stays still, and it lifts a ball by the weight of the water that the ball takes the place of. A dam break measured in the laboratory (Lobovský and
others, 2014) reaches the far wall at the measured time within 3 %. 300,000 drops take about 12 ms a step on a laptop.

### Bubbles and foam

Water that falls into water turns white. It drags a layer of air under, which breaks up into bubbles. `air=True` follows them:

```python
pool = sim.Splash(40, 40, 45, cell=0.02, air=True)           # 80 cm wide
pool.fill((0, 0, 0), (0.8, 0.8, 0.6))
pool.tap(centre=(0.4, 0.4, 0.85), radius=0.05, velocity=(0, 0, -2.5))
pool.run(0.8)                                                # until the hole of the first splash has closed
before = pool.air_came
pool.run(0.4)
print(f"the jet takes {1000 * (pool.air_came - before) / 0.4:.2f} l of air under every second; {1000 * pool.air:.1f} l are in the water")
bubbles, foam = pool.bubbles, pool.foam                      # places (x, y, z), for drawing
```

- **How much air:** the layer is `turbulence`² · (speed² − `air_from`²) / gravity thick, so water slower than `air_from` = 1 m/s takes none. The usual `turbulence=0.03` fits jets that fall more than
  ten times their width: of 29 measured ones (6 to 130 mm wide, 3 to 22 m/s; Redor and others, 2024) the middle one took 1.09 times as much, and all but one between a third and three times. Smooth
  jets that fall only a few widths take a seventh (`turbulence=0.011`), wild water more: 0.06 gives four times as much. Falling water should be at least four cells wide; with three it takes a quarter
  too little.
- **Pockets:** air that a breaking wave closes in turns into bubbles too, as much as the pocket held.
- **What bubbles do:** the water carries them along, they rise in it (`bubble_speed`, 0.25 m/s), burst, and leave foam that fades (`foam_time`). And they make the water around them lighter, so
  they drive it. A pipe with holes on the floor makes a curtain of bubbles, which keeps floating things away:

```python
curtain = sim.Splash(60, 8, 26, cell=0.05, air=True)         # 3 m long, 1 m deep
curtain.fill((0, 0, 0), (3, 0.4, 1))
curtain.air_tap((1.45, 0, 0.05), (1.55, 0.4, 0.05), flow=0.002)      # 2 l of air every second, along a line
curtain.run(4)
x, v = curtain.places, curtain.speeds
side = np.sign(x[:, 0] - 1.5)
top = (x[:, 2] > 0.9) & (abs(abs(x[:, 0] - 1.5) - 0.5) < 0.2)
print(f"at the surface the water flows away from the curtain with {(v[:, 0] * side)[top].mean():.2f} m/s")
```

`air=True` takes 10 to 20 % more time.

### What it leaves out

There is no surface tension, no friction in the water, and the water does not feel the pressure of the air: a pocket of air closes about as fast as water falls, and the surface does not rise by
the volume of the bubbles. Nor does air slow spray: single drops fly far too high. Under a jet that is only four cells wide the cloud of bubbles goes about one and a half times as deep as it should.
The short peak at the first moment of a blow comes out too low: in the experiment above 67 instead of 91 mbar just above the floor. Solids should be at least two cells thick. A jet on a plate pushes
right within 2 % with six cells over its radius, up to 10 % too hard with three.

## Land with valleys

A river needs land that rivers have shaped, with valleys that lead somewhere. `sim.mountains` makes such land: it rises while rivers cut into it, until both are in balance.
`sim.drainage` says where rain runs off, on any height map:

```python
land = sim.mountains(160, 160, cell=20, height=300, seed=3, rounded=60)      # 3.2 x 3.2 km, the highest peak at 300 m
run_off = sim.drainage(land, cell=20.0)                      # area: how much land drains through each cell
print(f"the largest river collects the rain of {run_off['area'].max() / 1e6:.1f} of {land.size * 400 / 1e6:.1f} km2")

storm = sim.River(land, 20.0, manning=0.05, order=1)
storm.rain(40.0)                                             # 40 mm an hour
storm.run(2 * 3600)
rivers = run_off["area"] > 3e5                               # whatever drains more than 0.3 km2
print(f"after two hours of rain the rivers are {storm.depth[rivers].mean():.2f} m deep, the slopes {1000 * np.median(storm.depth):.0f} mm")
```

- `mountains(..., ends=mask)` puts a sea around an island; `uplift=map` lets the land rise more in some places, for a ridge.
- `sim.erode(land, cell, years, uplift=, wear=)` lets rivers work on a land of your own, with hard and soft rock (`wear` as a map).
- `drainage(...)["level"]` is the land with its hollows filled up to the rim: where it is higher than the land there is a lake.
- For a measured height map call `sim.open_diagonals(land)` first. In `sim.River` water moves along rows and columns, and a narrow valley that runs diagonally would dam it up. `mountains` and
  `erode` do this by themselves.

A map of 1024 x 1024 cells takes about half a second. Rivers only cut here and lay nothing down, so there are no wide valley floors.

## Sand that moves

`sim.SandBed` lets the river carry its bed along: it digs beside piers and below dams, builds banks and lets dunes wander.

```python
rows, cols = 60, 160
yy, xx = np.mgrid[0:rows, 0:cols] * 1.0
pier = (yy - 30) ** 2 + (xx - 60) ** 2 < 4 ** 2
r = sim.River(-0.001 * xx, 1.0, manning=0.025)
r.walls(pier)
r.side("top", "wall"), r.side("bottom", "wall"), r.side("left", flow=180.0)
r.set(2.0, 1.5)
r.run(300)

sand = sim.SandBed(r, grain=0.001, thickness=5.0, speed_up=30)   # grains of 1 mm, 5 m of them over rock
sand.run(240)                                                # runs the river too
near = np.hypot(yy - 30, xx - 60) < 15
print(f"{sand.age / 3600:.0f} hours of river: {-sand.change[near].min():.2f} m dug beside the pier, {sand.change[near].max():.2f} m laid down")
handbook = sim.pier_scour(depth=2.0, speed=1.5, width=8.0, grain=0.001)
print(f"the handbook expects a hole of {handbook['depth']:.1f} m in front of it in the end")
```

`speed_up=30` lets thirty times as much sand move, because a bed changes far more slowly than the water. `law="rolling"`
is for gravel and coarse sand, `"floating"` for fine sand. The water here has one speed over its whole depth, so the
whirl that digs directly in front of a pier is missing: for the depth of that hole use `sim.pier_scour`, the
formula of the bridge engineers' handbook (HEC-18).

Next: [Air and flight](air.md).
