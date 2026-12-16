# fosvirta.sim

Simulation: grids and 3-D box worlds, ray casting (LiDAR), local maps, collision tests, path planning and map generators.

```python
from fosvirta import sim
```

| name | summary |
|---|---|
| [`BoxWorld`](#boxworld) | A 3D world of axis-aligned boxes (rows of x0, y0, z0, x1, y1, z1) with a bounding-volume hierarchy: range sensors, sphere collisions and clearances for many... |
| [`Grid`](#grid) | An occupancy map: Grid(array of shape (height, width), nonzero = solid) or Grid(width, height). |
| [`caves`](#caves) | Organic caves (cellular automaton): random fill, then smoothing. |
| [`descend`](#descend) | Paths from many start cells down a distance_field to its goals (one Dijkstra, any number of starts). |
| [`discs_free`](#discs_free) | For each (x, y): True if a disc of radius r there overlaps no solid cell. |
| [`distance_field`](#distance_field) | Travel distance from every cell to the nearest goal cell (rows of x, y), shape (height, width); inf on solid or unreachable cells. |
| [`find_paths`](#find_paths) | Shortest paths (A\*, optimal) for many (start, goal) cell pairs at once, in parallel. |
| [`free_points`](#free_points) | n random spawn points (rows of x, y) where a disc of radius r is free, at least min_spacing apart. |
| [`line_of_sight`](#line_of_sight) | True if the straight line between the two points crosses no solid cell. |
| [`local_map`](#local_map) | Occupancy patches (n, cells, cells) covering +-extent around each pose (map-aligned, or turning with the heading). |
| [`maze`](#maze) | A maze of cols x rows corridor cells, (cols \* (corridor + wall) + wall) cells wide. |
| [`move`](#move) | Moves many agents one step. |
| [`nearest_neighbors`](#nearest_neighbors) | Each point's k nearest other points within max_dist, nearest first: (indices (n, k), -1 where fewer; distances (n, k), inf there). |
| [`overlapping_pairs`](#overlapping_pairs) | Pairs (i, j), i &lt; j, of discs that overlap (one radius, or one per point): an (m, 2) array, sorted. |
| [`random_obstacles`](#random_obstacles) | A walled map with `count` random rectangles (sides min_size..max_size cells). |
| [`ray_fan`](#ray_fan) | Unit ray directions (horizontal \* vertical, 3) in the agent's frame: `horizontal` over h_fov radians around +x (2 pi: evenly all around), `vertical` rows... |
| [`raycast`](#raycast) | Range sensors for many poses (rows of x, y, heading in radians); angles relative to the heading, in radians. |
| [`regions`](#regions) | Connected free areas (4-neighbour moves): (labels of shape (height, width), -1 on solid cells; count). |
| [`rooms`](#rooms) | Up to max_rooms non-overlapping rooms joined by corridors (all reachable), carved out of solid rock. |
| [`visible_pairs`](#visible_pairs) | Who sees whom: pairs (i, j), sorted, where agent j is within max_range of agent i, inside i's field of view (fov: the full angle in radians around its... |

## BoxWorld

```python
BoxWorld(boxes: object, leaf_size: int = 4) -> None
```

A 3D world of axis-aligned boxes (rows of x0, y0, z0, x1, y1, z1) with a bounding-volume hierarchy: range sensors, sphere collisions and clearances for many agents at once.

**Attributes**

| name | type | description |
|---|---|---|
| `boxes` | `object` | The boxes, one row (x0, y0, z0, x1, y1, z1) each. |

### BoxWorld.clearance

```python
clearance(points: object, max_distance: float, threads: int = 0) -> object
```

Distance from each point to the nearest box (0 inside), at most max_distance.

### BoxWorld.raycast

```python
raycast(origins: object, directions: object, max_range: float, yaw: object | None = None, ground: object | None = None, return_hits: bool = False, threads: int = 0) -> object
```

Distances (n, R) from each origin along each direction to the first box (or the ground plane z = ground), max_range when nothing is closer. yaw (n radians): turn the directions with each agent's heading (directions in the agent's frame: x ahead, y left, z up). return_hits: also the box index hit (-1: ground or nothing).

### BoxWorld.sphere_hits

```python
sphere_hits(centers: object, radius: float, threads: int = 0) -> object
```

The index of a box each sphere touches (-1: none).

## Grid

```python
Grid(cells_or_width: object, height: object | None = None) -> None
```

An occupancy map: Grid(array of shape (height, width), nonzero = solid) or Grid(width, height).

**Attributes**

| name | type | description |
|---|---|---|
| `cells` |  | A copy of the cells, shape (height, width). |
| `height` | `int` | Height in cells. |
| `width` | `int` | Width in cells. |

### Grid.disc_free

```python
disc_free(x: float, y: float, r: float) -> bool
```

True if a disc of radius r at (x, y) overlaps no solid cell.

### Grid.fill_rect

```python
fill_rect(x: int, y: int, w: int, h: int, value: int = 1) -> None
```

Set the cells of a rectangle (clipped to the map).

## caves

```python
caves(width: int, height: int, seed: int = 0, fill: float = 0.45, steps: int = 5, connected: bool = True) -> fosvirta.sim.Grid
```

Organic caves (cellular automaton): random fill, then smoothing. connected=True keeps only the largest open area.

## descend

```python
descend(grid: fosvirta.sim.Grid, field: object, starts: object, diagonal: bool = True, threads: int = 0) -> object
```

Paths from many start cells down a distance_field to its goals (one Dijkstra, any number of starts). Returns (paths, lengths) like find_paths.

## discs_free

```python
discs_free(grid: fosvirta.sim.Grid, points: object, r: float, threads: int = 0) -> object
```

For each (x, y): True if a disc of radius r there overlaps no solid cell.

## distance_field

```python
distance_field(grid: fosvirta.sim.Grid, goals: object, diagonal: bool = True) -> object
```

Travel distance from every cell to the nearest goal cell (rows of x, y), shape (height, width); inf on solid or unreachable cells. Steps cost 1, diagonals sqrt(2) and never cut corners (diagonal=False: 4 directions only). One call serves any number of agents: read field[y, x] at each agent's cell.

## find_paths

```python
find_paths(grid: fosvirta.sim.Grid, starts: object, goals: object, diagonal: bool = True, threads: int = 0) -> object
```

Shortest paths (A\*, optimal) for many (start, goal) cell pairs at once, in parallel. Returns (paths, lengths): each path a (k, 2) array of cells from start to goal, or None when unreachable (length inf).

## free_points

```python
free_points(grid: fosvirta.sim.Grid, n: int, r: float = 0.0, seed: int = 0, min_spacing: float = 0.0) -> object
```

n random spawn points (rows of x, y) where a disc of radius r is free, at least min_spacing apart.

## line_of_sight

```python
line_of_sight(grid: fosvirta.sim.Grid, x0: float, y0: float, x1: float, y1: float) -> bool
```

True if the straight line between the two points crosses no solid cell.

## local_map

```python
local_map(grid: fosvirta.sim.Grid, poses: object, cells: int, extent: float, heading_aligned: bool = False, circles: object | None = None, threads: int = 0) -> object
```

Occupancy patches (n, cells, cells) covering +-extent around each pose (map-aligned, or turning with the heading).

## maze

```python
maze(cols: int, rows: int, seed: int = 0, corridor: int = 1, wall: int = 1, loops: float = 0.0) -> fosvirta.sim.Grid
```

A maze of cols x rows corridor cells, (cols \* (corridor + wall) + wall) cells wide. loops = 0: exactly one route between any two places; loops in (0, 1]: that share of the remaining inner walls is opened too.

## move

```python
move(poses: object, actions: object, model: str = 'unicycle', grid: object | None = None, dt: float = 0.10000000149011612, max_speed: float = 1.0, max_turn: float = 1.0, axle: float = 0.5, max_steer: float = 0.6000000238418579, radius: float = 0.0, slide: bool = True, threads: int = 0) -> tuple
```

Moves many agents one step. poses: rows of (x, y, heading); actions: rows of 2 values in [-1, 1] (clamped):
  unicycle   (speed, turn): speed \* max_speed, turn \* max_turn rad/s
  diff_drive (left, right) wheel speeds \* max_speed, wheels `axle` apart
  bicycle    (speed, steering) like a car: steering \* max_steer, wheel base `axle`
  holonomic  (vx, vy) in map axes \* max_speed; heading follows the motion
With a grid, bodies (discs of `radius`) never enter solid cells and slide along walls (slide=True). Returns (new poses, status): status 0 = moved freely, 1 = slid along a wall, 2 = stopped by a wall.

## nearest_neighbors

```python
nearest_neighbors(points: object, k: int, max_dist: float = inf, threads: int = 0) -> tuple
```

Each point's k nearest other points within max_dist, nearest first: (indices (n, k), -1 where fewer; distances (n, k), inf there).

## overlapping_pairs

```python
overlapping_pairs(points: object, radius: object, threads: int = 0) -> object
```

Pairs (i, j), i &lt; j, of discs that overlap (one radius, or one per point): an (m, 2) array, sorted.

## random_obstacles

```python
random_obstacles(width: int, height: int, count: int = 10, min_size: int = 2, max_size: int = 6, seed: int = 0) -> fosvirta.sim.Grid
```

A walled map with `count` random rectangles (sides min_size..max_size cells). The same seed gives the same map.

## ray_fan

```python
ray_fan(horizontal: int, vertical: int = 1, h_fov: float = 6.283185307179586, v_fov: float = 0.0) -> object
```

Unit ray directions (horizontal \* vertical, 3) in the agent's frame: `horizontal` over h_fov radians around +x (2 pi: evenly all around), `vertical` rows over v_fov radians of pitch around the horizon.

## raycast

```python
raycast(grid: fosvirta.sim.Grid, poses: object, angles: object, max_range: float, circles: object | None = None, threads: int = 0) -> object
```

Range sensors for many poses (rows of x, y, heading in radians); angles relative to the heading, in radians. Returns (n, len(angles)) distances to the first solid cell or circle (rows of x, y, radius; a circle containing the origin is ignored), at most max_range. Exact grid traversal, parallel over poses.

## regions

```python
regions(grid: fosvirta.sim.Grid) -> tuple
```

Connected free areas (4-neighbour moves): (labels of shape (height, width), -1 on solid cells; count).

## rooms

```python
rooms(width: int, height: int, max_rooms: int = 10, min_size: int = 3, max_size: int = 8, seed: int = 0) -> fosvirta.sim.Grid
```

Up to max_rooms non-overlapping rooms joined by corridors (all reachable), carved out of solid rock.

## visible_pairs

```python
visible_pairs(poses: object, max_range: float, fov: float = 6.2831854820251465, grid: object | None = None, threads: int = 0) -> object
```

Who sees whom: pairs (i, j), sorted, where agent j is within max_range of agent i, inside i's field of view (fov: the full angle in radians around its heading) and, with a grid, in line of sight.
