# fosvirta.image

What a camera does to a picture: Gaussian blur, water and dirt on the lens, and a sharpness measure that notices a dirty or unfocused lens whatever the brightness. Corners, and points followed from picture to picture.

```python
from fosvirta import image
```

| name | summary |
|---|---|
| [`LensDirt`](#lensdirt) | Water, salt and film on one lens, for pictures of one size: a fogged picture with out-of-focus drops that smear what lies behind them and stay in place from... |
| [`PointTracker`](#pointtracker) | Follows points through a video: every point keeps its number for as long as it is seen, and new corners replace the lost ones. |
| [`corners`](#corners) | Points worth following from picture to picture: up to `most` spots that differ from all their neighbours (Shi and Tomasi), strongest first, rows of (x, y)... |
| [`dirty_lens`](#dirty_lens) | Pictures seen through a dirty lens (LensDirt with its usual options): level 0 (clean) to 1, one for all or one per picture. |
| [`gaussian_blur`](#gaussian_blur) | Gaussian blur of `sigma` pixels, as float32: a kernel of `truncate` sigmas, the border mirrored without repeating the edge (OpenCV's GaussianBlur of a float... |
| [`sharpness`](#sharpness) | How much fine detail a picture has: ln(rms of what a blur of `fine` pixels removes / rms of the detail between blurs of coarse[0] and coarse[1] pixels). |
| [`track_points`](#track_points) | Optical flow at chosen points: where rows of (x, y) in the picture `before` went in the picture `after` (NaN: lost), to about a hundredth of a pixel (Lucas... |

## LensDirt

```python
LensDirt(width: int, height: int, level: float, seed: int = 0, drops: object | None = None, n_drops: int = 26, drop_radius: tuple[float, float] = (0.03, 0.1), drop_edge: float = 0.012, opacity: float = 1.4, film_blur: tuple[float, float] = (0.6, 3.2), film_loss: float = 0.3, film_glow: float = 0.11764705882352941, smear: tuple[float, float] = (5.0, 13.0), smear_gain: float = 0.92, smear_glow: float = 0.054901960784313725) -> None
```

Water, salt and film on one lens, for pictures of one size: a fogged picture with out-of-focus drops that smear what lies behind them and stay in place from frame to frame. level: 0 (clean) to 1. The same seed gives the same drops; drops: rows of (x, y, radius) in pixels instead. Lengths are in pixels, drop sizes in parts of the width, light in parts of white; pairs (a, b) mean a + b level (drop_radius: from, to).

**Attributes**

| name | type | description |
|---|---|---|
| `drops` |  | Rows of (x, y, radius) in pixels. |
| `level` |  | How dirty the lens is, 0 (clean) to 1. |
| `mask` |  | (height, width): how far each pixel lies behind a drop, 0 to 1. |

### LensDirt.apply

```python
apply(image: object, white: float | None = None, num_threads: int = 0) -> object
```

The picture (or pictures) seen through this lens, in the same type. white: the brightest value (default: 255 for uint8, 1 for float).

## PointTracker

```python
PointTracker(most: int = 200, refill: int | None = None, min_distance: float = 20.0, quality: float = 0.005, border: int = 10, window: int = 16, levels: int = 4, back: float = 0.7, max_error: float = 0.0, min_score: float = 0.6, search: int = 4, light: bool = True, bgr: bool = False, num_threads: int = 0) -> None
```

Follows points through a video: every point keeps its number for as long as it is seen, and new corners replace the lost ones. most: how many at a time; refill: look for new ones when fewer are left (None: 4/5 of most); min_distance between two in pixels; quality: of a corner in parts of the best; window, levels, back: as in track_points.

**Attributes**

| name | type | description |
|---|---|---|
| `ages` |  | For how many pictures each has been followed. |
| `before` |  | Where the same points were in the picture before it (NaN: new). |
| `ids` |  | Their numbers. |
| `points` |  | Where they are in the last picture, rows of (x, y). |

### PointTracker.remove

```python
remove(drop: object) -> None
```

Forget points, a flag for each: wrong ones that were found elsewhere.

### PointTracker.reset

```python
reset() -> None
```

Forget everything but the next number.

### PointTracker.update

```python
update(image: object, guess: object | None = None) -> None
```

The next picture. guess: where the points might be now, from a gyro for instance (None: where they were).

## corners

```python
corners(image: object, most: int = 500, quality: float = 0.01, min_distance: float = 10.0, radius: int = 3, border: int = 8, taken: object | None = None, strength: bool = False, bgr: bool = False, num_threads: int = 0) -> object
```

Points worth following from picture to picture: up to `most` spots that differ from all their neighbours (Shi and Tomasi), strongest first, rows of (x, y) in pixels. quality: the least strength in parts of the strongest; min_distance between two, and to those in `taken`; radius of the window a strength is taken over. strength=True: (points, strengths).

## dirty_lens

```python
dirty_lens(image: object, level: object, seed: int = 0, white: float | None = None, num_threads: int = 0) -> object
```

Pictures seen through a dirty lens (LensDirt with its usual options): level 0 (clean) to 1, one for all or one per picture. Of several pictures, the i-th gets the drops of seed + i.

## gaussian_blur

```python
gaussian_blur(image: object, sigma: float, truncate: float = 4.0, num_threads: int = 0) -> object
```

Gaussian blur of `sigma` pixels, as float32: a kernel of `truncate` sigmas, the border mirrored without repeating the edge (OpenCV's GaussianBlur of a float picture).

## sharpness

```python
sharpness(image: object, fine: float = 1.0, coarse: tuple[float, float] = (4.0, 12.0), bgr: bool = False, exact: bool = False, num_threads: int = 0) -> object
```

How much fine detail a picture has: ln(rms of what a blur of `fine` pixels removes / rms of the detail between blurs of coarse[0] and coarse[1] pixels). Brightness and contrast cancel out. Drops by 1 to 2 when a lens gets dirty or loses focus. exact: the coarse part on every pixel, not on a sample (which is within about 0.01).

## track_points

```python
track_points(before: object, after: object, points: object, guess: object | None = None, window: int = 16, levels: int = 4, iterations: int = 20, stop: float = 0.01, min_texture: float = 1.0, light: bool = True, back: float = 0.0, max_error: float = 0.0, min_score: float = 0.6, search: int = 4, bgr: bool = False, num_threads: int = 0) -> tuple
```

Optical flow at chosen points: where rows of (x, y) in the picture `before` went in the picture `after` (NaN: lost), to about a hundredth of a pixel (Lucas and Kanade, from coarse to fine). guess: where they might be. window: side of the surroundings compared, px (a multiple of 8); levels: how many sizes, each half as large; light: brightness and contrast may change; back > 0: follow every point back as well and drop those that miss their start by more; max_error > 0: drop those whose surroundings differ by more; min_score: drop those whose surroundings correlate less with what they were (1: the same); search: a point not found nearby is looked for this many pixels of the smallest size further away. Returns (points, rms difference in grey values).
