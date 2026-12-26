# fosvirta.image

What a camera does to a picture: Gaussian blur, water and dirt on the lens, and a sharpness measure that notices a dirty or unfocused lens whatever the brightness.

```python
from fosvirta import image
```

| name | summary |
|---|---|
| [`LensDirt`](#lensdirt) | Water, salt and film on one lens, for pictures of one size: a fogged picture with out-of-focus drops that smear what lies behind them and stay in place from... |
| [`dirty_lens`](#dirty_lens) | Pictures seen through a dirty lens (LensDirt with its usual options): level 0 (clean) to 1, one for all or one per picture. |
| [`gaussian_blur`](#gaussian_blur) | Gaussian blur of `sigma` pixels, as float32: a kernel of `truncate` sigmas, the border mirrored without repeating the edge (OpenCV's GaussianBlur of a float... |
| [`sharpness`](#sharpness) | How much fine detail a picture has: ln(rms of what a blur of `fine` pixels removes / rms of the detail between blurs of coarse[0] and coarse[1] pixels). |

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
