# Camera pictures and dirty lenses

A camera on a boat, a robot or a car gets wet and dirty, and the detector behind it was trained on clean pictures.
`fosvirta.image` helps twice: it **makes dirty pictures** from clean ones, to train and test with, and it **measures
sharpness**, to notice a dirty lens in use.

Pictures are numpy arrays (height, width) or (height, width, channels), `uint8` or float. Several of the same size go in at
once as (pictures, height, width, channels).

```python
import numpy as np
import fosvirta as fv
im = fv.image

def scene(seed, height=480, width=640):
    """Something like a photograph: smooth light, edges, fine texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    grey = 110 + 50 * np.sin(x / 57 + seed) * np.cos(y / 43) + 30 * (x // 40 % 2) + rng.normal(0, 9, (height, width))
    return np.clip(np.stack([grey, 0.8 * grey + 20, 255 - grey], -1), 0, 255).astype("uint8")

picture = scene(0)
wet = im.dirty_lens(picture, level=0.5, seed=3)                         # 0: clean, 1: very dirty
print(wet.shape, wet.dtype, "mean change", round(float(np.abs(wet.astype(float) - picture).mean()), 1))
```

## Dirt that stays in place

On a real lens the drops stay where they are while the world moves behind them. `LensDirt` is one such lens, for a whole
video:

```python
lens = im.LensDirt(640, 480, level=0.6, seed=4)
video = np.stack([scene(k) for k in range(8)])
dirty = lens.apply(video)
print(dirty.shape, "drops at", lens.drops[:2].tolist(), "; covered:", f"{(lens.mask > 0.5).mean():.0%}")
```

The model has two parts. A thin film blurs the whole picture, takes light away and scatters some into it. Out-of-focus drops
smear what lies behind them. `drops=` places them yourself, as rows of (x, y, radius); `n_drops`, `drop_radius`, `film_blur`,
`smear` and others change how it looks.

To train a detector that copes with it, give each picture of a batch its own lens and its own level:

```python
levels = np.random.default_rng(5).uniform(0, 1, len(video)) * (np.arange(len(video)) % 2)   # every second one stays clean
batch = im.dirty_lens(video, levels, seed=100)
print("levels", levels.round(2), "; clean ones unchanged:", np.array_equal(batch[0], video[0]))
```

The labels stay as they are, since nothing moves.

!!! note
    This is a model of dirt, not a recording of it. It tells you how a detector copes with *this* dirt. Keep some pictures
    from a really dirty camera for the final test.

## Is the lens dirty?

`sharpness` compares the finest detail of a picture with its coarser structure. Brightness and contrast cancel out, so it
tells a dirty lens from a dark day:

```python
print("clean", round(im.sharpness(picture), 2), "; half as bright", round(im.sharpness((picture * 0.5).astype("float32")), 2))
for level in (0.25, 0.5, 1.0):
    print("level", level, "->", round(im.sharpness(im.dirty_lens(picture, level, seed=3)), 2))
```

A dirty lens lowers it by 1 or more. It says *that* a lens is dirty, not how dirty: beyond a level of about 0.5 it hardly
changes. What is normal depends on what the camera looks at, so compare with the camera's own usual value. One way is to
give the difference to a [`FaultDetector`](faults.md), as one signal among others: it learns how much the sharpness varies on
good days and alarms when the lens gets dirty.

```python
an = fv.anomaly
rng = np.random.default_rng(6)

def camera(seconds, dirty_from=None):
    """A sharpness every half second, of small pictures; from `dirty_from` on through a dirty lens."""
    out = []
    for k in range(2 * seconds):
        frame = scene(int(rng.integers(1000)), 120, 160)
        if dirty_from is not None and k >= 2 * dirty_from:
            frame = im.dirty_lens(frame, 0.3, seed=9)
        out.append([im.sharpness(frame)])
    return np.array(out)

watcher = an.FaultDetector(["sharpness"], window=8, hold=2).fit(camera(200)).calibrate(camera(200), rate=2, per_hour=0.1)
found = watcher.run(camera(60, dirty_from=30))
print(f"dirty from 30 s on; alarm at {found['first'] / 2:.0f} s: {found['signal']} is {found['how']}")
```

`bgr=True` reads pictures in OpenCV's channel order. `coarse` and `fine` are the sizes of the detail it compares, in pixels:
make them larger for large pictures that are soft by nature.

## Blur

`gaussian_blur(image, sigma)` returns `float32`, with the border mirrored. It gives what OpenCV's `GaussianBlur` gives for a
float picture.

```python
soft = im.gaussian_blur(picture, sigma=4)
print(soft.dtype, "detail left:", f"{(soft.std() / picture.std()):.0%}")
```

## Following points from picture to picture

`corners` finds places that can be recognised again, `track_points` finds them in the next picture, to a hundredth of a pixel. `PointTracker` does both, picture after picture, and gives every point a
number that it keeps:

```python
rng = np.random.default_rng(1)
wide = scene(5, 520, 700)
points = im.PointTracker(most=80, min_distance=25)
for k in range(10):                                                     # the camera moves 3 pixels right and 2 down at each step
    points.update(wide[2 * k:2 * k + 480, 3 * k:3 * k + 640])
move = points.points - points.before
print(len(points.ids), "points; they moved by", np.nanmedian(move, axis=0).round(2), "; oldest number", points.ids.min())
```

What the motion says about the vehicle that carries the camera, its speed over the ground and its way: [Navigation without GPS](navigation.md#camera-speed-from-optical-flow-and-visual-inertial-odometry).

Between two pictures of 1920×1080, 1000 points take 2.1 ms; OpenCV takes 8.8 ms and is as exact.

Next: [Faults](faults.md), or [neural networks](nn.md) for the detector itself.
