# GPU

Neural networks train and predict on an NVIDIA GPU with `device="gpu"`, and so does MPPI (see [Planning and control](planning.md)). The CUDA toolkit is not needed. You need:

- the NVIDIA driver, on Windows or Linux (on WSL2, the Windows driver provides it);
- NVRTC, CUDA's runtime compiler: `pip install nvidia-cuda-nvrtc-cu12`, or `pip install "fosvirta[gpu]"`, which installs exactly that package. Any NVRTC that is found (see [Finding NVRTC](#finding-nvrtc)) works, so a CUDA installation is enough.

```python
import fosvirta as fv
print(fv.gpu.available())      # True when a GPU, its driver and NVRTC are found
print(fv.gpu.info())           # the GPU's name and size and which NVRTC was loaded (version, file), or what is missing
```

The first time a GPU kernel is used it is compiled for your GPU, and the result is cached. Without a GPU, driver or
NVRTC, everything still runs on the CPU, and `fv.gpu.info()` says what is missing.

## Training on the GPU

```py
nn = fv.nn
model = nn.Sequential([nn.Dense(1024, "relu"), nn.Dropout(0.2), nn.Dense(1024, "relu"), nn.Dense(10)],
                      input_shape=[784], device="gpu")
model.compile(nn.Adam(lr=1e-3), "cross_entropy")
model.fit(X, y, epochs=10, batch_size=256)        # trains on the GPU
model.predict(X_test)                             # also on the GPU
model.device = "cpu"                              # switch at any time
```

Every layer but `NoisyDense` and every optimizer runs on the GPU, for `fit` and `predict`. During `fit` the data, weights, gradients and
optimizer state all stay on the GPU; the weights come back after every epoch when validation or early stopping needs
them, and at the end, so `save`, `predict` and further training work as usual on either device.

**What runs on the GPU**

- Layers: Dense (every activation), Activation, Dropout, Flatten, BatchNorm, LayerNorm, RMSNorm, UnitNorm, Scale,
  Conv2D (any stride and padding), MaxPool2D, AvgPool2D, GlobalAvgPool, LSTM, GRU, and Residual with any of them inside.
- Losses: mse, mae, huber, bce, cross_entropy.
- All 12 optimizers with all their options; weight decay, L1/L2 penalties, gradient clipping, gradient accumulation,
  schedules, validation and early stopping.

**Results**

- Two GPU runs give bit-identical weights. CPU and GPU results agree to rounding (sums are added in a different
  order), not bit for bit.
- Small networks are faster on the CPU, because each GPU kernel launch costs a few microseconds.

## When it pays off

One epoch on a laptop RTX 2050 against a 16-thread laptop CPU (i5-1240P):

| Network | CPU | GPU | Speed-up |
|---|---|---|---|
| 64-128-10, batch 64 (1,800 rows) | 0.002 s | 0.007 s | 0.3× (too small) |
| 784-256-256-10, batch 128 (60k rows) | 0.80 s | 0.30 s | 2.6× |
| 784-1024-1024-10, batch 256 (60k rows) | 3.4–3.6 s | 1.0–1.1 s | 3.2× |
| 8 residual blocks, 256 wide and 1,024 inside, batch 256 (60k rows) | 9.0 s | 4.0–4.4 s | 2.1× |
| CNN on 32×32×3 images, 4,096 images | 3.3 s | 1.6 s | 2.1× |
| two LSTM(128) layers, 50 steps, 4,096 sequences | 7.3–11.1 s | 1.1 s | 6.8–9.5× |

Prediction gains more: 15–26× for the recurrent networks above.

## Several processes

CUDA does not work in a process that was forked after its parent had used the GPU: there, `fv.gpu.available()` is
`False` and `fv.gpu.info()` says why. Start such processes with `multiprocessing.get_context("spawn")`, or use the GPU
only in the child processes. Everything that runs on the CPU works in both.

## Matrix products

`fv.gpu.matmul(a, b, trans_a=False, trans_b=False)` multiplies float32 matrices on the GPU. From NumPy arrays, the
copies to and from the GPU dominate: it beats NumPy from about 1024 × 1024 (2–3× at 1024–4096).

## Finding NVRTC

NVRTC is found automatically, in this order:

1. the `FOSVIRTA_NVRTC_PATH` environment variable;
2. the active Python environment (`VIRTUAL_ENV`, `CONDA_PREFIX`);
3. the system library path;
4. the usual install places (`~/.local`, virtual environments, conda, `/usr/local/cuda*`; on Windows the CUDA toolkit's folder).

Next: [Reinforcement learning](rl.md).
