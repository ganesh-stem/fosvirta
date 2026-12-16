# fosvirta.gpu

NVIDIA GPU support: availability, device information and matrix products.

```python
from fosvirta import gpu
```

| name | summary |
|---|---|
| [`available`](#available) | True when a CUDA GPU, its driver and NVRTC are usable. |
| [`info`](#info) | The GPU (name, compute capability, SMs, memory) or why it is unavailable. |
| [`matmul`](#matmul) | op(a) @ op(b) on the GPU in float32 (op = transpose when trans_\*). |

## available

```python
available() -> bool
```

True when a CUDA GPU, its driver and NVRTC are usable.

## info

```python
info() -> str
```

The GPU (name, compute capability, SMs, memory) or why it is unavailable.

## matmul

```python
matmul(a: object, b: object, trans_a: bool = False, trans_b: bool = False) -> numpy.ndarray[dtype=float32, shape=(*, *)]
```

op(a) @ op(b) on the GPU in float32 (op = transpose when trans_\*). Copies the inputs to the GPU and the result back.
