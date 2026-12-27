# Getting started

## Install

```bash
pip install fosvirta
```

| Requirement | |
|---|---|
| Operating system | Windows 11 (64-bit; Windows 10 should work too, but is not tested), or Linux with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL 9+, Fedora) |
| Python | 3.10, 3.11, 3.12 or 3.13 |
| CPU | x86-64-v3 (most Intel and AMD CPUs since 2015: AVX2 and FMA) |
| Dependencies | NumPy |
| Optional | an NVIDIA GPU for [neural-network training](guide/gpu.md); `onnxruntime` to run [exported models](guide/deploy.md) |

Check the installation:

```python
import fosvirta as fv
print(fv.simd_level())      # the vector instructions in use, e.g. "avx2"
```

`pip` picks the package for your system and your Python. Your own code is the same on Windows and Linux: this import is all it
needs.

## The modules

Everything is imported with `import fosvirta as fv`; the areas are submodules.

| Module | For |
|---|---|
| `fosvirta` | [tables, CSV, SQL](guide/tables.md), [memory limits](guide/memory.md), [clusters](guide/clusters.md) |
| `fosvirta.ml` | [machine learning](guide/ml.md), [PCA, t-SNE, UMAP](guide/embeddings.md) |
| `fosvirta.nn` | [neural networks](guide/nn.md) |
| `fosvirta.rl` | [reinforcement learning](guide/rl.md) |
| `fosvirta.anomaly` | [anomaly detection](guide/anomaly.md) |
| `fosvirta.sim`, `fosvirta.control` | [simulation and control](guide/sim.md), [planning and control](guide/planning.md), [3D scans](guide/scans.md) |
| `fosvirta.deploy`, `fosvirta.web` | [exporting models](guide/deploy.md) |
| `fosvirta.gpu` | [GPU support](guide/gpu.md) |
| `fosvirta.live` | [live training dashboard](guide/dashboard.md) |

## A first session

Write a small CSV file, read it, and ask a question of it:

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
with open("orders.csv", "w") as f:
    f.write("customer,product,amount\n")
    for _ in range(10_000):
        f.write(f"c{rng.integers(100)},{rng.choice(['tea', 'coffee', 'cocoa'])},{rng.uniform(2, 30):.2f}\n")

orders = fv.read_csv("orders.csv")
print(orders.num_rows, orders.schema)
print(orders.group_by(["product"], [("sum", "amount"), ("count", "*")]).sort("product").to_dict())
```

Train a model on NumPy arrays. Models follow scikit-learn's conventions (`fit`, `predict`, `predict_proba`,
`transform`, `score`):

```python
X = rng.normal(size=(5000, 8))
y = (X[:, 0] - 2 * X[:, 1] + rng.normal(size=5000) > 0).astype(np.int64)

model = fv.ml.LogisticRegression().fit(X[:4000], y[:4000])
print("test accuracy:", fv.ml.accuracy_score(y[4000:], model.predict(X[4000:])))
```

## Things worth knowing

- **Threads.** Work runs on all cores by default. Most functions take `num_threads` (or `threads`); `0` means all, or
  fewer where a call is so short that starting them all would take longer than the work.
- **Reproducibility.** Functions with randomness take a `seed` (`random_state` for t-SNE and UMAP). The same seed gives
  the same result on any number of threads.
- **Processes.** It works in the processes of `multiprocessing` and of a data loader, forked ones included (only a GPU
  that the parent has already used needs [the "spawn" method](guide/gpu.md#several-processes)).
- **NumPy in and out.** Inputs are NumPy arrays (or lists); results are NumPy arrays. float32 arrays are used in place
  where a function supports them, without a copy.
- **Saving.** Models have `save(path)`; `fv.ml.load(path)` (or `fv.nn.load`, `fv.rl.load`) restores them. The files are the same on Windows and Linux.
- **Help.** Every function has a docstring: `help(fv.read_csv)`. The [API reference](api/index.md) collects them.

## Next

Pick the [guide](guide/tables.md) for what you want to do, or open an [example notebook](examples.md).
