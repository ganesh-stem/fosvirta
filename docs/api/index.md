# API reference

Every public class and function, with its signature and description, generated from the docstrings of the released
package. The same text is available in Python with `help()`, for example `help(fosvirta.ml.PCA)`.

| Module | Contents |
|---|---|
| [`fosvirta`](fosvirta.md) | `Table`, `read_csv`, `sql`, memory limits, `Cluster`, `Worker`, certificates, errors |
| [`fosvirta.ml`](ml.md) | estimators, preprocessing, model selection, metrics, PCA, t-SNE, UMAP |
| [`fosvirta.nn`](nn.md) | `Sequential`, layers, optimizers, learning-rate schedules |
| [`fosvirta.rl`](rl.md) | `Agent`, action spaces, environments, wrappers, `train_parallel`, `summarize` |
| [`fosvirta.anomaly`](anomaly.md) | `WindowFeatures`, `ReconstructionDetector`, `Alarm`, `Cusum`, `ResidualMonitor`, `FaultDetector`, `ResponsePlan`, `alarm_line` |
| [`fosvirta.track`](track.md) | `KalmanBank`, models of motion, `wave_bank` |
| [`fosvirta.image`](image.md) | `LensDirt`, `dirty_lens`, `sharpness`, `gaussian_blur` |
| [`fosvirta.sim`](sim.md) | `Grid`, `BoxWorld`, ray casting, maps, generators, `plan_path`, `avoid`, `plan_pickups`, `SearchMap`, `search_pattern`, `FaultInjector`, `VoxelMap`, `icp`, `m3c2` |
| [`fosvirta.control`](control.md) | `MPPI`, `ILQR`, `NMPC`, trackers, `solve_qp`, `cbf_safe`, `PID`, `ComplementaryFilter` |
| [`fosvirta.deploy`](deploy.md) | `export_onnx`, `export_cpp` |
| [`fosvirta.web`](web.md) | browser export |
| [`fosvirta.gpu`](gpu.md) | `available`, `info`, `matmul` |
| [`fosvirta.live`](live.md) | `Dashboard` |

**Reading the signatures.** `object` means the argument accepts several kinds of value (for example a number or a
list); the description says which. `ndarray[dtype=float32, ...]` means a NumPy array of that type. An argument written
with a default can be left out.
