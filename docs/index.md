---
hide:
  - navigation
---

# fosvirta

**fosvirta** is a fast analytics and machine-learning engine for Python. One package covers
data loading and SQL, machine learning, neural networks, reinforcement learning, anomaly detection, simulation
sensors, model export and distributed computing, all running multithreaded outside Python.

```bash
pip install fosvirta
```

Windows and Linux on x86-64, Python 3.10–3.13. Only NumPy is required.

```python
import numpy as np
import fosvirta as fv

# a table, a group-by and SQL
path = "quickstart.csv"
with open(path, "w") as f:
    f.write("city,temperature\n")
    f.writelines(f"{c},{t}\n" for c, t in zip(np.random.default_rng(0).choice(["Oslo", "Rome", "Lima"], 1000),
                                                np.random.default_rng(1).normal(15, 8, 1000).round(1)))
t = fv.read_csv(path)
print(t.group_by(["city"], [("mean", "temperature"), ("count", "*")]).sort("city").to_dict())
print(fv.sql("SELECT city, MAX(temperature) AS hottest FROM t GROUP BY city ORDER BY hottest DESC", {"t": t}).to_dict())

# a model with a scikit-learn-style API
X = np.random.default_rng(0).normal(size=(2000, 5))
y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(np.int64)
model = fv.ml.HistGradientBoostingClassifier().fit(X, y)
print("training accuracy:", fv.ml.accuracy_score(y, model.predict(X)))
```

## What is in the package

<div class="grid cards" markdown>

-   :material-table: **[Tables, CSV, Parquet and SQL](guide/tables.md)**

    ---

    Read large CSV files on all cores; filter, group, join and sort; query with SQL: steps, subqueries, window functions.

-   :material-memory: **[Memory limits](guide/memory.md)**

    ---

    Work with tables larger than RAM: data beyond the limit moves to disk and back as needed.

-   :material-chart-scatter-plot: **[Machine learning](guide/ml.md)**

    ---

    Linear models, trees, boosting, clustering, preprocessing, search and metrics, with a scikit-learn-style API; why a model says something, how sure it is, and the nearest of many vectors.

-   :material-scatter-plot: **[PCA, t-SNE and UMAP](guide/embeddings.md)**

    ---

    Maps of high-dimensional data, and PCA for data that does not fit in memory.

-   :material-chart-timeline-variant: **[Time series](guide/series.md)**

    ---

    Forecasts with ranges, what repeats and what never happened before, changes, and series that are alike.

-   :material-text-search: **[Text](guide/text.md)**

    ---

    Search by words in many texts, and texts that are nearly the same.

-   :material-brain: **[Neural networks](guide/nn.md)**

    ---

    Keras-style models with dense, convolutional and recurrent layers, 12+ optimizers, and [GPU training](guide/gpu.md).

-   :material-robot: **[Reinforcement learning](guide/rl.md)**

    ---

    DQN family, PPO, SAC, TD3 and newer learners (REPPO, SimbaV2, FlashSAC, TD-MPC2) on built-in or your own environments; learning within limits.

-   :material-alert-decagram: **[Anomaly detection](guide/anomaly.md)**

    ---

    Learn normal behaviour from sensor streams and raise alarms for faults and drifts.

-   :material-wrench-clock: **[Faults](guide/faults.md)**

    ---

    An alarm with the false alarm rate you choose, the name of the fault and what to do about it; and faults to test with, injected into any simulation.

-   :material-crosshairs-gps: **[Tracking](guide/tracking.md)**

    ---

    Kalman filter banks for one target or 100,000: unknown motion, waves, turns, missing and wrong measurements; and objects in pictures that keep their number.

-   :material-compass: **[Navigation without GPS](guide/navigation.md)**

    ---

    Altimeter and height map, optical flow, visual-inertial odometry, picture maps and laser scans, put together in one filter; and where to land.

-   :material-orbit: **[Space](guide/space.md)**

    ---

    Gravity and air of other worlds, orbits and transfers, meeting another craft, asteroids, and soft landings.

-   :material-camera: **[Camera pictures](guide/image.md)**

    ---

    Water and dirt on the lens for training data, a sharpness measure that notices a dirty lens in use, and points followed from picture to picture.

-   :material-radar: **[Simulation and control](guide/sim.md)**

    ---

    LiDAR ray casting for thousands of agents, maps, route planners, collision avoidance, planned searches for lost targets, wheels on soft ground, weather in laser scans, and avalanches.

-   :material-waves: **[Rivers, waterfalls and beaches](guide/water.md)**

    ---

    Water on any ground: floods, rapids with white water, waterfalls, surf and tsunamis, rafts that drift, sand that moves. And water that splashes, pours, hits things and foams.

-   :material-database-arrow-down: **[Offline learning and imitation](guide/offline.md)**

    ---

    Learn from rows you already have: TD3+BC and conservative Q-learning, behaviour cloning and DAgger, Hindsight Experience Replay for sparse goals.

-   :material-airplane: **[Air and flight](guide/air.md)** and :material-submarine: **[Underwater](guide/underwater.md)**

    ---

    The standard atmosphere, wind, turbulence and thermals, sound speed and rays in the sea, and drone and underwater-vehicle environments for reinforcement learning.

-   :material-vector-curve: **[Planning and control](guide/planning.md)**

    ---

    MPPI and CEM on the CPU or a GPU, iLQR, constrained NMPC, trackers, a QP solver, safety filters, and maps of many good solutions.

-   :material-layers-triple-outline: **[3D scans and change detection](guide/scans.md)**

    ---

    A 3D voxel map, ICP alignment, M3C2 distances with levels of detection, change objects and creep over time.

-   :material-export: **[Deploying models](guide/deploy.md)**

    ---

    ONNX files (float32, float16, int8), dependency-free header files, and the browser.

-   :material-server-network: **[Clusters](guide/clusters.md)**

    ---

    Spread tables over workers with encrypted connections; queries, SQL and PCA run where the data is.

</div>

## Where to go next

- New to fosvirta? Start with **[Getting started](getting-started.md)**.
- Prefer worked examples? See the **[example notebooks](examples.md)**.
- Looking up a function? The **[API reference](api/index.md)** lists every class and function.

## License

fosvirta is free to use, including commercially. The one condition is an acknowledgement, in the way software is normally acknowledged, when you redistribute it or ship a
product that includes it. See the [license](license.md).
