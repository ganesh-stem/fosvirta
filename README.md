# fosvirta

**fosvirta** is a fast analytics and machine-learning engine for Python:
CSV and SQL, distributed queries, machine learning, neural networks, reinforcement learning, simulation, navigation without GPS, space flight, planning and control (MPPI, iLQR, NMPC), time series, text search, 3D scan comparison and GPU maths.

```bash
pip install fosvirta
```

Documentation: https://ganesh-stem.github.io/fosvirta/

Package page: https://pypi.org/project/fosvirta/

## Notebooks

Examples you can run, each with its outputs:

| Notebook | What it shows |
|---|---|
| [01 Tables, CSV and SQL](notebooks/01_tables_csv_sql.ipynb) | reading a million-row CSV, filters, group-bys, joins, sorting, SQL, memory limits with spilling to disk |
| [02 Machine learning](notebooks/02_machine_learning.ipynb) | logistic regression, random forests, gradient boosting, cross-validation, search, clustering, PCA in chunks, saving models |
| [03 t-SNE and UMAP](notebooks/03_tsne_umap.ipynb) | maps of the digits data, trustworthiness, placing new rows with UMAP, neighbour graphs |
| [04 Neural networks](notebooks/04_neural_networks.ipynb) | a regression network, a small CNN, an LSTM, learning-rate schedules, saving and exporting |
| [05 Reinforcement learning](notebooks/05_reinforcement_learning.ipynb) | PPO and DQN on CartPole, SAC on Pendulum, your own environment, several seeds with a confidence interval |
| [06 Anomaly detection](notebooks/06_anomaly_detection.ipynb) | sensor windows, a detector trained on normal data, alarms for faults, CUSUM for slow drifts |
| [07 Simulation and control](notebooks/07_simulation_and_control.ipynb) | LiDAR in a maze, ten thousand agents at once, path planning, 3-D box worlds, a PID controller |
| [08 Deploying models](notebooks/08_deploying_models.ipynb) | ONNX files with float32 / float16 / int8 weights checked in ONNX Runtime, an RL policy with action masks, a header file for embedded code |
| [09 Clusters](notebooks/09_clusters.ipynb) | three workers, a distributed table, queries and SQL on the workers, PCA from the workers' summaries, a worker failing |

## License

fosvirta is **free for anyone to use, including in commercial products**, under the
[fosvirta Freeware License](LICENSE). A copy of the license is included in the package.

**One condition:** if you ship a product or offer a service that uses fosvirta, acknowledge fosvirta
where your users can find it, for example in your documentation, "About" screen or acknowledgements. Acknowledge it
the way you acknowledge other third-party software: its name, its authors and a link to the
project, in your own style. For example:

> fosvirta, (c) The fosvirta authors. https://github.com/ganesh-stem/fosvirta

No acknowledgement is needed when you use fosvirta only for yourself or inside your own organization.

Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the [licenses](licenses/) folder.

Copyright (c) 2026 The fosvirta authors.

**Contact:** Ganesh Sharma: [ganesh.istem@gmail.com](mailto:ganesh.istem@gmail.com) · [LinkedIn](https://www.linkedin.com/in/ganesha-sharma/)
