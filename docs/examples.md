# Example notebooks

Nine Jupyter notebooks walk through the library with real outputs and plots. Each explains every step and ends with a
summary. Open one on GitHub to read it with its results, or download it and run it yourself.

| Notebook | What it shows |
|---|---|
| [01 Tables, CSV and SQL](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/01_tables_csv_sql.ipynb) | a million-row CSV: filters, computed columns, group-bys, joins, SQL, query plans, and working under a memory limit |
| [02 Machine learning](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/02_machine_learning.ipynb) | three classifiers compared, cross-validation, randomized search, permutation importance, regression, clustering, PCA in chunks, saving models |
| [03 t-SNE and UMAP](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/03_tsne_umap.ipynb) | maps of handwritten digits, trustworthiness, placing new rows on a UMAP map, reproducibility, neighbour graphs |
| [04 Neural networks](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/04_neural_networks.ipynb) | curve fitting, a CNN for images, an LSTM for sequences, saving and ONNX sizes |
| [05 Reinforcement learning](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/05_reinforcement_learning.ipynb) | PPO and DQN on CartPole, SAC on Pendulum, your own environment, a hand-driven loop, several seeds with a confidence interval |
| [06 Anomaly detection](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/06_anomaly_detection.ipynb) | sensor windows, a detector trained on normal data, a stuck sensor caught, CUSUM against a threshold for slow drifts |
| [07 Simulation and control](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/07_simulation_and_control.ipynb) | LiDAR in a maze, 10,000 agents at once, shortest paths, 3-D box worlds, a PID controller |
| [08 Deploying models](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/08_deploying_models.ipynb) | ONNX in three sizes checked in ONNX Runtime, an RL policy with action masks, a header file |
| [09 Clusters](https://github.com/ganesh-stem/fosvirta/blob/main/notebooks/09_clusters.ipynb) | certificates, three workers, distributed queries and SQL, PCA from summaries, a worker failing |

## Running them

```bash
pip install fosvirta numpy matplotlib jupyter
pip install scikit-learn onnxruntime     # notebook 03 uses scikit-learn's digits; 08 uses ONNX Runtime
jupyter notebook
```

Every notebook runs in under two minutes on a laptop.
