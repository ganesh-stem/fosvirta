# PCA, t-SNE and UMAP

Three ways to look at data with many columns:

| Method | What it gives | Use it for |
|---|---|---|
| **PCA** | linear directions of greatest variance | reducing dimensions before modelling, compression, data larger than memory |
| **t-SNE** | a 2-D map that keeps local neighbourhoods | seeing clusters |
| **UMAP** | a 2-D map, faster than t-SNE, and new rows can be placed on it | seeing clusters, embedding new data |

## PCA

```python
import numpy as np
import fosvirta as fv
ml = fv.ml

rng = np.random.default_rng(0)
X = rng.normal(size=(50_000, 8)) @ rng.normal(size=(8, 40)) + 0.1 * rng.normal(size=(50_000, 40))

pca = ml.PCA(n_components=0.95).fit(X)           # keep 95% of the variance
print(pca.n_components_, "components;", pca.explained_variance_ratio_.round(3)[:4])
Z = pca.transform(X)
X_back = pca.inverse_transform(Z)
print("reconstruction error:", float(np.abs(X - X_back).mean().round(4)))
```

`n_components` is a number of components, a fraction of the variance to keep, or `None` for all. Components and their
signs match scikit-learn's full solver.

### PCA for data larger than memory

PCA needs only the mean and covariance of the data, so it can be built from pieces. The result is the same as one
`fit` on everything.

- **`partial_fit`** adds a chunk at a time:

    ```python
    inc = ml.PCA(n_components=5)
    for chunk in np.array_split(X, 10):
        inc.partial_fit(chunk)
    full = ml.PCA(n_components=5).fit(X)
    print(inc.n_samples_seen_, np.allclose(inc.components_, full.components_))
    ```

- **Tables**: `fit(table, columns=[...])` reads a fosvirta `Table` one batch at a time, including tables
  [spilled to disk](memory.md):

    ```python
    with open("wide.csv", "w") as f:
        f.write(",".join(f"c{i}" for i in range(40)) + "\n")
        np.savetxt(f, X[:20_000], delimiter=",", fmt="%.6f")
    table = fv.read_csv("wide.csv")
    from_table = ml.PCA(n_components=5).fit(table)              # all numeric columns
    print(np.allclose(from_table.components_, ml.PCA(n_components=5).fit(X[:20_000]).components_, atol=1e-6))
    ```

- **Summaries**: `summary()` returns the statistics as bytes and `partial_fit_summary(bytes)` adds them, so separate
  processes or machines can each summarize their own data. On a [cluster](clusters.md#pca-of-a-distributed-table),
  `cluster.pca_summary(...)` does this on every worker.

float32 arrays are read in place, without a copy.

## t-SNE

```python
from sklearn.datasets import load_digits        # any data works; this needs scikit-learn
digits, labels = load_digits(return_X_y=True)

emb = ml.TSNE(random_state=0).fit_transform(digits)
print(emb.shape, "trustworthiness:", round(ml.trustworthiness(digits, emb, 10), 3))
```

The main options are `perplexity` (about the number of neighbours each point cares about; 5–50), `n_components`,
`max_iter`, `learning_rate` (`"auto"` by default) and `init` (`"pca"` or `"random"`). Large data uses the Barnes-Hut
approximation automatically (`method="auto"`).

## UMAP

```python
umap = ml.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(digits[::2])
print(umap.embedding_.shape)

new_points = umap.transform(digits[1::2])        # place new rows on the existing map
print(new_points.shape)
```

- `n_neighbors`: larger values keep more of the global structure, smaller ones more local detail.
- `min_dist`: how tightly points pack together on the map.
- `transform` places new rows without changing the map.

## Trustworthiness

`trustworthiness(X, embedding, n_neighbors)` measures, from 0 to 1, whether points that are neighbours on the map
are also neighbours in the original data. Above about 0.95 the local structure is well kept.

## Nearest-neighbour graphs

Both t-SNE and UMAP start from each row's nearest neighbours. `knn_graph` gives them directly:

```python
dist, idx = ml.knn_graph(X[:20_000].astype(np.float32), 10, method="auto")
print(idx.shape, idx[0][:5])
```

`method` is `"exact"`, `"approximate"` (NN-descent, much faster on large data) or `"auto"`.

## Reproducibility

With the same `random_state`, t-SNE and UMAP give the same map on any number of threads.

Next: [Neural networks](nn.md).
