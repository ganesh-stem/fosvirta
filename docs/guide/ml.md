# Machine learning

`fosvirta.ml` follows scikit-learn's conventions. Estimators are created with their settings, trained with
`fit(X, y)`, and then used with `predict`, `predict_proba`, `transform` or `score`. If you know scikit-learn, you
already know the API. Training runs on all cores, and the same `seed` gives the same model on any number of threads.

```python
import numpy as np
import fosvirta as fv
ml = fv.ml

rng = np.random.default_rng(0)
X = rng.normal(size=(20_000, 10))
y = (X[:, 0] - 2 * X[:, 1] * X[:, 2] + rng.normal(size=len(X)) > 0).astype(np.int64)
X_train, X_test, y_train, y_test = ml.train_test_split(X, y, test_size=0.2, seed=0)

model = ml.HistGradientBoostingClassifier(max_iter=200, seed=0).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print("accuracy", ml.accuracy_score(y_test, model.predict(X_test)))
print("ROC AUC ", ml.roc_auc_score(y_test, proba))
```

## The estimators

| Task | Estimators |
|---|---|
| Linear models | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `HuberRegressor`, `LogisticRegression`, `SGDClassifier`, `SGDRegressor`, `LinearSVC`, `LinearSVR` |
| Trees and ensembles | `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` |
| Neighbours | `KNeighborsClassifier`, `KNeighborsRegressor` |
| Naive Bayes and discriminant analysis | `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `LinearDiscriminantAnalysis` |
| Clustering | `KMeans`, `DBSCAN`, `HDBSCAN`, `AgglomerativeClustering`, `GaussianMixture` |
| Outlier detection | `IsolationForest`, `LocalOutlierFactor` |
| Decomposition and embeddings | `PCA`, `TSNE`, `UMAP` (see [PCA, t-SNE and UMAP](embeddings.md)) |
| Whole time series | `MiniRocket` with `RidgeClassifierCV` or `RidgeCV` |
| The nearest of many vectors | `VectorIndex` |
| How sure is it | `ConformalSets`, `conformal_limit`, `AdaptiveLimit` |
| Preprocessing | `TargetEncoder`, `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `PolynomialFeatures` |
| Outliers and skew in features | `Winsorizer`, `AdaptiveWinsorizer`, `OutlierHandler`, `AdaptiveSkewnessHandler` |

Each estimator's options are listed in the [API reference](../api/ml.md).

## Watching a boosting fit, and keeping its best iteration

`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` can measure a metric of your choice on held-out rows
after every iteration, print it, and keep the model of the best iteration.

```py
model = ml.HistGradientBoostingClassifier(
    max_iter=300, early_stopping=True, validation_fraction=0.2,
    eval_metric="auc", verbose=20, seed=0,
).fit(X_train, y_train)
print(model.best_iteration_, model.best_score_, model.higher_is_better_)
```

- `verbose=N` prints the training loss and the metric every N iterations (nothing by default), then the best iteration.
- `eval_metric` is what is measured on the held-out rows, or on the `eval_set` you pass to `fit`. Regressors: `"rmse"`,
  `"mae"`, `"r2"`, `"c_index"`. Classifiers: `"logloss"`, `"accuracy"`, `"error"`, `"auc"` (two classes). The default
  `"loss"` is the training loss, as in scikit-learn. Each metric knows which way is better (`higher_is_better_`): accuracy,
  auc, r2 and c_index go up, the others go down. Early stopping follows the metric you chose.
- `keep_best=True` (the default) cuts the model back to the iterations up to the best one on those rows, so the
  patience iterations of early stopping do not stay in the model. `n_iter_`, `best_iteration_` and `eval_scores_` (one
  value per iteration) say what happened. Use `keep_best=False` for scikit-learn's behaviour, which keeps them.
- A metric of your own is a function `f(y_true, y_pred) -> float` with `higher_is_better=True` or `False`. A classifier's
  `y_pred` is the probability of the second class (two classes) or one column per class.
- Evaluate on rows of your own with `fit(X, y, eval_set=(X_valid, y_valid))`; nothing is held out of `X` then.

**Concordance index (survival).** `eval_metric="c_index"` is Harrell's C-index. A pair of patients counts when the one
with the earlier time had the event (progressed) and the other was still observed later (or censored at the same time); the
score is the share of those pairs where the earlier one got the higher prediction, with a tie counting one half. The
prediction is read as a risk. Give the times and events as `aux`, and optionally a group; the score is then the mean of the
index within each group (pairs are only formed inside a group):

```py
n = 4000
Xs = rng.normal(size=(n, 5))
hazard = np.exp(Xs[:, 0] - 0.5 * Xs[:, 1])
t_event = rng.exponential(1 / hazard)
t_censor = rng.exponential(1.5, size=n)
time = np.minimum(t_event, t_censor)
event = (t_event <= t_censor).astype(float)       # 1: the event was seen, 0: censored
study_type = rng.integers(1, 3, size=n)           # the groups the score is averaged over
target = Xs[:, 0] - 0.5 * Xs[:, 1] + 0.3 * rng.normal(size=n)   # any target that ranks the risk, e.g. a martingale residual

reg = ml.HistGradientBoostingRegressor(
    max_iter=300, early_stopping=True, validation_fraction=0.2, eval_metric="c_index", verbose=50,
)
reg.fit(Xs, target, aux={"time": time, "event": event, "group": study_type})
print(reg.best_iteration_, round(reg.best_score_, 3))
```

With `eval_set=(X_valid, y_valid, {"time": ..., "event": ..., "group": ...})` the validation rows carry their own.

## Comparing models

```python
models = {
    "logistic regression": ml.LogisticRegression(),
    "random forest": ml.RandomForestClassifier(n_estimators=100, seed=0),
    "gradient boosting": ml.HistGradientBoostingClassifier(seed=0),
}
for name, m in models.items():
    m.fit(X_train, y_train)
    print(f"{name:20s} {ml.roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]):.4f}")
```

## Preprocessing

Transformers have `fit`, `transform` and `fit_transform`:

```python
scaler = ml.StandardScaler().fit(X_train)
Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
print(Z_train.mean(0).round(6)[:3], Z_train.std(0).round(3)[:3])

poly = ml.PolynomialFeatures(degree=2, include_bias=False)
print(poly.fit_transform(X[:5, :3]).shape)          # 3 features -> 9
```

### Categories with many values

A column of cities or part numbers has thousands of values, too many for a column each. `TargetEncoder` replaces each value by the mean of the target
there, drawn towards the overall mean when there are few rows. In `fit_transform` no row sees its own target: otherwise the column would give the answer away.

```python
cities = np.array([f"city {i}" for i in range(500)])
effect = rng.normal(size=500)
where = rng.integers(0, 500, 20_000)
price = effect[where] + rng.normal(size=20_000)
encoder = ml.TargetEncoder(seed=0)
column = encoder.fit_transform(cities[where].reshape(-1, 1), price)
print("correlation with the price", np.corrcoef(column[:, 0], price)[0, 1].round(3), "; new city:", encoder.transform([["somewhere"]]).round(3))
```

The values are those of scikit-learn's `TargetEncoder`; 200,000 rows with 3,000 texts take 12 ms against 145 ms.

## Cross-validation

`cross_val_score` and `cross_val_predict` take the estimator as a **class or a function that makes a new one**, because
every fold needs its own model. `cv` is a number of folds, a `KFold` / `StratifiedKFold`, or a list of
`(train_indices, test_indices)`.

```python
scores = ml.cross_val_score(ml.LogisticRegression, X, y, cv=5, scoring="roc_auc")
print(scores.round(4), scores.mean().round(4))

make = lambda: ml.HistGradientBoostingClassifier(max_iter=100)     # a function with settings
folds = ml.StratifiedKFold(5, shuffle=True, seed=0)
print(ml.cross_val_score(make, X, y, cv=folds, scoring="accuracy").mean().round(4))
```

`scoring` is one of `accuracy`, `roc_auc`, `neg_log_loss`, `r2`, `neg_mean_squared_error`,
`neg_root_mean_squared_error` and `neg_mean_absolute_error`; or a function `score(estimator, X, y)`; or `None` for the
estimator's own `score`. `n_jobs` runs folds in parallel.

## Hyper-parameter search

| Search | Tries |
|---|---|
| `GridSearchCV(estimator, param_grid)` | every combination of the listed values |
| `RandomizedSearchCV(estimator, distributions, n_iter)` | `n_iter` random draws; distributions are `ml.uniform`, `ml.loguniform`, `ml.randint` or lists |
| `HalvingSearchCV(estimator, params)` | many candidates on little data, keeping the best third each round with more data |

```python
search = ml.RandomizedSearchCV(
    ml.HistGradientBoostingClassifier,
    {"learning_rate": ml.loguniform(0.02, 0.3), "max_leaf_nodes": ml.randint(8, 64), "l2_regularization": [0.0, 1.0]},
    n_iter=6, cv=3, scoring="roc_auc", seed=0,
).fit(X_train, y_train)
print(search.best_params_, round(search.best_score_, 4))
print("refitted best model:", round(search.score(X_test, y_test), 4))
```

The cross-validation and search functions also accept scikit-learn estimators (each fold gets a fresh copy with
the candidate's settings). The other direction does not work yet: fosvirta estimators have no `get_params`, so
scikit-learn's own `cross_val_score` and searches cannot use them.

### Fewer trials: learn from the ones before

Random search forgets what it has seen. `method="learn"` looks at the trials so far and asks for settings near the good ones and away from the bad:

```python
def score(p):                                                        # stands for a training run
    return -(np.log10(p["rate"]) + 3) ** 2 - ((p["depth"] - 6) / 4) ** 2 - (0 if p["kind"] == "b" else 0.5)

space = {"rate": ml.loguniform(1e-6, 1), "depth": ml.randint(1, 13), "kind": ["a", "b", "c"]}
for method in ("random", "learn"):
    found = ml.search(score, space, method=method, n_iter=50, seed=0)
    print(method, round(found.best_score, 3), found.best_params)
```

With `ml.Tuner(space)` you keep the loop in your own hands: `p = tuner.ask()`, try it, `tuner.tell(p, value)`. Several may be asked before they are told, trials from
elsewhere may be told too, and NaN means that one failed. It is a tree-structured Parzen estimator over all parameters together.

## Metrics

| Classification | Regression | Clustering and other |
|---|---|---|
| `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `fbeta_score`, `precision_recall_fscore_support`, `roc_auc_score`, `log_loss`, `confusion_matrix`, `classification_report` | `r2_score`, `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error` | `silhouette_score`, `trustworthiness` |

```python
pred = models["gradient boosting"].predict(X_test)
print(ml.confusion_matrix(y_test, pred))
print(ml.classification_report(y_test, pred))
```

## Feature importance

`permutation_importance` shuffles one feature at a time and measures how much the score drops:

```python
imp = ml.permutation_importance(models["gradient boosting"], X_test, y_test, n_repeats=3, seed=0)
for i in np.argsort(imp.importances_mean)[::-1][:4]:
    print(f"x{i}: {imp.importances_mean[i]:.4f} ± {imp.importances_std[i]:.4f}")
```

Tree models also have `feature_importances_`.

### Why did the model say that?

`TreeExplainer` splits each prediction of a tree model into what every column contributed (Shapley values): together with the base they add up to the model's output.

```python
gain = ml.HistGradientBoostingRegressor(max_iter=100, seed=0).fit(X_train, X_train[:, 0] - 2 * X_train[:, 1] * X_train[:, 2])
why = ml.TreeExplainer(gain, X_train[:200])                          # against these rows as the ordinary case
parts = why.values(X_test[:5])
print("columns 0 to 2 of the first row:", parts[0, :3].round(2), "; sum + base", round(float(parts[0].sum() + why.base), 3), "= prediction", gain.predict(X_test[:1]).round(3))
```

The values are exact, and the same as those of the `shap` package; 20,000 rows through 100 trees take 0.07 s against 7 s.

## Regression

```python
y_reg = 3 * X[:, 0] + np.sin(2 * X[:, 1]) + rng.normal(scale=0.3, size=len(X))
for m in (ml.Ridge(alpha=1.0), ml.HistGradientBoostingRegressor()):
    m.fit(X[:16_000], y_reg[:16_000])
    print(type(m).__name__, round(ml.r2_score(y_reg[16_000:], m.predict(X[16_000:])), 4))
```

## Clustering

```python
centers = np.array([[0, 0], [5, 5], [0, 6]])
B = np.concatenate([c + rng.normal(scale=0.7, size=(1000, 2)) for c in centers])
km = ml.KMeans(n_clusters=3, seed=0).fit(B)
db = ml.DBSCAN(eps=0.5, min_samples=10).fit(B)
gm = ml.GaussianMixture(n_components=3, seed=0).fit(B)
print("k-means centres:\n", km.cluster_centers_.round(2))
print("DBSCAN clusters:", db.n_clusters_, " silhouette:", round(ml.silhouette_score(B, km.labels_.astype(np.int32)), 3))
print("mixture weights:", gm.weights_.round(3))
```

`DBSCAN` needs a distance, and one distance does not fit dense and thin clusters at once. `HDBSCAN` needs only the smallest size a cluster may have. Points that
belong nowhere get the label -1:

```python
heap, cloud = rng.normal(0, 0.1, (1000, 2)), rng.normal(5, 1.5, (1000, 2))
found = ml.HDBSCAN(min_cluster_size=100, min_samples=10).fit(np.concatenate([heap, cloud, rng.uniform(-10, 12, (300, 2))]))
print(found.n_clusters_, "clusters;", int((found.labels_ == -1).sum()), "points of noise; surest member", found.probabilities_.max())
```

200,000 points in two columns take 0.16 s.

## Outlier detection

```python
normal = rng.normal(size=(2000, 4))
odd = rng.normal(loc=6, size=(20, 4))
iso = ml.IsolationForest(contamination=0.01, seed=0).fit(normal)     # expect about 1% outliers
print("flagged among odd rows:   ", (iso.predict(odd) == -1).mean())
print("flagged among normal rows:", (iso.predict(normal) == -1).mean().round(3))
```

## The nearest of many vectors

Embeddings turn texts, pictures or products into vectors, and similar things lie close together. `VectorIndex` finds the closest ones without comparing with all of them:

```python
rng = np.random.default_rng(0)
vectors = (rng.normal(size=(200, 64))[rng.integers(0, 200, 50_000)] + 0.4 * rng.normal(size=(50_000, 64))).astype(np.float32)
index = ml.VectorIndex(metric="cosine")
index.add(vectors[:40_000])
index.add(vectors[40_000:])                                          # more rows at any time
likeness, rows = index.search(vectors[7], count=3)
print(rows, likeness.round(3))

fresh = rng.random(50_000) < 0.3                                     # e.g. only what is in stock
likeness, rows = index.search(vectors[:100], count=10, among=fresh)
print(rows.shape, fresh[rows].all())
```

`metric` can also be `'euclidean'` or `'dot'`. The answer is not guaranteed to be complete: `effort` (64) says how thoroughly to look. With `'dot'` take 128 or more, because it misses more at the same effort. `save` and `load` keep
the index in a file.

| 100,000 rows of 128 numbers, ten nearest | `VectorIndex` | faiss (HNSW, same links and effort) |
|---|---|---|
| Building | 2.1 s | 2.3 s |
| `effort=16`: found, time per question | 99.8%, 6.7 µs | 98.4%, 3.9 µs |
| `effort=64` | 100.0%, 8.3 µs | 100.0%, 8.7 µs |

Comparing with every row takes 1.1 ms a question in NumPy. Small sets, and filters that leave few rows, are compared exactly. Rows of 256 numbers or more are also kept as bytes, which find
the way faster; the last comparison is always exact.

## How sure is a prediction?

A model gives one number, or probabilities that are often too sure of themselves. Conformal prediction adds a promise: the truth lies in the range, or in the set of classes, in
nine of ten cases (or whatever share you ask for), whatever the model is. It needs some rows that the model was not trained on.

```python
target = X[:, 0] + 0.5 * rng.normal(size=len(X))
model_r = ml.HistGradientBoostingRegressor(max_iter=50, seed=0).fit(X[:10_000], target[:10_000])
off = np.abs(target[10_000:15_000] - model_r.predict(X[10_000:15_000]))  # errors on rows it has not seen
limit = ml.conformal_limit(off, miss=0.1)
new = np.abs(target[15_000:] - model_r.predict(X[15_000:]))
print("range: prediction +-", round(limit, 2), "; it holds in", round(float((new <= limit).mean()), 3), "of new cases")
```

- `conformal_limit(..., groups=)` gives each group its own limit, so that it holds for the hard cases too.
- `ConformalSets(miss=0.1).fit(proba, y)` turns class probabilities into sets of classes that contain the right one.
- `AdaptiveLimit` follows a stream whose errors change with time: `limit` before each value, `update(score)` after it.

The promise is for new cases that come from the same source as the held-out rows. When the world changes, use `AdaptiveLimit`.

## Sorting time series

Which machine is about to fail, which gesture was made? `MiniRocket` turns every series into 9,996 numbers (how often certain small patterns fit), and a ridge classifier learns
the classes from these. It is among the most accurate methods and takes seconds where others take hours.

```python
t = np.linspace(0, 1, 300)
kind = rng.integers(0, 3, 400)
waves = np.sin(2 * np.pi * (5 + 2 * kind[:, None]) * (t + rng.random((400, 1)))) + rng.normal(0, 1, (400, 300))
rocket = ml.MiniRocket(seed=0)
classes = ml.RidgeClassifierCV().fit(rocket.fit_transform(waves[:200]), kind[:200])
print("right:", (classes.predict(rocket.transform(waves[200:])) == kind[200:]).mean())
```

A series of 500 values takes 0.05 ms. Several channels go in as (series, channels, length). `RidgeCV` and `RidgeClassifierCV` choose the strength of the penalty by leaving out each row in turn, without
fitting again. More for series: [Time series](series.md).

## Saving and loading

Every model saves to one file. `ml.load` returns an object of the right class:

```python
model.save("model.fvm")
back = ml.load("model.fvm")
print(ml.model_kind("model.fvm"), np.array_equal(back.predict(X_test), model.predict(X_test)))
```

## Tables as input

PCA also takes a fosvirta `Table` and reads it one batch at a time, so data on disk or larger than memory works. See
[PCA for large data](embeddings.md#pca-for-data-larger-than-memory).

Next: [PCA, t-SNE and UMAP](embeddings.md).
