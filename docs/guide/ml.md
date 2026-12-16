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
| Clustering | `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture` |
| Outlier detection | `IsolationForest`, `LocalOutlierFactor` |
| Decomposition and embeddings | `PCA`, `TSNE`, `UMAP` (see [PCA, t-SNE and UMAP](embeddings.md)) |
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `PolynomialFeatures` |
| Outliers and skew in features | `Winsorizer`, `AdaptiveWinsorizer`, `OutlierHandler`, `AdaptiveSkewnessHandler` |

Each estimator's options are listed in the [API reference](../api/ml.md).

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

## Outlier detection

```python
normal = rng.normal(size=(2000, 4))
odd = rng.normal(loc=6, size=(20, 4))
iso = ml.IsolationForest(contamination=0.01, seed=0).fit(normal)     # expect about 1% outliers
print("flagged among odd rows:   ", (iso.predict(odd) == -1).mean())
print("flagged among normal rows:", (iso.predict(normal) == -1).mean().round(3))
```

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
