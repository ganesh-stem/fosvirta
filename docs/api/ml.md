# fosvirta.ml

Machine learning with a scikit-learn-style API: linear models, trees and ensembles, neighbours, clustering, decomposition and embeddings, preprocessing, model selection and metrics.

```python
from fosvirta import ml
```

| name | summary |
|---|---|
| [`AdaptiveLimit`](#adaptivelimit) | A limit for errors that arrive one after the other, corrected at every step so that the share of misses stays at `miss` even when the data change... |
| [`AdaptiveSkewnessHandler`](#adaptiveskewnesshandler) | Yeo-Johnson / Box-Cox transforms of skewed columns, with thresholds adapted to the skewness pattern of all columns. |
| [`AdaptiveWinsorizer`](#adaptivewinsorizer) | Skewness handling (optional), then per-column percentiles chosen from the share of IQR outliers (1/99, 2/98 or 3/97), infinite values replaced by the Q1/Q3... |
| [`AgglomerativeClustering`](#agglomerativeclustering) | Hierarchical clustering. |
| [`BernoulliNB`](#bernoullinb) | Naive Bayes for binary features (x > binarize), smoothing alpha. |
| [`ConformalSets`](#conformalsets) | Turns a classifier's probabilities into sets of classes that contain the right one with probability 1 - miss, however wrong the probabilities are: fit on... |
| [`DBSCAN`](#dbscan) | Density-based clustering (exact, KD-tree). |
| [`DecisionTreeClassifier`](#decisiontreeclassifier) | CART classification tree on binned features: exact (scikit-learn's splits) when a feature has &lt;= max_bins (65535) distinct values. |
| [`DecisionTreeRegressor`](#decisiontreeregressor) | CART regression tree (squared error) on binned features. |
| [`Distribution`](#distribution) | A parameter distribution for random search: uniform, loguniform or randint. |
| [`ElasticNet`](#elasticnet) | Linear regression with a mix of L1 and L2 penalties (scikit-learn's ElasticNet). |
| [`GaussianMixture`](#gaussianmixture) | Gaussian mixture fitted by EM (initialized by k-means). |
| [`GaussianNB`](#gaussiannb) | Gaussian naive Bayes (scikit-learn's var_smoothing). |
| [`HDBSCAN`](#hdbscan) | Clusters of any shape and of different density, without choosing a distance or a number (Campello et al. |
| [`HistGradientBoostingClassifier`](#histgradientboostingclassifier) | Histogram gradient boosting (scikit-learn's, with its early stopping): log loss, one tree per class per iteration for more than two classes. |
| [`HistGradientBoostingRegressor`](#histgradientboostingregressor) | Histogram gradient boosting, squared error. |
| [`HuberRegressor`](#huberregressor) | Robust regression (scikit-learn HuberRegressor): squared loss for \|r\| &lt;= epsilon\*scale, linear beyond; the scale is fitted too. |
| [`IsolationForest`](#isolationforest) | Isolation forest (scikit-learn's scoring): score_samples lower = more abnormal; predict: 1 / -1. |
| [`KFold`](#kfold) | k-fold cross-validation splits (contiguous folds of a seeded order). |
| [`KMeans`](#kmeans) | k-means clustering. |
| [`KNeighborsClassifier`](#kneighborsclassifier) | k-nearest neighbors classification (exact KD-tree search; ties by training row). |
| [`KNeighborsRegressor`](#kneighborsregressor) | k-nearest neighbors regression (mean or 1/distance-weighted mean). |
| [`Lasso`](#lasso) | (1/2n)\|\|y - Xw\|\|^2 + alpha \|\|w\|\|_1 (scikit-learn Lasso): coordinate descent, duality-gap stop. |
| [`LinearDiscriminantAnalysis`](#lineardiscriminantanalysis) | Linear discriminant analysis: shared covariance, priors from the data; shrinkage in [0, 1]. |
| [`LinearRegression`](#linearregression) | Ordinary least squares (normal equations; minimum-norm solution when X is rank-deficient). |
| [`LinearSVC`](#linearsvc) | Linear support vector classifier: 1/2\|\|w\|\|^2 + C sum squared hinge (liblinear's default primal), one-vs-rest for more than two classes. |
| [`LinearSVR`](#linearsvr) | Linear support vector regression: 1/2\|\|w\|\|^2 + C sum max(0, \|y - f(x)\| - epsilon)^2 (liblinear's squared epsilon-insensitive loss; intercept as a penalized... |
| [`LocalOutlierFactor`](#localoutlierfactor) | Local outlier factor (scikit-learn's): fit_predict gives 1 (inlier) / -1 (outlier) for the training rows; novelty=True: predict / score_samples /... |
| [`LogisticRegression`](#logisticregression) | Logistic regression, scikit-learn's objective C sum(log loss) + 1/2\|\|W\|\|^2: binary (sigmoid) or multinomial (softmax). |
| [`MaxAbsScaler`](#maxabsscaler) | x / max\|x\| per feature. |
| [`MinMaxScaler`](#minmaxscaler) | Each feature to feature_range: x \* scale_ + min_. |
| [`MiniRocket`](#minirocket) | Thousands of simple features of a time series, for telling series apart with a linear model (Dempster, Schmidt and Webb, KDD 2021): how often each of 84... |
| [`MultinomialNB`](#multinomialnb) | Naive Bayes for counts (non-negative features), smoothing alpha. |
| [`OutlierHandler`](#outlierhandler) | Outliers by bounds: method 'iqr' (Q1 - k IQR, Q3 + k IQR; k = 1.5), 'zscore' (mean +- k std; k = 3), 'modified_zscore' (median +- k MAD / 0.6745; k = 3.5),... |
| [`PCA`](#pca) | Principal component analysis (scikit-learn's full solver, computed from the covariance: the data is never copied or centred in memory; component signs as... |
| [`PolynomialFeatures`](#polynomialfeatures) | Polynomial and interaction features, in scikit-learn's column order. |
| [`RandomForestClassifier`](#randomforestclassifier) | Random forest: bootstrap rows, a random feature subset per split, trees in parallel. |
| [`RandomForestRegressor`](#randomforestregressor) | Random forest regression (max_features: all by default). |
| [`Ridge`](#ridge) | Least squares + alpha \|\|w\|\|^2 (scikit-learn Ridge); closed form. |
| [`RidgeCV`](#ridgecv) | Least squares with the penalty alpha that predicts best: every row is left out once, exactly and without fitting again. |
| [`RidgeClassifierCV`](#ridgeclassifiercv) | A linear classifier by least squares on +1 (this class) and -1 (another), with the penalty chosen as in RidgeCV: the usual partner of MiniRocket. |
| [`RobustScaler`](#robustscaler) | (x - median) / IQR (quantile_range in percent, as scikit-learn). |
| [`SGDClassifier`](#sgdclassifier) | Stochastic gradient descent (scikit-learn's SGDClassifier updates): hinge, log_loss, modified_huber, squared_hinge, perceptron; one-vs-rest in parallel. |
| [`SGDRegressor`](#sgdregressor) | Stochastic gradient descent (scikit-learn's SGDRegressor updates). |
| [`SearchCV`](#searchcv) | A fitted hyperparameter search (made by GridSearchCV, RandomizedSearchCV or HalvingSearchCV): fit(X, y), then best_params_, best_score_, best_estimator_,... |
| [`StandardScaler`](#standardscaler) | (x - mean) / std (population std; constant features: 1). |
| [`TSNE`](#tsne) | t-SNE (van der Maaten & Hinton; Barnes-Hut for 1000+ rows): a 2-D or 3-D map that keeps local neighbourhoods. |
| [`TargetEncoder`](#targetencoder) | Categories as numbers: every category becomes the mean of the target in its rows, pulled towards the overall mean where rows are few. |
| [`TreeExplainer`](#treeexplainer) | Why did a tree model say that? |
| [`Tuner`](#tuner) | Finds good settings of anything that is slow to try, in few trials: it learns from the trials so far where good ones lie (tree-structured Parzen estimator). |
| [`UMAP`](#umap) | UMAP (McInnes, Healy & Melville): a map that keeps local neighbourhoods and more of the global layout than t-SNE, and places new rows with transform(). |
| [`VectorIndex`](#vectorindex) | The nearest of many vectors (embeddings of texts, pictures, products) without comparing with all of them. |
| [`Winsorizer`](#winsorizer) | Per-column percentile bounds (pandas quantile); values below / above are clipped. |
| [`GridSearchCV`](#gridsearchcv) | Every combination of param_grid (a dict of value lists, or a list of such dicts), scored by cross validation. |
| [`HalvingSearchCV`](#halvingsearchcv) | Successive halving: try many settings cheaply, keep the best 1/factor, give them factor times more, until one round runs at the full budget. |
| [`RandomizedSearchCV`](#randomizedsearchcv) | n_iter random settings: each parameter a list of values or a distribution (fosvirta.ml.uniform, loguniform, randint, or scipy.stats), drawn with seed. |
| [`StratifiedKFold`](#stratifiedkfold) | k-fold splits keeping each fold's class mix (scikit-learn's allocation); split(X, y). |
| [`accuracy_score`](#accuracy_score) | Fraction of predictions equal to the true labels. |
| [`classification_report`](#classification_report) | A text report of precision, recall and F1 for each class. |
| [`conformal_limit`](#conformal_limit) | The size of error that a new row does not pass with probability 1 - miss, whatever the model: scores are its errors on rows it was not trained on, for... |
| [`confusion_matrix`](#confusion_matrix) | Rows: true class, columns: predicted (labels sorted, or as given). |
| [`cross_val_predict`](#cross_val_predict) | Out-of-fold predictions: each row predicted by a model that never saw it (for stacking, blending and honest validation). |
| [`cross_val_score`](#cross_val_score) | One score per fold (higher is better). |
| [`f1_score`](#f1_score) | F1 score: the harmonic mean of precision and recall. |
| [`fbeta_score`](#fbeta_score) | F-beta score: a weighted harmonic mean of precision and recall. |
| [`knn_graph`](#knn_graph) | (distances, indices) of every row's n_neighbors nearest other rows (Euclidean, ascending). |
| [`load`](#load) | Load a model saved with .save(path); returns an object of the right class. |
| [`log_loss`](#log_loss) | Mean negative log-likelihood (probabilities clipped to [eps, 1 - eps]). |
| [`loguniform`](#loguniform) | Floats whose logarithm is uniform over [log low, log high): for learning rates, regularization. |
| [`mean_absolute_error`](#mean_absolute_error) | Mean absolute difference between predictions and targets. |
| [`mean_squared_error`](#mean_squared_error) | Mean squared difference between predictions and targets. |
| [`model_kind`](#model_kind) | The model type stored in a saved model file. |
| [`permutation_importance`](#permutation_importance) | Permutation importance of every feature for a fitted model: the score on (X, y) minus the score with that feature's values shuffled, n_repeats times (higher... |
| [`power_lambda`](#power_lambda) | Maximum-likelihood power-transform lambda (as sklearn PowerTransformer). |
| [`precision_recall_fscore_support`](#precision_recall_fscore_support) | Precision, recall, F-score and support for each class. |
| [`precision_score`](#precision_score) | Precision: the fraction of predicted positives that are positive. |
| [`quantile`](#quantile) | pandas Series.quantile (linear interpolation; NaN ignored). |
| [`r2_score`](#r2_score) | Coefficient of determination: the share of the target's variance explained (1 is perfect). |
| [`randint`](#randint) | Integers low, low + 1, ..., high - 1, equally likely. |
| [`recall_score`](#recall_score) | Recall: the fraction of actual positives that are predicted positive. |
| [`roc_auc_score`](#roc_auc_score) | Area under the ROC curve: binary (scores of the larger label) or one-vs-rest (probabilities, one column per class). |
| [`root_mean_squared_error`](#root_mean_squared_error) | Square root of the mean squared error. |
| [`search`](#search) | Hyperparameter search for anything you can score: objective(params) -> score (for method='halving': objective(params, budget), the budget being epochs,... |
| [`silhouette_score`](#silhouette_score) | Mean silhouette coefficient (labels: int32). |
| [`skewness`](#skewness) | scipy.stats.skew (bias=True) of the finite values. |
| [`train_test_split`](#train_test_split) | Split arrays (numpy, lists, pandas) into train and test parts: [a_train, a_test, b_train, b_test, ...]. |
| [`trustworthiness`](#trustworthiness) | How well an embedding keeps local neighbourhoods, in [0, 1] (as scikit-learn's trustworthiness; exact, O(rows^2)). |
| [`uniform`](#uniform) | Floats spread evenly over [low, high). |

## AdaptiveLimit

```python
AdaptiveLimit(miss: float = 0.1, rate: float = 0.05, window: int = 200, correct: bool = True) -> None
```

A limit for errors that arrive one after the other, corrected at every step so that the share of misses stays at `miss` even when the data change (forecasts, moving obstacles, sensors that age). rate: how strongly one miss moves it, as a share of the errors' spread over the last `window`; correct: also undo any drift of the share so far.

**Attributes**

| name | type | description |
|---|---|---|
| `limit` |  | For the next error. |
| `missed` |  | The share of misses so far. |

### AdaptiveLimit.update

```python
update(score: object) -> object
```

One error, or several in order. Returns the limit that was in force for each: score > limit was a miss.

## AdaptiveSkewnessHandler

```python
AdaptiveSkewnessHandler(base_threshold: float = 1.0, method: str = 'yeo-johnson', adaptive_threshold: bool = True) -> None
```

Yeo-Johnson / Box-Cox transforms of skewed columns, with thresholds adapted to the skewness pattern of all columns.

**Attributes**

| name | type | description |
|---|---|---|
| `skewness_pattern` | `str` | Which columns were found skewed, and in which direction. |

### AdaptiveSkewnessHandler.fit

```python
fit(data: object, columns: object | None = None) -> fosvirta.ml.AdaptiveSkewnessHandler
```

### AdaptiveSkewnessHandler.fit_transform

```python
fit_transform(data: object, columns: object | None = None) -> object
```

### AdaptiveSkewnessHandler.get_summary

```python
get_summary() -> dict
```

### AdaptiveSkewnessHandler.save

```python
save(path: str) -> None
```

### AdaptiveSkewnessHandler.transform

```python
transform(data: object) -> object
```

## AdaptiveWinsorizer

```python
AdaptiveWinsorizer(lower_percentile: float = 0.05, upper_percentile: float = 0.95, adaptive: bool = True, handle_skewness: bool = True, skew_threshold: float = 1.0, adaptive_skew_threshold: bool = True, method: str = 'yeo-johnson') -> None
```

Skewness handling (optional), then per-column percentiles chosen from the share of IQR outliers (1/99, 2/98 or 3/97), infinite values replaced by the Q1/Q3 midpoint, then clipping.

**Attributes**

| name | type | description |
|---|---|---|
| `column_bounds` | `dict[str, tuple[float, float]]` | Lower and upper bound per column. |

### AdaptiveWinsorizer.fit

```python
fit(data: object, columns: object | None = None) -> fosvirta.ml.AdaptiveWinsorizer
```

### AdaptiveWinsorizer.fit_transform

```python
fit_transform(data: object, columns: object | None = None) -> object
```

### AdaptiveWinsorizer.get_summary

```python
get_summary() -> dict
```

### AdaptiveWinsorizer.save

```python
save(path: str) -> None
```

### AdaptiveWinsorizer.transform

```python
transform(data: object) -> object
```

## AgglomerativeClustering

```python
AgglomerativeClustering(n_clusters: int = 2, linkage: str = 'ward', distance_threshold: float = -1.0, num_threads: int = 0) -> None
```

Hierarchical clustering. linkage: 'ward', 'complete', 'average', 'single'. distance_threshold >= 0 cuts by distance instead of n_clusters. linkage_matrix_ is scipy-compatible (for dendrograms).

**Attributes**

| name | type | description |
|---|---|---|
| `labels_` | `object` | Cluster label of each training row (-1 marks noise where the method has it). |
| `linkage_matrix_` | `object` | The merge tree, in SciPy's linkage format. |
| `n_clusters_` | `int` | Number of clusters found. |

### AgglomerativeClustering.fit

```python
fit(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> fosvirta.ml.AgglomerativeClustering
```

### AgglomerativeClustering.fit_predict

```python
fit_predict(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

## BernoulliNB

```python
BernoulliNB(alpha: float = 1.0, binarize: float = 0.0, fit_prior: bool = True, num_threads: int = 0) -> None
```

Naive Bayes for binary features (x > binarize), smoothing alpha.

**Attributes**

| name | type | description |
|---|---|---|
| `class_log_prior_` | `object` | Log probability of each class. |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `feature_log_prob_` | `object` | Log probability of each feature given a class. |

### BernoulliNB.fit

```python
fit(X: object, y: object) -> object
```

### BernoulliNB.predict

```python
predict(X: object) -> object
```

### BernoulliNB.predict_proba

```python
predict_proba(X: object) -> object
```

### BernoulliNB.save

```python
save(path: str) -> None
```

### BernoulliNB.score

```python
score(X: object, y: object) -> float
```

## ConformalSets

```python
ConformalSets(miss: float = 0.1, adaptive: bool = True, penalty: float = 0.0, free: int = 1, random: bool = True, seed: int = 0, num_threads: int = 0) -> None
```

Turns a classifier's probabilities into sets of classes that contain the right one with probability 1 - miss, however wrong the probabilities are: fit on rows it was not trained on, then sets(). adaptive: larger sets for harder rows (False: the smallest sets on average); penalty for each class after the first `free` ones, against long sets; random: meets the share exactly instead of passing it.

**Attributes**

| name | type | description |
|---|---|---|
| `limit` | `float` |  |

### ConformalSets.fit

```python
fit(proba: object, y: object) -> object
```

proba: rows x classes; y: the column of the right class, 0 .. classes - 1.

### ConformalSets.sets

```python
sets(proba: object) -> object
```

Rows x classes, True for the classes that cannot be ruled out.

## DBSCAN

```python
DBSCAN(eps: float = 0.5, min_samples: int = 5, num_threads: int = 0) -> None
```

Density-based clustering (exact, KD-tree). labels_: -1 = noise.

**Attributes**

| name | type | description |
|---|---|---|
| `core_sample_indices_` | `object` | Indices of the core rows. |
| `labels_` | `object` | Cluster label of each training row (-1 marks noise where the method has it). |
| `n_clusters_` | `int` | Number of clusters found. |

### DBSCAN.fit

```python
fit(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> fosvirta.ml.DBSCAN
```

### DBSCAN.fit_predict

```python
fit_predict(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

## DecisionTreeClassifier

```python
DecisionTreeClassifier(criterion: str = 'gini', max_depth: object | None = None, min_samples_split: int = 2, min_samples_leaf: int = 1, max_leaf_nodes: object | None = None, max_features: object | None = None, min_impurity_decrease: float = 0.0, max_bins: int = 65535, seed: int = 0, num_threads: int = 0) -> None
```

CART classification tree on binned features: exact (scikit-learn's splits) when a feature has &lt;= max_bins (65535) distinct values.

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### DecisionTreeClassifier.fit

```python
fit(X: object, y: object) -> object
```

Fit; X may contain NaN (missing values: each split learns where they go).

### DecisionTreeClassifier.predict

```python
predict(X: object) -> object
```

### DecisionTreeClassifier.predict_proba

```python
predict_proba(X: object) -> object
```

### DecisionTreeClassifier.save

```python
save(path: str) -> None
```

### DecisionTreeClassifier.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## DecisionTreeRegressor

```python
DecisionTreeRegressor(criterion: str = 'squared_error', max_depth: object | None = None, min_samples_split: int = 2, min_samples_leaf: int = 1, max_leaf_nodes: object | None = None, max_features: object | None = None, min_impurity_decrease: float = 0.0, max_bins: int = 65535, seed: int = 0, num_threads: int = 0) -> None
```

CART regression tree (squared error) on binned features.

**Attributes**

| name | type | description |
|---|---|---|
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### DecisionTreeRegressor.fit

```python
fit(X: object, y: object) -> object
```

Fit; X may contain NaN (missing values: each split learns where they go).

### DecisionTreeRegressor.predict

```python
predict(X: object) -> object
```

### DecisionTreeRegressor.save

```python
save(path: str) -> None
```

### DecisionTreeRegressor.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## Distribution

A parameter distribution for random search: uniform, loguniform or randint.

**Attributes**

| name | type | description |
|---|---|---|
| `high` | `float` | Upper bound of each action dimension. |
| `kind` | `str` | The layer, optimizer or environment type. |
| `low` | `float` | Lower bound of each action dimension. |

## ElasticNet

```python
ElasticNet(alpha: float = 1.0, l1_ratio: float = 0.5, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 0.0001, num_threads: int = 0) -> None
```

(1/2n)||y - Xw||^2 + alpha l1_ratio ||w||_1 + alpha (1 - l1_ratio)/2 ||w||^2 (scikit-learn ElasticNet).

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### ElasticNet.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### ElasticNet.predict

```python
predict(X: object) -> object
```

### ElasticNet.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### ElasticNet.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## GaussianMixture

```python
GaussianMixture(n_components: int = 1, covariance_type: str = 'full', max_iter: int = 100, tol: float = 0.001, reg_covar: float = 1e-06, n_init: int = 1, seed: int = 0, num_threads: int = 0) -> None
```

Gaussian mixture fitted by EM (initialized by k-means). covariance_type: 'full', 'diag', 'spherical'.

**Attributes**

| name | type | description |
|---|---|---|
| `converged_` | `bool` | Whether the fit converged. |
| `covariances_` | `object` | Covariance of each mixture component. |
| `lower_bound_` | `float` | Final lower bound on the log-likelihood. |
| `means_` | `object` | Mean of each mixture component. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `weights_` | `object` | Weight of each mixture component. |

### GaussianMixture.aic

```python
aic(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> float
```

### GaussianMixture.bic

```python
bic(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> float
```

### GaussianMixture.fit

```python
fit(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> fosvirta.ml.GaussianMixture
```

### GaussianMixture.predict

```python
predict(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

### GaussianMixture.predict_proba

```python
predict_proba(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

### GaussianMixture.save

```python
save(path: str) -> None
```

### GaussianMixture.score

```python
score(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> float
```

Mean log-likelihood of X.

## GaussianNB

```python
GaussianNB(var_smoothing: float = 1e-09, num_threads: int = 0) -> None
```

Gaussian naive Bayes (scikit-learn's var_smoothing).

**Attributes**

| name | type | description |
|---|---|---|
| `class_prior_` | `object` | Probability of each class. |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `theta_` | `object` | Per-class mean of each feature. |
| `var_` | `object` | Per-feature variance of the training data. |

### GaussianNB.fit

```python
fit(X: object, y: object) -> object
```

### GaussianNB.predict

```python
predict(X: object) -> object
```

### GaussianNB.predict_proba

```python
predict_proba(X: object) -> object
```

### GaussianNB.save

```python
save(path: str) -> None
```

### GaussianNB.score

```python
score(X: object, y: object) -> float
```

## HDBSCAN

```python
HDBSCAN(min_cluster_size: int = 5, min_samples: int | None = None, alpha: float = 1.0, leaves: bool = False, allow_single_cluster: bool = False, num_threads: int = 0) -> None
```

Clusters of any shape and of different density, without choosing a distance or a number (Campello et al. 2013); points that belong nowhere get the label -1.
min_cluster_size: fewer points are not a cluster. min_samples: the neighbours (itself among them) that a point's density is measured by; more means more noise
(default: min_cluster_size). leaves: the smallest clusters of the hierarchy instead of the most lasting ones. As scikit-learn's HDBSCAN.

**Attributes**

| name | type | description |
|---|---|---|
| `labels_` | `object` | Cluster label of each training row (-1 marks noise where the method has it). |
| `n_clusters_` | `int` | Number of clusters found. |
| `probabilities_` |  | How firmly each point belongs to its cluster, 0 to 1. |

### HDBSCAN.fit

```python
fit(X: object, y: object | None = None) -> object
```

### HDBSCAN.fit_predict

```python
fit_predict(X: object, y: object | None = None) -> object
```

## HistGradientBoostingClassifier

```python
HistGradientBoostingClassifier(learning_rate: float = 0.1, max_iter: int = 100, max_leaf_nodes: object | None = 31, max_depth: object | None = None, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: object = 'auto', validation_fraction: object | None = 0.1, n_iter_no_change: int = 10, tol: float = 1e-07, seed: int = 0, num_threads: int = 0, gradient_bits: object | None = None, eval_metric: object = 'loss', higher_is_better: object | None = None, keep_best: bool = True, verbose: int = 0) -> None
```

Histogram gradient boosting (scikit-learn's, with its early stopping): log loss, one tree per class per iteration for more than two classes. gradient_bits=2..8: quantized training (faster histograms, slightly different trees); None: exact.

eval_metric: what is measured on the held-out rows (or fit's eval_set): 'loss' (default), 'logloss', 'accuracy', 'error', 'auc' (two classes), or a function f(y_true, y_pred) -> float (with higher_is_better). Early stopping follows it. keep_best=True (default): the model keeps the iterations up to the best one on those rows. verbose=N prints the training loss and the metric every N iterations.

**Attributes**

| name | type | description |
|---|---|---|
| `best_iteration_` |  | The iteration with the best metric (the number of iterations the model keeps with keep_best=True). |
| `best_score_` |  | The metric at the best iteration. |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `eval_metric_` |  | The name of the evaluation metric. |
| `eval_scores_` |  | The evaluation metric after each iteration (on the held-out rows or eval_set; the training rows without them). |
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `higher_is_better_` |  | True when a higher value of the metric is better. |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### HistGradientBoostingClassifier.fit

```python
fit(X: object, y: object, aux: object | None = None, eval_set: object | None = None) -> object
```

Fit. X may contain NaN (missing values: each split learns where they go).

aux: {'time': ..., 'event': ..., 'group': ...} for the rows of X, the side information of the 'c_index' metric (the rows held out for evaluation carry theirs). eval_set: (X, y) or (X, y, aux) to evaluate on instead of holding rows out: the metric of every iteration is printed with verbose, and the model keeps the iterations up to the best one.

### HistGradientBoostingClassifier.predict

```python
predict(X: object) -> object
```

### HistGradientBoostingClassifier.predict_proba

```python
predict_proba(X: object) -> object
```

### HistGradientBoostingClassifier.save

```python
save(path: str) -> None
```

### HistGradientBoostingClassifier.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## HistGradientBoostingRegressor

```python
HistGradientBoostingRegressor(learning_rate: float = 0.1, max_iter: int = 100, max_leaf_nodes: object | None = 31, max_depth: object | None = None, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: object = 'auto', validation_fraction: object | None = 0.1, n_iter_no_change: int = 10, tol: float = 1e-07, seed: int = 0, num_threads: int = 0, gradient_bits: object | None = None, eval_metric: object = 'loss', higher_is_better: object | None = None, keep_best: bool = True, verbose: int = 0) -> None
```

Histogram gradient boosting, squared error. gradient_bits=2..8: quantized training (faster histograms, slightly different trees); None: exact.

eval_metric: what is measured on the held-out rows (or fit's eval_set): 'loss' (default), 'rmse', 'mae', 'r2', 'c_index' (Harrell's concordance index of the prediction as a risk, higher is better; fit(..., aux={'time': ..., 'event': ..., 'group': ...}), averaged over the groups), or a function f(y_true, y_pred) -> float (with higher_is_better). Early stopping follows it. keep_best=True (default): the model keeps the iterations up to the best one on those rows. verbose=N prints the training loss and the metric every N iterations.

**Attributes**

| name | type | description |
|---|---|---|
| `best_iteration_` |  | The iteration with the best metric (the number of iterations the model keeps with keep_best=True). |
| `best_score_` |  | The metric at the best iteration. |
| `eval_metric_` |  | The name of the evaluation metric. |
| `eval_scores_` |  | The evaluation metric after each iteration (on the held-out rows or eval_set; the training rows without them). |
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `higher_is_better_` |  | True when a higher value of the metric is better. |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### HistGradientBoostingRegressor.fit

```python
fit(X: object, y: object, aux: object | None = None, eval_set: object | None = None) -> object
```

Fit. X may contain NaN (missing values: each split learns where they go).

aux: {'time': ..., 'event': ..., 'group': ...} for the rows of X, the side information of the 'c_index' metric (the rows held out for evaluation carry theirs). eval_set: (X, y) or (X, y, aux) to evaluate on instead of holding rows out: the metric of every iteration is printed with verbose, and the model keeps the iterations up to the best one.

### HistGradientBoostingRegressor.predict

```python
predict(X: object) -> object
```

### HistGradientBoostingRegressor.save

```python
save(path: str) -> None
```

### HistGradientBoostingRegressor.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## HuberRegressor

```python
HuberRegressor(epsilon: float = 1.35, alpha: float = 0.0001, fit_intercept: bool = True, max_iter: int = 200, tol: float = 1e-07, num_threads: int = 0) -> None
```

Robust regression (scikit-learn HuberRegressor): squared loss for |r| &lt;= epsilon\*scale, linear beyond; the scale is fitted too. L-BFGS.

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### HuberRegressor.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### HuberRegressor.predict

```python
predict(X: object) -> object
```

### HuberRegressor.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### HuberRegressor.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## IsolationForest

```python
IsolationForest(n_estimators: int = 100, max_samples: object | None = 'auto', contamination: object = 'auto', seed: int = 0, num_threads: int = 0) -> None
```

Isolation forest (scikit-learn's scoring): score_samples lower = more abnormal; predict: 1 / -1.

**Attributes**

| name | type | description |
|---|---|---|
| `offset_` | `float` | Offset used to turn scores into decisions (a score below it is an outlier). |

### IsolationForest.decision_function

```python
decision_function(X: object) -> object
```

### IsolationForest.fit

```python
fit(X: object) -> object
```

### IsolationForest.fit_predict

```python
fit_predict(X: object) -> object
```

### IsolationForest.predict

```python
predict(X: object) -> object
```

### IsolationForest.save

```python
save(path: str) -> None
```

### IsolationForest.score_samples

```python
score_samples(X: object) -> object
```

## KFold

```python
KFold(n_splits: int = 5, shuffle: bool = False, seed: int = 0) -> None
```

k-fold cross-validation splits (contiguous folds of a seeded order).

### KFold.get_n_splits

```python
get_n_splits(X: object | None = None, y: object | None = None) -> int
```

### KFold.split

```python
split(X: object, y: object | None = None) -> list
```

The (train_indices, test_indices) of every fold.

## KMeans

```python
KMeans(n_clusters: int = 8, init: object = 'k-means++', algorithm: str = 'auto', n_init: int = 1, max_iter: int = 300, tol: float = 0.0001, seed: int = 0, batch_size: int = 0, num_threads: int = 0) -> None
```

k-means clustering. init: 'k-means++' (greedy, default), 'k-means||' (scalable), 'random' or an (n_clusters, n_features) array. algorithm: 'auto' (= 'hamerly'), 'lloyd', 'elkan', 'hamerly'. batch_size > 0: mini-batch k-means.

**Attributes**

| name | type | description |
|---|---|---|
| `cluster_centers_` | `object` | Coordinates of the cluster centres. |
| `inertia_` | `float` | Sum of squared distances of rows to their nearest centre. |
| `labels_` | `object` | Cluster label of each training row (-1 marks noise where the method has it). |
| `n_clusters` | `int` | Number of clusters requested. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### KMeans.fit

```python
fit(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> fosvirta.ml.KMeans
```

Cluster the rows of X (float64, C order).

### KMeans.fit_predict

```python
fit_predict(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

### KMeans.fit_table

```python
fit_table(table: fosvirta.Table, columns: Sequence[str], drop_null_rows: bool = False) -> fosvirta.ml.KMeans
```

Cluster numeric columns of a fosvirta.Table.

### KMeans.predict

```python
predict(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False]) -> object
```

### KMeans.save

```python
save(path: str) -> None
```

Save the fitted model (centers) to a file; fosvirta.ml.load(path) restores it.

## KNeighborsClassifier

```python
KNeighborsClassifier(n_neighbors: int = 5, weights: str = 'uniform', num_threads: int = 0) -> None
```

k-nearest neighbors classification (exact KD-tree search; ties by training row).

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |

### KNeighborsClassifier.fit

```python
fit(X: object, y: object) -> object
```

### KNeighborsClassifier.kneighbors

```python
kneighbors(X: object | None = None, n_neighbors: object | None = None) -> object
```

(distances, indices) of the nearest training rows; X None: of every training row, leaving itself out.

### KNeighborsClassifier.predict

```python
predict(X: object) -> object
```

### KNeighborsClassifier.predict_proba

```python
predict_proba(X: object) -> object
```

### KNeighborsClassifier.save

```python
save(path: str) -> None
```

Save (the training data is stored; the KD-tree is rebuilt at load).

### KNeighborsClassifier.score

```python
score(X: object, y: object) -> float
```

## KNeighborsRegressor

```python
KNeighborsRegressor(n_neighbors: int = 5, weights: str = 'uniform', num_threads: int = 0) -> None
```

k-nearest neighbors regression (mean or 1/distance-weighted mean).

### KNeighborsRegressor.fit

```python
fit(X: object, y: object) -> object
```

### KNeighborsRegressor.kneighbors

```python
kneighbors(X: object | None = None, n_neighbors: object | None = None) -> object
```

(distances, indices) of the nearest training rows; X None: of every training row, leaving itself out.

### KNeighborsRegressor.predict

```python
predict(X: object) -> object
```

### KNeighborsRegressor.save

```python
save(path: str) -> None
```

Save (the training data is stored; the KD-tree is rebuilt at load).

### KNeighborsRegressor.score

```python
score(X: object, y: object) -> float
```

## Lasso

```python
Lasso(alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 0.0001, num_threads: int = 0) -> None
```

(1/2n)||y - Xw||^2 + alpha ||w||_1 (scikit-learn Lasso): coordinate descent, duality-gap stop.

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### Lasso.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### Lasso.predict

```python
predict(X: object) -> object
```

### Lasso.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### Lasso.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## LinearDiscriminantAnalysis

```python
LinearDiscriminantAnalysis(shrinkage: object | None = None, num_threads: int = 0) -> None
```

Linear discriminant analysis: shared covariance, priors from the data; shrinkage in [0, 1].

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `object` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### LinearDiscriminantAnalysis.decision_function

```python
decision_function(X: object) -> object
```

### LinearDiscriminantAnalysis.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and integer class labels y; returns self.

### LinearDiscriminantAnalysis.predict

```python
predict(X: object) -> object
```

### LinearDiscriminantAnalysis.predict_proba

```python
predict_proba(X: object) -> object
```

### LinearDiscriminantAnalysis.save

```python
save(path: str) -> None
```

### LinearDiscriminantAnalysis.score

```python
score(X: object, y: object) -> float
```

Accuracy.

## LinearRegression

```python
LinearRegression(fit_intercept: bool = True, num_threads: int = 0) -> None
```

Ordinary least squares (normal equations; minimum-norm solution when X is rank-deficient).

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### LinearRegression.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### LinearRegression.predict

```python
predict(X: object) -> object
```

### LinearRegression.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### LinearRegression.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## LinearSVC

```python
LinearSVC(C: float = 1.0, fit_intercept: bool = True, intercept_scaling: float = 1.0, max_iter: int = 1000, tol: float = 1e-06, num_threads: int = 0) -> None
```

Linear support vector classifier: 1/2||w||^2 + C sum squared hinge (liblinear's default primal), one-vs-rest for more than two classes.

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `object` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### LinearSVC.decision_function

```python
decision_function(X: object) -> object
```

### LinearSVC.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and integer class labels y; returns self.

### LinearSVC.predict

```python
predict(X: object) -> object
```

### LinearSVC.predict_proba

```python
predict_proba(X: object) -> object
```

### LinearSVC.save

```python
save(path: str) -> None
```

### LinearSVC.score

```python
score(X: object, y: object) -> float
```

Accuracy.

## LinearSVR

```python
LinearSVR(C: float = 1.0, epsilon: float = 0.0, fit_intercept: bool = True, intercept_scaling: float = 1.0, max_iter: int = 1000, tol: float = 1e-06, num_threads: int = 0) -> None
```

Linear support vector regression: 1/2||w||^2 + C sum max(0, |y - f(x)| - epsilon)^2 (liblinear's squared epsilon-insensitive loss; intercept as a penalized feature).

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### LinearSVR.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### LinearSVR.predict

```python
predict(X: object) -> object
```

### LinearSVR.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### LinearSVR.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## LocalOutlierFactor

```python
LocalOutlierFactor(n_neighbors: int = 20, contamination: object = 'auto', novelty: bool = False, num_threads: int = 0) -> None
```

Local outlier factor (scikit-learn's): fit_predict gives 1 (inlier) / -1 (outlier) for the training rows; novelty=True: predict / score_samples / decision_function on new rows.

**Attributes**

| name | type | description |
|---|---|---|
| `n_neighbors_` | `int` | Number of neighbours actually used. |
| `negative_outlier_factor_` | `object` | Negative local outlier factor of each training row (lower is more abnormal). |
| `offset_` | `float` | Offset used to turn scores into decisions (a score below it is an outlier). |

### LocalOutlierFactor.decision_function

```python
decision_function(X: object) -> object
```

### LocalOutlierFactor.fit

```python
fit(X: object) -> object
```

### LocalOutlierFactor.fit_predict

```python
fit_predict(X: object) -> object
```

### LocalOutlierFactor.predict

```python
predict(X: object) -> object
```

### LocalOutlierFactor.save

```python
save(path: str) -> None
```

### LocalOutlierFactor.score_samples

```python
score_samples(X: object) -> object
```

## LogisticRegression

```python
LogisticRegression(penalty: object | None = 'l2', C: float = 1.0, fit_intercept: bool = True, max_iter: int = 500, tol: float = 1e-06, num_threads: int = 0) -> None
```

Logistic regression, scikit-learn's objective C sum(log loss) + 1/2||W||^2: binary (sigmoid) or multinomial (softmax). L-BFGS. penalty=None: no penalty.

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `object` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### LogisticRegression.decision_function

```python
decision_function(X: object) -> object
```

### LogisticRegression.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and integer class labels y; returns self.

### LogisticRegression.predict

```python
predict(X: object) -> object
```

### LogisticRegression.predict_proba

```python
predict_proba(X: object) -> object
```

### LogisticRegression.save

```python
save(path: str) -> None
```

### LogisticRegression.score

```python
score(X: object, y: object) -> float
```

Accuracy.

## MaxAbsScaler

```python
MaxAbsScaler(num_threads: int = 0) -> None
```

x / max|x| per feature.

**Attributes**

| name | type | description |
|---|---|---|
| `max_abs_` | `object` | Per-feature maximum absolute value. |
| `scale_` | `object` | Per-feature scale applied to the data. |

### MaxAbsScaler.fit

```python
fit(X: object) -> object
```

Fit (NaN ignored).

### MaxAbsScaler.fit_transform

```python
fit_transform(X: object) -> object
```

### MaxAbsScaler.inverse_transform

```python
inverse_transform(X: object) -> object
```

### MaxAbsScaler.save

```python
save(path: str) -> None
```

### MaxAbsScaler.transform

```python
transform(X: object) -> object
```

## MinMaxScaler

```python
MinMaxScaler(feature_range: tuple[float, float] = (0.0, 1.0), num_threads: int = 0) -> None
```

Each feature to feature_range: x \* scale_ + min_.

**Attributes**

| name | type | description |
|---|---|---|
| `min_` | `object` | Per-feature offset applied after scaling. |
| `scale_` | `object` | Per-feature scale applied to the data. |

### MinMaxScaler.fit

```python
fit(X: object) -> object
```

Fit (NaN ignored).

### MinMaxScaler.fit_transform

```python
fit_transform(X: object) -> object
```

### MinMaxScaler.inverse_transform

```python
inverse_transform(X: object) -> object
```

### MinMaxScaler.save

```python
save(path: str) -> None
```

### MinMaxScaler.transform

```python
transform(X: object) -> object
```

## MiniRocket

```python
MiniRocket(features: int = 9996, most_stretches: int = 32, seed: int = 0, threads: int = 0) -> None
```

Thousands of simple features of a time series, for telling series apart with a linear model (Dempster, Schmidt and Webb, KDD 2021): how often each of 84
short patterns, stretched over the series by up to `most_stretches` lengths, exceeds a level. Then ml.RidgeClassifierCV, or any other model.
X: n x length, or n x channels x length; every series equally long, at least 9 values.

**Attributes**

| name | type | description |
|---|---|---|
| `features` | `int` |  |

### MiniRocket.fit

```python
fit(X: object, y: object | None = None) -> object
```

Chooses the levels from these series.

### MiniRocket.fit_transform

```python
fit_transform(X: object, y: object | None = None) -> object
```

### MiniRocket.transform

```python
transform(X: object) -> object
```

n x features (float32), each a share from 0 to 1.

## MultinomialNB

```python
MultinomialNB(alpha: float = 1.0, fit_prior: bool = True, num_threads: int = 0) -> None
```

Naive Bayes for counts (non-negative features), smoothing alpha.

**Attributes**

| name | type | description |
|---|---|---|
| `class_log_prior_` | `object` | Log probability of each class. |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `feature_log_prob_` | `object` | Log probability of each feature given a class. |

### MultinomialNB.fit

```python
fit(X: object, y: object) -> object
```

### MultinomialNB.predict

```python
predict(X: object) -> object
```

### MultinomialNB.predict_proba

```python
predict_proba(X: object) -> object
```

### MultinomialNB.save

```python
save(path: str) -> None
```

### MultinomialNB.score

```python
score(X: object, y: object) -> float
```

## OutlierHandler

```python
OutlierHandler(method: str = 'iqr', k: object | None = None, lower_percentile: float = 0.05, upper_percentile: float = 0.95) -> None
```

Outliers by bounds: method 'iqr' (Q1 - k IQR, Q3 + k IQR; k = 1.5), 'zscore' (mean +- k std; k = 3), 'modified_zscore' (median +- k MAD / 0.6745; k = 3.5), 'percentile'. Then clip, flag, remove rows or set to missing.

**Attributes**

| name | type | description |
|---|---|---|
| `column_bounds` | `dict[str, tuple[float, float]]` | Lower and upper bound per column. |

### OutlierHandler.clip

```python
clip(data: object) -> object
```

### OutlierHandler.fit

```python
fit(data: object, columns: object | None = None) -> fosvirta.ml.OutlierHandler
```

### OutlierHandler.flag

```python
flag(data: object) -> object
```

Per row: True if any fitted column is outside its bounds.

### OutlierHandler.remove

```python
remove(data: object) -> object
```

The rows without outliers.

### OutlierHandler.save

```python
save(path: str) -> None
```

### OutlierHandler.set_missing

```python
set_missing(data: object) -> object
```

### OutlierHandler.transform

```python
transform(data: object) -> object
```

Same as clip().

## PCA

```python
PCA(n_components: object | None = None, whiten: bool = False, num_threads: int = 0) -> None
```

Principal component analysis (scikit-learn's full solver, computed from the covariance: the data is never copied or centred in memory; component signs as svd_flip). fit / partial_fit take a numpy array (float32 is read in place) or a fosvirta.Table (columns=: which numeric columns; default all), read one batch at a time, so tables spilled to disk work. partial_fit adds more data; the result is exactly that of one fit on all of it.

**Attributes**

| name | type | description |
|---|---|---|
| `components_` | `object` | Principal axes, one row per component. |
| `explained_variance_` | `object` | Variance explained by each component. |
| `explained_variance_ratio_` | `object` | Fraction of the total variance explained by each component. |
| `mean_` | `object` | Per-feature mean of the training data. |
| `n_components_` | `int` | Number of components kept. |
| `n_samples_seen_` | `int` | Number of rows seen so far (over all fit / partial_fit calls). |
| `noise_variance_` | `float` | Estimated noise variance (the mean of the discarded components' variances). |
| `singular_values_` | `object` | Singular values of the centred data for each component. |

### PCA.fit

```python
fit(X: object, columns: object | None = None) -> object
```

### PCA.fit_transform

```python
fit_transform(X: object) -> object
```

### PCA.inverse_transform

```python
inverse_transform(Z: object) -> object
```

### PCA.partial_fit

```python
partial_fit(X: object, columns: object | None = None) -> object
```

Adds X (an array or a Table) to the data seen so far; the model is solved again on first use.

### PCA.partial_fit_summary

```python
partial_fit_summary(summary: bytes) -> object
```

Adds the data of a summary (from summary() or Cluster.pca_summary()).

### PCA.save

```python
save(path: str) -> None
```

### PCA.summary

```python
summary() -> bytes
```

The exact summary of the data seen (rows, means, scatter matrix) as bytes, to merge elsewhere.

### PCA.transform

```python
transform(X: object) -> object
```

## PolynomialFeatures

```python
PolynomialFeatures(degree: int = 2, interaction_only: bool = False, include_bias: bool = True, num_threads: int = 0) -> None
```

Polynomial and interaction features, in scikit-learn's column order.

### PolynomialFeatures.fit

```python
fit(X: object) -> object
```

### PolynomialFeatures.fit_transform

```python
fit_transform(X: object) -> object
```

### PolynomialFeatures.transform

```python
transform(X: object) -> object
```

## RandomForestClassifier

```python
RandomForestClassifier(n_estimators: int = 100, criterion: str = 'gini', max_depth: object | None = None, min_samples_split: int = 2, min_samples_leaf: int = 1, max_leaf_nodes: object | None = None, max_features: object = 'sqrt', min_impurity_decrease: float = 0.0, bootstrap: bool = True, max_bins: int = 65535, seed: int = 0, num_threads: int = 0) -> None
```

Random forest: bootstrap rows, a random feature subset per split, trees in parallel. Seeded.

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### RandomForestClassifier.fit

```python
fit(X: object, y: object) -> object
```

Fit; X may contain NaN (missing values: each split learns where they go).

### RandomForestClassifier.predict

```python
predict(X: object) -> object
```

### RandomForestClassifier.predict_proba

```python
predict_proba(X: object) -> object
```

### RandomForestClassifier.save

```python
save(path: str) -> None
```

### RandomForestClassifier.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## RandomForestRegressor

```python
RandomForestRegressor(n_estimators: int = 100, criterion: str = 'squared_error', max_depth: object | None = None, min_samples_split: int = 2, min_samples_leaf: int = 1, max_leaf_nodes: object | None = None, max_features: object = 1.0, min_impurity_decrease: float = 0.0, bootstrap: bool = True, max_bins: int = 65535, seed: int = 0, num_threads: int = 0) -> None
```

Random forest regression (max_features: all by default).

**Attributes**

| name | type | description |
|---|---|---|
| `feature_importances_` | `object` | Importance of each feature (impurity decrease, normalized to sum to 1). |
| `n_features_in_` | `int` | Number of features seen during fit. |
| `n_iter_` | `int` | Number of iterations run by the solver. |
| `node_count_` | `int` | Total number of nodes over all trees. |
| `train_score_` |  | Gradient boosting with early stopping: minus the mean training loss before the first iteration and after each one fitted (also the iterations keep_best cut off). |
| `tree_count_` | `int` | Number of trees in the fitted model. |
| `validation_score_` |  | The same on the held-out validation rows (empty without them). |

### RandomForestRegressor.fit

```python
fit(X: object, y: object) -> object
```

Fit; X may contain NaN (missing values: each split learns where they go).

### RandomForestRegressor.predict

```python
predict(X: object) -> object
```

### RandomForestRegressor.save

```python
save(path: str) -> None
```

### RandomForestRegressor.score

```python
score(X: object, y: object) -> float
```

Accuracy (classifiers) or R^2 (regressors).

## Ridge

```python
Ridge(alpha: float = 1.0, fit_intercept: bool = True, num_threads: int = 0) -> None
```

Least squares + alpha ||w||^2 (scikit-learn Ridge); closed form.

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### Ridge.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### Ridge.predict

```python
predict(X: object) -> object
```

### Ridge.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### Ridge.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## RidgeCV

```python
RidgeCV(alphas: object | None = None, fit_intercept: bool = True, threads: int = 0) -> None
```

Least squares with the penalty alpha that predicts best: every row is left out once, exactly and without fitting again. Also quick with far more columns
than rows. alphas: to choose from (default 0.001 to 1000).

**Attributes**

| name | type | description |
|---|---|---|
| `alpha_` | `float` |  |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `errors_` |  | For each alpha: the mean squared error on a row that was left out. |
| `intercept_` | `object` | Learned intercept (bias) term. |

### RidgeCV.fit

```python
fit(X: object, y: object) -> object
```

y: n values, or n x targets (one alpha for all).

### RidgeCV.predict

```python
predict(X: object) -> object
```

## RidgeClassifierCV

```python
RidgeClassifierCV(alphas: object | None = None, fit_intercept: bool = True, threads: int = 0) -> None
```

A linear classifier by least squares on +1 (this class) and -1 (another), with the penalty chosen as in RidgeCV: the usual partner of MiniRocket.

**Attributes**

| name | type | description |
|---|---|---|
| `alpha_` | `float` |  |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `errors_` |  | For each alpha: the mean squared error on a row that was left out. |
| `intercept_` | `object` | Learned intercept (bias) term. |

### RidgeClassifierCV.decision_function

```python
decision_function(X: object) -> object
```

n x classes; two classes: n values, above 0 for the second.

### RidgeClassifierCV.fit

```python
fit(X: object, y: object) -> object
```

### RidgeClassifierCV.predict

```python
predict(X: object) -> object
```

## RobustScaler

```python
RobustScaler(with_centering: bool = True, with_scaling: bool = True, quantile_range: tuple[float, float] = (25.0, 75.0), num_threads: int = 0) -> None
```

(x - median) / IQR (quantile_range in percent, as scikit-learn).

**Attributes**

| name | type | description |
|---|---|---|
| `center_` | `object` | Per-feature centre subtracted from the data. |
| `scale_` | `object` | Per-feature scale applied to the data. |

### RobustScaler.fit

```python
fit(X: object) -> object
```

Fit (NaN ignored).

### RobustScaler.fit_transform

```python
fit_transform(X: object) -> object
```

### RobustScaler.inverse_transform

```python
inverse_transform(X: object) -> object
```

### RobustScaler.save

```python
save(path: str) -> None
```

### RobustScaler.transform

```python
transform(X: object) -> object
```

## SGDClassifier

```python
SGDClassifier(loss: str = 'hinge', penalty: str = 'l2', alpha: float = 0.0001, l1_ratio: float = 0.15, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 0.001, learning_rate: str = 'optimal', eta0: float = 0.0, power_t: float = 0.5, epsilon: float = 0.1, shuffle: bool = True, seed: int = 0, n_iter_no_change: int = 5, num_threads: int = 0) -> None
```

Stochastic gradient descent (scikit-learn's SGDClassifier updates): hinge, log_loss, modified_huber, squared_hinge, perceptron; one-vs-rest in parallel. Seeded: reproducible.

**Attributes**

| name | type | description |
|---|---|---|
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `object` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### SGDClassifier.decision_function

```python
decision_function(X: object) -> object
```

### SGDClassifier.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and integer class labels y; returns self.

### SGDClassifier.predict

```python
predict(X: object) -> object
```

### SGDClassifier.predict_proba

```python
predict_proba(X: object) -> object
```

### SGDClassifier.save

```python
save(path: str) -> None
```

### SGDClassifier.score

```python
score(X: object, y: object) -> float
```

Accuracy.

## SGDRegressor

```python
SGDRegressor(loss: str = 'squared_error', penalty: str = 'l2', alpha: float = 0.0001, l1_ratio: float = 0.15, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 0.001, learning_rate: str = 'invscaling', eta0: float = 0.01, power_t: float = 0.25, epsilon: float = 0.1, shuffle: bool = True, seed: int = 0, n_iter_no_change: int = 5) -> None
```

Stochastic gradient descent (scikit-learn's SGDRegressor updates). Seeded shuffling: reproducible.

**Attributes**

| name | type | description |
|---|---|---|
| `coef_` | `object` | Learned coefficients, one per feature (one row per class for multi-class models). |
| `intercept_` | `float` | Learned intercept (bias) term. |
| `n_iter_` | `int` | Number of iterations run by the solver. |

### SGDRegressor.fit

```python
fit(X: object, y: object) -> object
```

Fit to X (rows x features) and targets y; returns self.

### SGDRegressor.predict

```python
predict(X: object) -> object
```

### SGDRegressor.save

```python
save(path: str) -> None
```

Save the fitted model (fosvirta.ml.load(path) reads it back).

### SGDRegressor.score

```python
score(X: object, y: object) -> float
```

R^2 of the predictions.

## SearchCV

A fitted hyperparameter search (made by GridSearchCV, RandomizedSearchCV or HalvingSearchCV): fit(X, y), then best_params_, best_score_, best_estimator_, cv_results_; predict / predict_proba / score use the best estimator refit on all the data.

**Attributes**

| name | type | description |
|---|---|---|
| `best_estimator_` | `object` | The estimator refitted on all data with the best parameters. |
| `best_index_` | `int` | Index of the best candidate in cv_results_. |
| `best_params_` | `dict` | Parameters of the best candidate. |
| `best_score_` | `float` | Mean cross-validated score of the best candidate. |
| `cv_results_` | `dict` | Scores and parameters of every candidate, as a dict of arrays. |
| `n_candidates_` | `int` | Number of candidates evaluated in each round. |

### SearchCV.fit

```python
fit(X: object, y: object) -> fosvirta.ml.SearchCV
```

### SearchCV.predict

```python
predict(X: object) -> object
```

### SearchCV.predict_proba

```python
predict_proba(X: object) -> object
```

### SearchCV.score

```python
score(X: object, y: object) -> float
```

## StandardScaler

```python
StandardScaler(with_mean: bool = True, with_std: bool = True, num_threads: int = 0) -> None
```

(x - mean) / std (population std; constant features: 1).

**Attributes**

| name | type | description |
|---|---|---|
| `mean_` | `object` | Per-feature mean of the training data. |
| `scale_` | `object` | Per-feature scale applied to the data. |
| `var_` | `object` | Per-feature variance of the training data. |

### StandardScaler.fit

```python
fit(X: object) -> object
```

Fit (NaN ignored).

### StandardScaler.fit_transform

```python
fit_transform(X: object) -> object
```

### StandardScaler.inverse_transform

```python
inverse_transform(X: object) -> object
```

### StandardScaler.save

```python
save(path: str) -> None
```

### StandardScaler.transform

```python
transform(X: object) -> object
```

## TSNE

```python
TSNE(n_components: int = 2, perplexity: float = 30.0, early_exaggeration: float = 12.0, learning_rate: object = 'auto', max_iter: int = 1000, early_iter: int = 250, method: str = 'auto', angle: float = 0.5, init: str = 'pca', neighbors: str = 'auto', random_state: int = 0, num_threads: int = 0) -> None
```

t-SNE (van der Maaten & Hinton; Barnes-Hut for 1000+ rows): a 2-D or 3-D map that keeps local neighbourhoods. Deterministic: the same random_state gives the same map on any number of threads. neighbors: 'auto', 'exact' or 'approximate' (NN-descent, much faster for many rows in many dimensions).

**Attributes**

| name | type | description |
|---|---|---|
| `embedding_` | `object` | The embedding of the training rows, one row per training row. |
| `kl_divergence_` | `object` | Final Kullback-Leibler divergence of the t-SNE optimization. |
| `n_iter_` | `object` | Number of iterations run by the solver. |

### TSNE.fit

```python
fit(X: object) -> object
```

### TSNE.fit_transform

```python
fit_transform(X: object) -> object
```

The map of X (rows x n_components); float32 X is read in place.

## TargetEncoder

```python
TargetEncoder(smooth: object = 'auto', folds: int = 5, classes: bool = False, seed: int = 0, num_threads: int = 0) -> None
```

Categories as numbers: every category becomes the mean of the target in its rows, pulled towards the overall mean where rows are few. For columns with many categories (cities, codes, names). smooth: 'auto' (from the data) or how many rows the overall mean counts for. classes=True: y holds classes (one column per class, one in all for two).

**Attributes**

| name | type | description |
|---|---|---|
| `categories_` |  | The different values of each column. |
| `classes_` | `object` | The class labels seen during fit, in sorted order. |
| `encodings_` |  | Their numbers. |

### TargetEncoder.fit

```python
fit(X: object, y: object) -> object
```

X: one column, a 2-D array, a dict of columns, a fosvirta table or a data frame; numbers, texts or any values that can be keys. Missing values are a category of their own.

### TargetEncoder.fit_transform

```python
fit_transform(X: object, y: object) -> object
```

The training rows as numbers: use this one for training, not fit and then transform. Every row is encoded from the other folds, without its own target; otherwise a model learns to trust the leak.

### TargetEncoder.transform

```python
transform(X: object) -> object
```

New rows: rows x columns (x classes). A category never seen becomes the overall mean.

## TreeExplainer

```python
TreeExplainer(model: fosvirta.ml._TreeModel, background: object, num_threads: int = 0) -> None
```

Why did a tree model say that? How much each column pushed each prediction up or down: exact Shapley values (TreeSHAP). model: a fitted tree, forest, boosting or isolation forest; background: rows such as it was trained on (the training data, or some thousands of them), from which it takes what the model expects of a column that is not known.

**Attributes**

| name | type | description |
|---|---|---|
| `base` |  | What the model says on average over the background, before it knows any column. |

### TreeExplainer.values

```python
values(X: object, num_threads: int = 0) -> object
```

Rows x columns, in the units of the model's output: the value for a regressor, the log-odds for boosting with two classes. With several outputs (one per class: forests and boosting with three or more classes) rows x columns x classes. In every row they add up to the prediction minus base.

## Tuner

```python
Tuner(space: object, maximize: bool = False, first: int = 10, candidates: int = 24, good: float = 0.15, narrowest: float = 0.03, seed: int = 0) -> None
```

Finds good settings of anything that is slow to try, in few trials: it learns from the trials so far where good ones lie (tree-structured Parzen estimator).
space: a dict of names, each with ml.uniform, ml.loguniform, ml.randint or a list of values. Loop: params = tuner.ask(); tuner.tell(params, value). Several may be asked
before they are told; they keep apart. Lower is better, unless maximize. A trial that failed: value NaN. first: trials at random before it learns.

**Attributes**

| name | type | description |
|---|---|---|
| `best` |  | (params, value) of the best trial so far; None before the first. |
| `history` |  | All trials that were told: a list of (params, value). |

### Tuner.ask

```python
ask() -> dict
```

What to try next: a dict.

### Tuner.tell

```python
tell(params: object, value: float) -> None
```

What came out. The params may also come from elsewhere: an earlier search, a guess of yours.

## UMAP

```python
UMAP(n_neighbors: int = 15, n_components: int = 2, min_dist: float = 0.1, spread: float = 1.0, n_epochs: object | None = None, learning_rate: float = 1.0, negative_sample_rate: int = 5, repulsion_strength: float = 1.0, local_connectivity: float = 1.0, set_op_mix_ratio: float = 1.0, init: str = 'spectral', neighbors: str = 'auto', random_state: int = 0, num_threads: int = 0) -> None
```

UMAP (McInnes, Healy & Melville): a map that keeps local neighbourhoods and more of the global layout than t-SNE, and places new rows with transform(). Deterministic: the same random_state gives the same map on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `a` | `float` | First parameter of the distribution. |
| `b` | `float` | Second parameter of the distribution. |
| `embedding_` | `object` | The embedding of the training rows, one row per training row. |

### UMAP.fit

```python
fit(X: object) -> object
```

float32 X is read in place; X is referenced, not copied (do not change it before transform()).

### UMAP.fit_transform

```python
fit_transform(X: object) -> object
```

### UMAP.transform

```python
transform(X: object, n_epochs: object | None = None) -> object
```

New rows placed among the training rows' map (that map stays fixed).

## VectorIndex

```python
VectorIndex(metric: str = 'cosine', links: int = 32, effort: int = 96, seed: int = 0) -> None
```

The nearest of many vectors (embeddings of texts, pictures, products) without comparing with all of them.
metric: 'cosine', 'euclidean' or 'dot' (the largest dot product). links: per row; more finds more and takes more memory (6 bytes each).
effort: how many near rows are kept in mind while a row goes in; more finds more and takes longer to build.
The index is the same on any number of threads.

**Attributes**

| name | type | description |
|---|---|---|
| `columns` | `int` |  |

### VectorIndex.add

```python
add(X: object, threads: int = 0) -> object
```

Puts in more rows; they are numbered in the order they come. Returns the index.

### VectorIndex.load

```python
load(path: str) -> fosvirta.ml.VectorIndex
```

### VectorIndex.save

```python
save(path: str) -> None
```

### VectorIndex.search

```python
search(queries: object, count: int = 10, effort: int = 64, among: object | None = None, threads: int = 0) -> tuple
```

(scores, rows) of the `count` nearest rows for one vector or for each row of a table, the best first; row -1: there are no more.
scores: cosine or dot product (larger is nearer), or distance. effort: near rows kept in mind; more finds more and takes longer.
among: booleans, one per row of the index: search only among these.

## Winsorizer

```python
Winsorizer(lower_percentile: float = 0.05, upper_percentile: float = 0.95) -> None
```

Per-column percentile bounds (pandas quantile); values below / above are clipped.

**Attributes**

| name | type | description |
|---|---|---|
| `column_bounds` | `dict[str, tuple[float, float]]` | Lower and upper bound per column. |

### Winsorizer.fit

```python
fit(data: object, columns: object | None = None) -> fosvirta.ml.Winsorizer
```

### Winsorizer.fit_transform

```python
fit_transform(data: object, columns: object | None = None) -> object
```

### Winsorizer.save

```python
save(path: str) -> None
```

### Winsorizer.transform

```python
transform(data: object) -> object
```

## GridSearchCV

```python
GridSearchCV(estimator: object, param_grid: object, scoring: object | None = None, cv: object = 5, n_jobs: int = 1, refit: bool = True, seed: int = 0) -> fosvirta.ml.SearchCV
```

Every combination of param_grid (a dict of value lists, or a list of such dicts), scored by cross validation. estimator: a class or factory (e.g. fosvirta.ml.HistGradientBoostingClassifier, lambda \*\*p: Model(max_iter=300, \*\*p)) or a scikit-learn estimator (cloned with each setting). cv: folds (stratified for classifiers, shuffled with seed), a splitter or (train, test) pairs. n_jobs > 1: fits on several threads (-1: all cores; useful for estimators that release the GIL, like fosvirta's). scoring: None (estimator.score), 'accuracy', 'roc_auc', 'neg_log_loss', 'r2', 'neg_mean_squared_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_error' or callable(estimator, X, y); higher is better.

## HalvingSearchCV

```python
HalvingSearchCV(estimator: object, params: object, n_candidates: int = 0, resource: str = 'n_samples', factor: float = 3.0, min_resources: float = 0.0, max_resources: float = 0.0, scoring: object | None = None, cv: object = 5, n_jobs: int = 1, refit: bool = True, seed: int = 0) -> fosvirta.ml.SearchCV
```

Successive halving: try many settings cheaply, keep the best 1/factor, give them factor times more, until one round runs at the full budget. params: a grid (every combination) or distributions (n_candidates random settings, default 10 when n_candidates is 0 and params has distributions). resource: 'n_samples' (training rows per fold; max_resources defaults to all of them) or the name of an estimator parameter such as 'max_iter' (give max_resources). min_resources 0: chosen so the last round uses max_resources. cv_results_ has one row per (round, candidate) with 'iter' and 'n_resources'. scoring: None (estimator.score), 'accuracy', 'roc_auc', 'neg_log_loss', 'r2', 'neg_mean_squared_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_error' or callable(estimator, X, y); higher is better.

## RandomizedSearchCV

```python
RandomizedSearchCV(estimator: object, param_distributions: object, n_iter: int = 10, scoring: object | None = None, cv: object = 5, n_jobs: int = 1, refit: bool = True, seed: int = 0) -> fosvirta.ml.SearchCV
```

n_iter random settings: each parameter a list of values or a distribution (fosvirta.ml.uniform, loguniform, randint, or scipy.stats), drawn with seed. Otherwise as GridSearchCV. scoring: None (estimator.score), 'accuracy', 'roc_auc', 'neg_log_loss', 'r2', 'neg_mean_squared_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_error' or callable(estimator, X, y); higher is better.

## StratifiedKFold

```python
StratifiedKFold(n_splits: int = 5, shuffle: bool = False, seed: int = 0) -> object
```

k-fold splits keeping each fold's class mix (scikit-learn's allocation); split(X, y).

## accuracy_score

```python
accuracy_score(y_true: object, y_pred: object) -> float
```

Fraction of predictions equal to the true labels.

## classification_report

```python
classification_report(y_true: object, y_pred: object, digits: int = 2) -> str
```

A text report of precision, recall and F1 for each class.

## conformal_limit

```python
conformal_limit(scores: object, miss: float = 0.1, weights: object | None = None, test_weight: float = 1.0, groups: object | None = None) -> object
```

The size of error that a new row does not pass with probability 1 - miss, whatever the model: scores are its errors on rows it was not trained on, for example abs(y - prediction), or the error divided by a guess of its size; prediction -+ limit then holds the truth that often. groups (0, 1, ...): one limit per group, and the promise holds in each. weights: how likely each row is where the limit will be used, against where the scores were collected (test_weight: that of the new row). Infinite when there are too few scores for the promise.

## confusion_matrix

```python
confusion_matrix(y_true: object, y_pred: object, labels: object | None = None) -> object
```

Rows: true class, columns: predicted (labels sorted, or as given).

## cross_val_predict

```python
cross_val_predict(estimator: object, X: object, y: object, cv: object = 5, method: str = 'predict', seed: int = 0, n_jobs: int = 1) -> object
```

Out-of-fold predictions: each row predicted by a model that never saw it (for stacking, blending and honest validation). estimator: a class or factory (e.g. fosvirta.ml.HistGradientBoostingClassifier, or lambda: Model(max_iter=200)) or a scikit-learn estimator (cloned). cv: folds (stratified for classifiers, shuffled with seed), a splitter or (train, test) pairs. method: predict, predict_proba, predict_log_proba or decision_function. n_jobs > 1 fits folds on several threads (useful for estimators that release the GIL, like fosvirta's; -1: all cores).

## cross_val_score

```python
cross_val_score(estimator: object, X: object, y: object, cv: object = 5, scoring: object | None = None, seed: int = 0, n_jobs: int = 1) -> object
```

One score per fold (higher is better). scoring: None (estimator.score), 'accuracy', 'roc_auc', 'neg_log_loss', 'r2', 'neg_mean_squared_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_error' or callable(estimator, X, y).

## f1_score

```python
f1_score(y_true: object, y_pred: object, average: object | None = 'binary', pos_label: int = 1) -> object
```

F1 score: the harmonic mean of precision and recall.

## fbeta_score

```python
fbeta_score(y_true: object, y_pred: object, beta: float, average: object | None = 'binary', pos_label: int = 1) -> object
```

F-beta score: a weighted harmonic mean of precision and recall.

## knn_graph

```python
knn_graph(X: object, n_neighbors: int, method: str = 'auto', random_state: int = 0, num_threads: int = 0) -> tuple
```

(distances, indices) of every row's n_neighbors nearest other rows (Euclidean, ascending). method: 'auto' (exact up to 8000 rows or 16 features), 'exact' or 'approximate' (NN-descent).

## load

```python
load(path: str) -> object
```

Load a model saved with .save(path); returns an object of the right class.

## log_loss

```python
log_loss(y_true: object, y_pred: object, labels: object | None = None) -> float
```

Mean negative log-likelihood (probabilities clipped to [eps, 1 - eps]).

## loguniform

```python
loguniform(low: float, high: float) -> fosvirta.ml.Distribution
```

Floats whose logarithm is uniform over [log low, log high): for learning rates, regularization.

## mean_absolute_error

```python
mean_absolute_error(y_true: object, y_pred: object) -> float
```

Mean absolute difference between predictions and targets.

## mean_squared_error

```python
mean_squared_error(y_true: object, y_pred: object) -> float
```

Mean squared difference between predictions and targets.

## model_kind

```python
model_kind(path: str) -> str
```

The model type stored in a saved model file.

## permutation_importance

```python
permutation_importance(estimator: object, X: object, y: object, scoring: object | None = None, n_repeats: int = 5, seed: int = 0, n_jobs: int = 1) -> object
```

Permutation importance of every feature for a fitted model: the score on (X, y) minus the score with that feature's values shuffled, n_repeats times (higher = the model relies on it more; near 0 or below = not used). Use held-out data. Works with any model that has predict / predict_proba (fosvirta, scikit-learn, ...). scoring as in cross_val_score. Returns importances_mean, importances_std, importances (n_features, n_repeats), baseline_score (and feature_names for a DataFrame).

## power_lambda

```python
power_lambda(values: ndarray[dtype=float64, shape=(*), order='C', writable=False], method: str = 'yeo-johnson') -> float
```

Maximum-likelihood power-transform lambda (as sklearn PowerTransformer).

## precision_recall_fscore_support

```python
precision_recall_fscore_support(y_true: object, y_pred: object, beta: float = 1.0, average: object | None = None, pos_label: int = 1) -> object
```

Precision, recall, F-score and support for each class.

## precision_score

```python
precision_score(y_true: object, y_pred: object, average: object | None = 'binary', pos_label: int = 1) -> object
```

Precision: the fraction of predicted positives that are positive.

## quantile

```python
quantile(values: ndarray[dtype=float64, shape=(*), order='C', writable=False], q: float) -> float
```

pandas Series.quantile (linear interpolation; NaN ignored).

## r2_score

```python
r2_score(y_true: object, y_pred: object) -> float
```

Coefficient of determination: the share of the target's variance explained (1 is perfect).

## randint

```python
randint(low: int, high: int) -> fosvirta.ml.Distribution
```

Integers low, low + 1, ..., high - 1, equally likely.

## recall_score

```python
recall_score(y_true: object, y_pred: object, average: object | None = 'binary', pos_label: int = 1) -> object
```

Recall: the fraction of actual positives that are predicted positive.

## roc_auc_score

```python
roc_auc_score(y_true: object, y_score: object, average: str = 'macro') -> float
```

Area under the ROC curve: binary (scores of the larger label) or one-vs-rest (probabilities, one column per class).

## root_mean_squared_error

```python
root_mean_squared_error(y_true: object, y_pred: object) -> float
```

Square root of the mean squared error.

## search

```python
search(objective: object, space: object, method: str = 'random', n_iter: int = 20, budget: object | None = None, factor: float = 3.0, maximize: bool = True, seed: int = 0, n_jobs: int = 1) -> object
```

Hyperparameter search for anything you can score: objective(params) -> score (for method='halving': objective(params, budget), the budget being epochs, training steps, rows, ...). space: a dict of value lists (every combination for method='grid') or distributions (fosvirta.ml.uniform, loguniform, randint, scipy.stats; n_iter random settings). learn: n_iter settings, each chosen by what the ones before it gave (ml.Tuner). halving: budget=(min, max) or max; each round keeps the best 1/factor. maximize=False for losses. n_jobs > 1 runs objectives on several threads (-1: all cores; for objectives that release the GIL, like fosvirta training). Returns best_params, best_score and results (one dict per evaluation).

## silhouette_score

```python
silhouette_score(X: ndarray[dtype=float64, shape=(*, *), order='C', device='cpu', writable=False], labels: ndarray[dtype=int32, shape=(*), order='C', device='cpu', writable=False], sample_size: int = 0, seed: int = 0, num_threads: int = 0) -> float
```

Mean silhouette coefficient (labels: int32). sample_size > 0: of a seeded sample of rows.

## skewness

```python
skewness(values: ndarray[dtype=float64, shape=(*), order='C', writable=False]) -> float
```

scipy.stats.skew (bias=True) of the finite values.

## train_test_split

```python
train_test_split(*arrays, test_size: object | None = None, train_size: object | None = None, seed: int = 0, shuffle: bool = True, stratify: object | None = None) -> list
```

Split arrays (numpy, lists, pandas) into train and test parts: [a_train, a_test, b_train, b_test, ...]. Seeded.

## trustworthiness

```python
trustworthiness(X: object, X_embedded: object, n_neighbors: int = 5, num_threads: int = 0) -> float
```

How well an embedding keeps local neighbourhoods, in [0, 1] (as scikit-learn's trustworthiness; exact, O(rows^2)).

## uniform

```python
uniform(low: float, high: float) -> fosvirta.ml.Distribution
```

Floats spread evenly over [low, high).
