# Neural networks

`fosvirta.nn` builds Keras-style models. You list the layers in a `Sequential` model, `compile` it with an optimizer
and a loss, and `fit` it. The same `seed` gives the same trained model on any number of threads.

```python
import numpy as np
import fosvirta as fv
nn = fv.nn

rng = np.random.default_rng(0)
X = rng.normal(size=(5000, 10)).astype(np.float32)
y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2]).astype(np.float32)[:, None]

model = nn.Sequential([nn.Dense(64, "relu"), nn.Dense(64, "relu"), nn.Dense(1)], input_shape=[10], seed=0)
model.compile(nn.Adam(lr=1e-3), "mse")
history = model.fit(X, y, epochs=20, batch_size=64, validation_split=0.1)
print(model.summary())
print("final validation loss:", round(history["val_loss"][-1], 4))
```

## Layers

| Layer | Input | Notes |
|---|---|---|
| `Dense(units, activation)` | features, or each step of a sequence | `kernel_l1`, `kernel_l2` penalties; `kernel_initializer` |
| `Activation(name)` | any | an activation on its own |
| `Dropout(rate)` | any | active only during training |
| `BatchNorm()`, `LayerNorm()`, `RMSNorm()` | any | `RMSNorm` only sets the size of each sample, not its mean |
| `Residual(layers, blend)` | any | `x + f(x)`, see [deep networks](#deep-networks) |
| `Scale(start)`, `UnitNorm(shift)` | any | a learned factor for every feature; every sample scaled to length 1 |
| `Conv2D(filters, kernel_size, strides, padding)` | images `(height, width, channels)` | `padding` is `"valid"` or `"same"` |
| `MaxPool2D(pool_size)`, `AvgPool2D(pool_size)` | images | |
| `GlobalAvgPool()` | images | averages each channel over the image |
| `Flatten()` | any | |
| `LSTM(units, return_sequences)`, `GRU(units, return_sequences)` | sequences `(steps, features)` | the last step, or every step |

**Activations:** `linear`, `relu`, `leaky_relu`, `elu`, `selu`, `gelu`, `tanh`, `sigmoid`, `softplus`, `softsign`,
`silu` (swish), `mish`.

**Losses:** `mse`, `mae`, `huber`, `bce` (binary, from logits, targets 0/1) and `cross_entropy` (from logits, integer
class labels). The last layer gives raw scores (logits); `predict_proba` applies the softmax or sigmoid for you.

## Classification

```python
labels = (X[:, 0] + X[:, 1] > 0).astype(np.int64) + (X[:, 2] > 1)        # 3 classes: 0, 1, 2
clf = nn.Sequential([nn.Dense(64, "relu"), nn.Dropout(0.1), nn.Dense(3)], input_shape=[10], seed=0)
clf.compile("adam", "cross_entropy")
clf.fit(X[:4000], labels[:4000], epochs=15, batch_size=64)
print("accuracy:", (clf.predict_classes(X[4000:]) == labels[4000:]).mean())
print(clf.predict_proba(X[:2]).round(3))
```

## Deep networks

A stack of 100 layers learns nothing, because hardly any of the slope reaches the first ones; with 60 it is a matter of luck (11 of 16 starts failed). `Residual` gives every block a way around it, `x + f(x)`, and depth stops being a problem.

```python
X4 = rng.uniform(-1, 1, (4000, 4)).astype(np.float32)
y4 = (np.sin(3 * X4[:, 0]) * X4[:, 1] + X4[:, 2] ** 2)[:, None].astype(np.float32)

def network(residual):
    layers = [nn.Dense(32)]
    for _ in range(50):
        if residual:
            layers.append(nn.Residual([nn.LayerNorm(), nn.Dense(32, "relu"), nn.Dense(32)]))
        else:
            layers += [nn.Dense(32, "relu"), nn.Dense(32, "relu")]
    model = nn.Sequential(layers + [nn.Dense(1)], input_shape=[4], seed=0)
    model.compile(nn.Adam(lr=1e-3), "mse")
    model.fit(X4[:3500], y4[:3500], epochs=8, batch_size=64)
    return ((model.predict(X4[3500:]) - y4[3500:]) ** 2).mean() / y4[3500:].var()

print("not explained: with residuals", round(float(network(True)), 2), " without", round(float(network(False)), 2))      # 1 is no better than guessing the mean
```

What the layers inside give must have the same shape as what comes in, because the two are added. They may be anything: convolutions with `padding="same"`, `LSTM(return_sequences=True)`, or more residuals.
`Residual(layers, blend=0.5)` mixes instead of adding, `(1 - a) x + a f(x)`, and learns `a` for every feature. Networks with these layers run on a graphics card and can be saved and exported like all others.

## Images

```python
images = rng.normal(size=(512, 16, 16, 1)).astype(np.float32)
image_labels = (images[:, :8].mean((1, 2, 3)) > images[:, 8:].mean((1, 2, 3))).astype(np.int64)
cnn = nn.Sequential([
    nn.Conv2D(8, 3, padding="same", activation="relu"), nn.MaxPool2D(2),
    nn.Conv2D(16, 3, padding="same", activation="relu"), nn.GlobalAvgPool(),
    nn.Dense(2),
], input_shape=[16, 16, 1], seed=0)
cnn.compile("adam", "cross_entropy")
cnn.fit(images, image_labels, epochs=3, batch_size=32)
print(cnn.predict(images[:2]).shape)
```

## Sequences

```python
seqs = rng.normal(size=(2000, 20, 3)).astype(np.float32)          # (samples, steps, features)
target = seqs[:, -3:, 0].sum(1, keepdims=True)
rnn = nn.Sequential([nn.LSTM(32), nn.Dense(1)], input_shape=[20, 3], seed=0)
rnn.compile(nn.Adam(lr=3e-3), "mse")
rnn.fit(seqs, target, epochs=20, batch_size=64)
print(rnn.predict(seqs[:3]).ravel().round(2), target[:3].ravel().round(2))
```

`return_sequences=True` returns every step, for stacking recurrent layers or predicting a value per step.

## Optimizers

`SGD`, `Adam`, `AdamW`, `Adamax`, `NAdam`, `RAdam`, `RMSprop`, `Adagrad`, `Adadelta`, `Lion`, `LAMB` and `AdaBelief`,
with the options of their usual definitions (`momentum`, `nesterov`, `betas`, `weight_decay`, `amsgrad`, ...). All
take `clipnorm` and `clipvalue`. A name such as `"adam"` uses the defaults.

## Training options

`fit(X, y, epochs, batch_size, ...)`:

| Option | Meaning |
|---|---|
| `batch_size` | mini-batch size; `1` for stochastic gradient descent, `None` for the full batch |
| `accumulate_steps` | one optimizer step per this many mini-batches (larger effective batches) |
| `validation_split` / `validation_data` | data to measure `val_loss` (and `val_accuracy`) on each epoch |
| `early_stopping` | stop after this many epochs without improvement of the validation loss |
| `restore_best_weights` | with early stopping, end with the best weights (default `True`) |
| `schedule` | a learning-rate schedule |
| `shuffle` | shuffle the rows every epoch (default `True`) |
| `verbose` | `1` (the default) prints a line per epoch, `0` nothing, `k > 1` every k-th epoch (and the first and last) |

While it trains, `fit` prints one line per epoch, as Keras does: the epoch, its time, the loss, the validation loss, the accuracy of a classifier
and the learning rate, and marks an epoch that is the best so far on the validation loss (or on the loss without validation data).
With `early_stopping` it ends with the epoch it stopped at and the epoch whose weights it kept:

```
Epoch  1/100 - 0.01s - loss: 7.241 - val_loss: 7.444 - lr: 0.001
Epoch  2/100 - 0.01s - loss: 5.118 - val_loss: 5.230 - lr: 0.001 (best so far)
...
Early stopping after epoch 37: the weights of epoch 31 were kept
```

`fit` returns the history: a dict of per-epoch lists (`loss`, `val_loss`, `accuracy`, `val_accuracy`, `lr`).

**Schedules:** `StepLR(step_size, gamma)`, `ExponentialLR(gamma)`, `CosineLR(t_max, eta_min)`,
`ReduceLROnPlateau(factor, patience)` and `ConstantLR()`. All but `ReduceLROnPlateau` take `warmup_epochs`, a linear
warm-up from a small learning rate.

```python
model = nn.Sequential([nn.Dense(64, "relu"), nn.Dense(1)], input_shape=[10], seed=1)
model.compile(nn.AdamW(lr=3e-3, weight_decay=1e-4), "huber")
h = model.fit(X, y, epochs=100, validation_split=0.2, early_stopping=5, schedule=nn.CosineLR(100, warmup_epochs=3))
print(f"stopped after {len(h['loss'])} epochs; learning rate went from {h['lr'][0]:.2e} to {h['lr'][-1]:.2e}")
```

## Training on a table larger than memory

`fit` takes the whole training set as one array. For millions of rows and hundreds of columns that array (and the table
it was made from) may not fit in RAM. `fit_table` trains straight from a `Table`: it reads the rows in blocks, so only a
block is in memory while the table's columns can sit in spill files (see [Memory limit and spilling](memory.md)).

```python
import os, tempfile
import numpy as np
import fosvirta as fv
from fosvirta import nn

big_rng = np.random.default_rng(0)
rows = 100_000
x = big_rng.normal(size=(rows, 8))
data = {f"x{i}": x[:, i] for i in range(8)}
data["y"] = x @ np.arange(1, 9) + big_rng.normal(0, 0.1, rows)
path = os.path.join(tempfile.mkdtemp(), "train.parquet")
fv.write_parquet(fv.from_dict(data), path, row_group_rows=20_000)

fv.set_memory_limit("64MB")                       # the table may be bigger than this: the rest goes to disk
table = fv.read_parquet(path)
features = [f"x{i}" for i in range(8)]

big_net = nn.Sequential([nn.Dense(32, "relu"), nn.Dense(1)], input_shape=(8,), seed=0)
big_net.compile(nn.Adam(lr=0.01), "mse")
history = big_net.fit_table(table, features, "y", epochs=5, batch_size=128, chunk_rows=40_000, verbose=0)
print(history["loss"][0], history["loss"][-1])
fv.set_memory_limit(None)
```

`features` are numeric column names (one sample is these columns), `target` the target column (for `cross_entropy`, a
column of class numbers). Each epoch visits the table's record batches in a new random order, reads about `chunk_rows`
rows at a time (the next block on a second thread while this one trains, `prefetch=True`) and shuffles the rows of each
block, so the shuffling is by blocks: a record batch is never split between blocks. Nulls in a feature column raise an
error unless `fill_nulls` says what to use: a number, or `"mean"` (the column's mean); a null target always raises.
`validation_data` takes a second table. The other options are those of `fit`, except `accumulate_steps`,
`validation_split` (pass `validation_data`) and the GPU. `fit_table` gives the same history on a table in RAM and one on
disk.

Measured on a 2,962,079 row, 145 column table (3.6 GB as 64-bit columns), a 256-row batch and a 16-thread laptop,
with a limit of 512 MB:

| Network | `fit` on one float32 array | `fit_table`, table in RAM | `fit_table`, table on disk |
|---|---|---|---|
| 145-64-1, seconds per epoch | 2.3 | 2.6 | 2.8 |
| 145-64-1, peak memory | 5.2 GB (and 9 s to build the array) | 3.6 GB | 1.0 GB |
| 145-512-512-1, seconds per epoch | 44-78 | 56-78 | 44-96 |

The large network is limited by computing, not reading: its times vary by 2x from run to run on a laptop, with no
pattern between the three ways of holding the data.

## Evaluating, saving, exporting

```python
print(model.evaluate(X, y))                           # {'loss': ...}
model.save("net.fvnn")
same = nn.load("net.fvnn")
print(np.array_equal(same.predict(X[:5]), model.predict(X[:5])))
```

Trained models export to ONNX, to a self-contained header file and to the browser: see
[Deploying models](deploy.md). They also train on an NVIDIA GPU: see [GPU](gpu.md).

## Lower-level use

`forward`, `backward`, `zero_grad` and `step` run one training step at a time, for custom losses or training loops.
`get_weights` / `set_weights` read and write all parameters as one float32 array.

Next: [GPU](gpu.md).
