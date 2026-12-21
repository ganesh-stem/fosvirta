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
| `BatchNorm()`, `LayerNorm()` | any | |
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
