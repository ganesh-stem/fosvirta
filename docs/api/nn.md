# fosvirta.nn

Neural networks: `Sequential` models, layers, optimizers and learning-rate schedules.

```python
from fosvirta import nn
```

| name | summary |
|---|---|
| [`Layer`](#layer) | A layer configuration (made by Dense, LSTM, ...). |
| [`Optimizer`](#optimizer) | An optimizer configuration (made by SGD, Adam, ...). |
| [`Schedule`](#schedule) | A learning-rate schedule (per epoch). |
| [`Sequential`](#sequential) | A stack of layers. |
| [`Activation`](#activation) | An activation as its own layer (alpha: leaky_relu slope, elu alpha). |
| [`AdaBelief`](#adabelief) | AdaBelief (steps scaled by the belief in the gradient). |
| [`Adadelta`](#adadelta) | Adadelta. |
| [`Adagrad`](#adagrad) | Adagrad. |
| [`Adam`](#adam) | Adam (amsgrad: the AMSGrad variant; weight_decay: L2). |
| [`AdamW`](#adamw) | Adam with decoupled weight decay. |
| [`Adamax`](#adamax) | Adamax (Adam with the infinity norm). |
| [`AvgPool2D`](#avgpool2d) | Mean over pool_size x pool_size windows (strides 0 = pool_size). |
| [`BatchNorm`](#batchnorm) | Batch normalization of every feature (PyTorch's momentum convention for the running statistics). |
| [`ConstantLR`](#constantlr) | Keeps the learning rate constant (the default schedule). |
| [`Conv2D`](#conv2d) | 2-D convolution over images (samples, height, width, channels); padding 'valid' or 'same'. |
| [`CosineLR`](#cosinelr) | Cosine annealing to eta_min over t_max epochs (0: the whole run). |
| [`Dense`](#dense) | Fully connected layer (applied to every step of a sequence). |
| [`Dropout`](#dropout) | Zeroes a fraction `rate` of the values while training (scaling the rest by 1/(1-rate)). |
| [`ExponentialLR`](#exponentiallr) | lr \* gamma every epoch. |
| [`Flatten`](#flatten) | Flattens a sequence (steps x features) or an image into one vector. |
| [`GRU`](#gru) | Gated recurrent unit over a sequence (PyTorch's formulation: gates r, z, n; reset applied after the recurrent kernel). |
| [`GlobalAvgPool`](#globalavgpool) | Mean over every position (image pixels or sequence steps): one value per channel. |
| [`LAMB`](#lamb) | LAMB (Adam with a per-tensor trust ratio; for large batches). |
| [`LSTM`](#lstm) | Long short-term memory over a sequence (gates i, f, g, o; orthogonal recurrent kernel; forget bias 1). |
| [`LayerNorm`](#layernorm) | Normalization over the features of every sample (and step). |
| [`Lion`](#lion) | Lion (sign of an interpolated momentum; decoupled weight decay). |
| [`MaxPool2D`](#maxpool2d) | Maximum over pool_size x pool_size windows (strides 0 = pool_size). |
| [`NAdam`](#nadam) | Adam with Nesterov momentum (PyTorch's NAdam). |
| [`NoisyDense`](#noisydense) | Dense layer with learned weight noise (Fortunato et al., ICLR 2018): a fresh factorised Gaussian draw at every training forward pass (shared by the batch),... |
| [`RAdam`](#radam) | Rectified Adam (variance rectification in the first steps). |
| [`RMSNorm`](#rmsnorm) | Every sample over the root mean square of its features, times a learned gain (Zhang and Sennrich, NeurIPS 2019). |
| [`RMSprop`](#rmsprop) | RMSprop (momentum, centered). |
| [`ReduceLROnPlateau`](#reducelronplateau) | lr \* factor after `patience` epochs without a better (validation) loss. |
| [`Residual`](#residual) | x + f(x), with f the layers given: a way around them, so that deep networks learn (He et al., CVPR 2016). |
| [`SGD`](#sgd) | Stochastic gradient descent (momentum, Nesterov). |
| [`Scale`](#scale) | A learned factor for every feature, `start` at first. |
| [`StepLR`](#steplr) | lr \* gamma every step_size epochs. |
| [`UnitNorm`](#unitnorm) | The features of every sample scaled to length 1. |
| [`load`](#load) | Load a saved Sequential model. |
| [`optimizer_state_size`](#optimizer_state_size) | Floats of optimizer state for n parameters. |
| [`optimizer_step`](#optimizer_step) | One update of params (in place) by the optimizer; state (in place) must be zeros at t=1 and have the optimizer's size (for tests and custom loops). |

## Layer

A layer configuration (made by Dense, LSTM, ...).

**Attributes**

| name | type | description |
|---|---|---|
| `activation` | `str` | Name of the activation function. |
| `kernel_size` | `int` | Height and width of the convolution kernel. |
| `padding` | `str` | "valid" (no padding) or "same" (output the size of the input). |
| `rate` | `float` | Fraction of inputs set to zero during training. |
| `return_sequences` | `bool` | Whether the layer returns every step or only the last. |
| `strides` | `int` | Step of the kernel in each direction. |
| `type` | `str` | The kind of object. |
| `units` | `int` | Number of output units. |

## Optimizer

An optimizer configuration (made by SGD, Adam, ...). Every field can be changed, e.g. opt.decay_bias = False (weight decay on the weight matrices only, not on biases and normalization).

**Attributes**

| name | type | description |
|---|---|---|
| `alpha` | `float` | Smoothing or penalty parameter. |
| `amsgrad` | `bool` | Whether the AMSGrad variant is used. |
| `beta1` | `float` | Decay rate of the first-moment estimates. |
| `beta2` | `float` | Decay rate of the second-moment estimates. |
| `centered` | `bool` | Whether gradients are centred by their running mean. |
| `clipnorm` | `float` | Gradients are scaled so their norm is at most this (0 = off). |
| `clipvalue` | `float` | Gradients are clipped to ±this value (0 = off). |
| `dampening` | `float` | Dampening applied to the momentum. |
| `decay_bias` | `bool` | Whether weight decay also applies to biases. |
| `eps` | `float` | Small constant added for numerical stability. |
| `initial_accumulator` | `float` | Starting value of the squared-gradient accumulator. |
| `lr` | `float` | Learning rate. |
| `lr_decay` | `float` | Learning-rate decay per step. |
| `momentum` | `float` | Momentum factor. |
| `momentum_decay` | `float` | Momentum decay (NAdam). |
| `name` | `str` | Name of this object. |
| `nesterov` | `bool` | Whether Nesterov momentum is used. |
| `rho` | `float` | Decay rate of the squared-gradient average. |
| `weight_decay` | `float` | Weight decay (L2 penalty applied by the optimizer). |

## Schedule

A learning-rate schedule (per epoch).

**Attributes**

| name | type | description |
|---|---|---|
| `name` | `str` | Name of this object. |

## Sequential

```python
Sequential(layers: Sequence[fosvirta.nn.Layer], input_shape: object | None = None, seed: int = 0, num_threads: int = 0, device: str = 'cpu') -> None
```

A stack of layers. compile(optimizer, loss) then fit(X, y). X: (samples, features) or (samples, steps, features). Losses: mse, mae, huber, bce (from logits, 0/1 targets), cross_entropy (from logits, integer labels).

**Attributes**

| name | type | description |
|---|---|---|
| `device` |  | Where fit() trains: 'cpu' or 'gpu' (dense / activation / dropout / flatten layers, sgd / adam / adamw). |
| `input_shape` | `list[int]` | Shape of one input row. |
| `layers` | `list[fosvirta.nn.Layer]` | The model's layers, in order. |
| `loss` | `str` | Name of the loss function. |
| `output_shape` | `list[int]` | Shape of one output row. |
| `parameter_count` | `int` | Number of trainable parameters. |

### Sequential.add

```python
add(layer: fosvirta.nn.Layer) -> None
```

### Sequential.backward

```python
backward(grad_output: object) -> object
```

Backward pass from dLoss/dOutput; accumulates parameter gradients, returns dLoss/dInput.

### Sequential.build

```python
build(input_shape: Sequence[int]) -> None
```

### Sequential.compile

```python
compile(optimizer: object = 'adam', loss: str = 'mse') -> None
```

### Sequential.evaluate

```python
evaluate(X: object, y: object) -> dict
```

### Sequential.export_cpp

```python
export_cpp(path: str, namespace: str = 'fosvirta_model', weights: str = 'float32') -> str
```

One self-contained header file (no heap, no exceptions, no standard library): #include it and call &lt;namespace>::predict(input, output). For microcontrollers, game engines or any native program. weights='int8' stores the weight matrices in a quarter of the space (one scale per output). Returns the path written.

### Sequential.export_onnx

```python
export_onnx(path: str, weights: str = 'float32') -> str
```

An ONNX file (opset 17; input 'x' (batch, \*input_shape), output 'y') for ONNX Runtime on Android, iOS, Windows, Linux and the web. weights: 'float32', 'float16' (half the size) or 'int8' (a quarter: one scale per output channel); the arithmetic stays float32. Returns the path.

### Sequential.export_web

```python
export_web(path: str) -> list
```

For the browser: path 'model.json' writes the weights and fosvirta-web.js next to them (fosvirta.fromJSON(json).predict(x)); 'model.js' writes one script (fosvirta.model). Returns the paths written.

### Sequential.fit

```python
fit(X: object, y: object, epochs: int = 10, batch_size: object | None = 32, accumulate_steps: int = 1, validation_split: float = 0.0, validation_data: object | None = None, shuffle: bool = True, early_stopping: object | None = None, min_delta: float = 0.0, restore_best_weights: bool = True, schedule: object | None = None, verbose: int = 1) -> dict
```

Train; returns the history (loss, val_loss, accuracy, val_accuracy, lr per epoch). batch_size: 1 = stochastic gradient descent, None = full batch, else mini-batches. accumulate_steps: one optimizer step per that many mini-batches (gradient accumulation). early_stopping: the patience in epochs on the validation loss (the training loss without validation data). verbose: 0 prints nothing, 1 (the default) one line per epoch with the time, loss, val_loss, accuracy, val_accuracy and lr, k > 1 every k-th epoch (and the first and last).

### Sequential.fit_table

```python
fit_table(table: fosvirta.Table, features: Sequence[str], target: object, epochs: int = 10, batch_size: object | None = 32, chunk_rows: int = 65536, prefetch: bool = True, fill_nulls: object | None = None, validation_data: object | None = None, shuffle: bool = True, early_stopping: object | None = None, min_delta: float = 0.0, restore_best_weights: bool = True, schedule: object | None = None, verbose: int = 1) -> dict
```

Train on a Table that may be larger than memory (columns spilled to disk with set_memory_limit): the table is read in blocks of about chunk_rows rows, the next block on a second thread while this one trains (prefetch). features: numeric column names (one sample = these columns); target: the class column (cross_entropy, integers) or the target column(s). The record batches are visited in a new random order each epoch and the rows of a block are shuffled. fill_nulls: what a null in a feature column becomes: a number, or 'mean' (the column's mean); the default raises. validation_data: a Table with the same columns. Same history as fit(). No accumulate_steps, CPU only.

### Sequential.forward

```python
forward(X: object, training: bool = True) -> object
```

Forward pass, keeping the activations for backward().

### Sequential.get_weights

```python
get_weights() -> object
```

All weights (parameters and running statistics) as one flat array.

### Sequential.predict

```python
predict(X: object) -> object
```

The network's outputs (logits for the classification losses).

### Sequential.predict_classes

```python
predict_classes(X: object) -> object
```

Class labels: argmax (cross_entropy) or output > 0 (bce).

### Sequential.predict_proba

```python
predict_proba(X: object) -> object
```

Probabilities: softmax (cross_entropy) or sigmoid (bce) of the outputs.

### Sequential.save

```python
save(path: str) -> None
```

### Sequential.set_weights

```python
set_weights(weights: ndarray[dtype=float32, order='C', device='cpu', writable=False]) -> None
```

### Sequential.step

```python
step() -> None
```

One optimizer step with the accumulated gradients (then clears them).

### Sequential.summary

```python
summary() -> str
```

### Sequential.to_cpp

```python
to_cpp(namespace: str = 'fosvirta_model', weights: str = 'float32') -> str
```

The header of export_cpp, as a string.

### Sequential.to_onnx

```python
to_onnx(weights: str = 'float32') -> bytes
```

The .onnx file of export_onnx, as bytes.

### Sequential.to_web_json

```python
to_web_json() -> str
```

The JSON of export_web, as a string.

### Sequential.zero_grad

```python
zero_grad() -> None
```

## Activation

```python
Activation(activation: str, alpha: object | None = None) -> fosvirta.nn.Layer
```

An activation as its own layer (alpha: leaky_relu slope, elu alpha).

## AdaBelief

```python
AdaBelief(lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-16, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

AdaBelief (steps scaled by the belief in the gradient).

## Adadelta

```python
Adadelta(lr: float = 1.0, rho: float = 0.9, eps: float = 1e-06, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adadelta.

## Adagrad

```python
Adagrad(lr: float = 0.01, lr_decay: float = 0.0, weight_decay: float = 0.0, initial_accumulator_value: float = 0.0, eps: float = 1e-10, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adagrad.

## Adam

```python
Adam(lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.0, amsgrad: bool = False, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adam (amsgrad: the AMSGrad variant; weight_decay: L2).

## AdamW

```python
AdamW(lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.01, amsgrad: bool = False, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adam with decoupled weight decay.

## Adamax

```python
Adamax(lr: float = 0.002, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adamax (Adam with the infinity norm).

## AvgPool2D

```python
AvgPool2D(pool_size: int = 2, strides: int = 0, padding: str = 'valid') -> fosvirta.nn.Layer
```

Mean over pool_size x pool_size windows (strides 0 = pool_size).

## BatchNorm

```python
BatchNorm(momentum: float = 0.1, epsilon: float = 1e-05) -> fosvirta.nn.Layer
```

Batch normalization of every feature (PyTorch's momentum convention for the running statistics).

## ConstantLR

```python
ConstantLR(warmup_epochs: int = 0) -> fosvirta.nn.Schedule
```

Keeps the learning rate constant (the default schedule).

## Conv2D

```python
Conv2D(filters: int, kernel_size: object, strides: int = 1, padding: str = 'valid', activation: str = 'linear', use_bias: bool = True, kernel_initializer: str = 'he_uniform', kernel_l1: float = 0.0, kernel_l2: float = 0.0) -> fosvirta.nn.Layer
```

2-D convolution over images (samples, height, width, channels); padding 'valid' or 'same'.

## CosineLR

```python
CosineLR(t_max: int = 0, eta_min: float = 0.0, warmup_epochs: int = 0) -> fosvirta.nn.Schedule
```

Cosine annealing to eta_min over t_max epochs (0: the whole run).

## Dense

```python
Dense(units: int, activation: str = 'linear', use_bias: bool = True, kernel_initializer: str = 'glorot_uniform', kernel_l1: float = 0.0, kernel_l2: float = 0.0) -> fosvirta.nn.Layer
```

Fully connected layer (applied to every step of a sequence). activation: linear, relu, leaky_relu, elu, selu, gelu, tanh, sigmoid, softplus, softsign, silu (swish), mish. kernel_initializer: glorot_uniform, glorot_normal, he_uniform, he_normal, lecun_normal, torch. kernel_l1 / kernel_l2: penalties on the weights (Keras' kernel_regularizer).

## Dropout

```python
Dropout(rate: float) -> fosvirta.nn.Layer
```

Zeroes a fraction `rate` of the values while training (scaling the rest by 1/(1-rate)).

## ExponentialLR

```python
ExponentialLR(gamma: float, warmup_epochs: int = 0) -> fosvirta.nn.Schedule
```

lr \* gamma every epoch.

## Flatten

```python
Flatten() -> fosvirta.nn.Layer
```

Flattens a sequence (steps x features) or an image into one vector.

## GRU

```python
GRU(units: int, return_sequences: bool = False, kernel_initializer: str = 'glorot_uniform', kernel_l1: float = 0.0, kernel_l2: float = 0.0) -> fosvirta.nn.Layer
```

Gated recurrent unit over a sequence (PyTorch's formulation: gates r, z, n; reset applied after the recurrent kernel).

## GlobalAvgPool

```python
GlobalAvgPool() -> fosvirta.nn.Layer
```

Mean over every position (image pixels or sequence steps): one value per channel.

## LAMB

```python
LAMB(lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-06, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

LAMB (Adam with a per-tensor trust ratio; for large batches).

## LSTM

```python
LSTM(units: int, return_sequences: bool = False, kernel_initializer: str = 'glorot_uniform', kernel_l1: float = 0.0, kernel_l2: float = 0.0) -> fosvirta.nn.Layer
```

Long short-term memory over a sequence (gates i, f, g, o; orthogonal recurrent kernel; forget bias 1). return_sequences: the output of every step, else of the last one.

## LayerNorm

```python
LayerNorm(epsilon: float = 1e-05) -> fosvirta.nn.Layer
```

Normalization over the features of every sample (and step).

## Lion

```python
Lion(lr: float = 0.0001, betas: tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Lion (sign of an interpolated momentum; decoupled weight decay).

## MaxPool2D

```python
MaxPool2D(pool_size: int = 2, strides: int = 0, padding: str = 'valid') -> fosvirta.nn.Layer
```

Maximum over pool_size x pool_size windows (strides 0 = pool_size).

## NAdam

```python
NAdam(lr: float = 0.002, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.0, momentum_decay: float = 0.004, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Adam with Nesterov momentum (PyTorch's NAdam).

## NoisyDense

```python
NoisyDense(units: int, activation: str = 'linear', sigma0: float = 0.5) -> fosvirta.nn.Layer
```

Dense layer with learned weight noise (Fortunato et al., ICLR 2018): a fresh factorised Gaussian draw at every training forward pass (shared by the batch), the mean network otherwise; the noise scales are learned, so the network sets how much to explore. sigma0: the initial scale (sigma = sigma0 / sqrt(inputs)). For agents see the noisy_nets option.

## RAdam

```python
RAdam(lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Rectified Adam (variance rectification in the first steps).

## RMSNorm

```python
RMSNorm(epsilon: float = 1e-05) -> fosvirta.nn.Layer
```

Every sample over the root mean square of its features, times a learned gain (Zhang and Sennrich, NeurIPS 2019).

## RMSprop

```python
RMSprop(lr: float = 0.01, alpha: float = 0.99, eps: float = 1e-08, weight_decay: float = 0.0, momentum: float = 0.0, centered: bool = False, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

RMSprop (momentum, centered).

## ReduceLROnPlateau

```python
ReduceLROnPlateau(factor: float = 0.1, patience: int = 10) -> fosvirta.nn.Schedule
```

lr \* factor after `patience` epochs without a better (validation) loss.

## Residual

```python
Residual(layers: Sequence[fosvirta.nn.Layer], blend: object | None = None, blend_size: object | None = None) -> fosvirta.nn.Layer
```

x + f(x), with f the layers given: a way around them, so that deep networks learn (He et al., CVPR 2016). They must give as many features as they get. Residual([LayerNorm(), Dense(256, 'relu'), Dense(64)]) after Dense(64). blend=0.5: (1 - a) x + a f(x) with a learned a for every feature, 0.5 at first (blend_size: as size of Scale). May hold other residuals.

## SGD

```python
SGD(lr: float = 0.01, momentum: float = 0.0, dampening: float = 0.0, nesterov: bool = False, weight_decay: float = 0.0, clipnorm: object | None = None, clipvalue: object | None = None) -> fosvirta.nn.Optimizer
```

Stochastic gradient descent (momentum, Nesterov).

## Scale

```python
Scale(start: float = 1.0, size: object | None = None) -> fosvirta.nn.Layer
```

A learned factor for every feature, `start` at first. size: how large the learned numbers themselves are kept (None: as start). Adam moves each number by about the learning rate, so smaller ones learn faster.

## StepLR

```python
StepLR(step_size: int, gamma: float = 0.1, warmup_epochs: int = 0) -> fosvirta.nn.Schedule
```

lr \* gamma every step_size epochs.

## UnitNorm

```python
UnitNorm(shift: float = 0.0) -> fosvirta.nn.Layer
```

The features of every sample scaled to length 1. shift > 0: this constant is added as one more feature before, so that the length of the input is not lost.

## load

```python
load(path: str) -> object
```

Load a saved Sequential model.

## optimizer_state_size

```python
optimizer_state_size(optimizer: fosvirta.nn.Optimizer, n: int) -> int
```

Floats of optimizer state for n parameters.

## optimizer_step

```python
optimizer_step(optimizer: fosvirta.nn.Optimizer, params: ndarray[dtype=float32, order='C', device='cpu'], grads: ndarray[dtype=float32, order='C', device='cpu', writable=False], state: ndarray[dtype=float32, order='C', device='cpu'], t: int) -> None
```

One update of params (in place) by the optimizer; state (in place) must be zeros at t=1 and have the optimizer's size (for tests and custom loops).
