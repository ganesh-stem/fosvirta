# Deploying models

Trained neural networks and reinforcement-learning agents export to formats that run without Python or fosvirta:

| Format | Runs in | Weights |
|---|---|---|
| **ONNX** | ONNX Runtime: Android, iOS, Windows, Linux, macOS, the web, and many other runtimes | float32, float16 (half the size), int8 (about a quarter) |
| **Header file** | any native program, microcontrollers, game engines: one file, no dependencies, no heap | float32, int8 |
| **Web** | the browser, with a small JavaScript runtime | the trained weights |

## ONNX

```python
import os
import numpy as np
import fosvirta as fv
nn = fv.nn

rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 20)).astype(np.float32)
y = (np.sin(X[:, :5]).sum(1) > 0).astype(np.int64)
model = nn.Sequential([nn.Dense(128, "relu"), nn.Dense(128, "relu"), nn.Dense(2)], input_shape=[20], seed=0)
model.compile("adam", "cross_entropy")
model.fit(X, y, epochs=5, batch_size=64)

for weights in ("float32", "float16", "int8"):
    model.export_onnx(f"model_{weights}.onnx", weights=weights)
    print(weights, os.path.getsize(f"model_{weights}.onnx") // 1024, "KiB")
```

The file has one input `x` of shape `(batch, features)` and one output `y` with the model's raw outputs (logits for
classifiers). Running it with ONNX Runtime (`pip install onnxruntime`):

```py
import onnxruntime as ort
session = ort.InferenceSession("model_int8.onnx", providers=["CPUExecutionProvider"])
logits = session.run(["y"], {"x": X[:10]})[0]
print(logits.argmax(1), model.predict_classes(X[:10]))
```

In [notebook 08](../examples.md), all three files give the same predicted class as fosvirta on 1,000 rows; int8 weights
change the outputs by about 2% of their size.

`to_onnx(weights)` returns the bytes instead of writing a file.

## RL policies

`agent.export_onnx(path, weights, mask)` writes the greedy policy. Inputs: `obs`, and with `mask=True` a `mask` of
allowed actions (nonzero = allowed; discrete actions). Outputs: `action` (the action index, or the action in the
environment's units for continuous actions) and `values` (as `agent.values(obs)` returns them).

```python
agent = fv.rl.Agent("dqn", 4, fv.rl.Discrete(2), seed=0)
agent.train(fv.rl.CartPole(), 5_000)
agent.export_onnx("policy.onnx", weights="int8", mask=True)
print(os.path.getsize("policy.onnx"), "bytes")
```

## A header file

`export_cpp(path, namespace, weights)` writes one self-contained header: no dependencies, no heap allocation, no
exceptions. Include it and call `predict` (networks) or `act` (policies):

```python
model.export_cpp("model.h", namespace="my_model", weights="int8")
agent.export_cpp("policy.h", namespace="my_policy")
print(open("model.h").read().count("\n"), "lines")
```

```cpp
#include "model.h"

float input[20] = { /* features */ };
float output[2];
my_model::predict(input, output);      // output: the raw scores of the 2 classes
```

The arithmetic matches fosvirta's own layers: sums are in float, like training. Compile with optimizations on (`-O3`,
and `-march=native` or `-mcpu=...` for your target).

## The browser

`model.export_web(path)` (or `fv.web.export(model, path)`) works for networks and RL agents:

- a path ending in `.json` writes the weights and `fosvirta-web.js` next to them; in the page,
  `fosvirta.fromJSON(json).predict(x)`;
- a path ending in `.js` writes one script that defines `fosvirta.model`.

`fv.web.to_json(model)` returns the JSON as a string, and `fv.web.runtime_js()` the runtime's source.

## One function for everything

`fv.deploy.export_onnx(model, path, ...)` and `fv.deploy.export_cpp(model, path, ...)` accept a network or an agent,
so deployment scripts do not need to know which one they have.

Next: [Clusters](clusters.md).
