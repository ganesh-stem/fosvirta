# fosvirta.deploy

Exporting trained models: ONNX files and self-contained header files.

```python
from fosvirta import deploy
```

| name | summary |
|---|---|
| [`export_cpp`](#export_cpp) | model.export_cpp(path, namespace, weights): one self-contained header file (weights 'float32' or 'int8'). |
| [`export_onnx`](#export_onnx) | model.export_onnx(path, weights): an ONNX file. |

## export_cpp

```python
export_cpp(model: object, path: str, namespace: object | None = None, weights: str = 'float32') -> object
```

model.export_cpp(path, namespace, weights): one self-contained header file (weights 'float32' or 'int8').

## export_onnx

```python
export_onnx(model: object, path: str, weights: str = 'float32', mask: object | None = None) -> object
```

model.export_onnx(path, weights): an ONNX file.
