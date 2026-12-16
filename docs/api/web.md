# fosvirta.web

Running trained models in the browser.

```python
from fosvirta import web
```

| name | summary |
|---|---|
| [`export`](#export) | model.export_web(path): a fosvirta.nn.Sequential or a fosvirta.rl.Agent. |
| [`runtime_js`](#runtime_js) | The source of fosvirta-web.js. |
| [`to_json`](#to_json) | The JSON that export_web writes, as a string. |

## export

```python
export(model: object, path: str) -> object
```

model.export_web(path): a fosvirta.nn.Sequential or a fosvirta.rl.Agent.

## runtime_js

```python
runtime_js() -> str
```

The source of fosvirta-web.js.

## to_json

```python
to_json(model: object) -> object
```

The JSON that export_web writes, as a string.
