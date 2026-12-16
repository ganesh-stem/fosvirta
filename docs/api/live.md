# fosvirta.live

A live dashboard for training metrics.

```python
from fosvirta import live
```

| name | summary |
|---|---|
| [`Dashboard`](#dashboard) | A small web server for live training curves (127.0.0.1 by default: only this machine can open it; host='0.0.0.0' shares it on the network, unencrypted). |

## Dashboard

```python
Dashboard(port: int = 0, host: str = '127.0.0.1', title: str = 'fosvirta', max_points: int = 500000, open_browser: bool = False) -> None
```

A small web server for live training curves (127.0.0.1 by default: only this machine can open it; host='0.0.0.0' shares it on the network, unencrypted). port=0 picks a free port. max_points: points kept; beyond it older points are thinned. open_browser: open the page now.

**Attributes**

| name | type | description |
|---|---|---|
| `clients` |  | Pages connected now. |
| `points` |  | Points kept. |
| `port` | `int` | The TCP port it listens on. |
| `url` | `str` | Address of the dashboard page. |

### Dashboard.close

```python
close() -> None
```

Stop the server (the page keeps what it shows).

### Dashboard.data

```python
data() -> object
```

Everything logged: {'runs', 'metrics', 'points': [[run, metric, step, value], ...]}.

### Dashboard.log

```python
log(step: float, run: str = 'main', **metrics) -> None
```

Values at a step (epoch, iteration, environment steps, ...): dash.log(10, loss=0.3, val_loss=0.4). run: which line.

### Dashboard.log_dict

```python
log_dict(step: float, metrics: dict, run: str = 'main') -> None
```

As log, with the metrics in a dict (for names that are not Python identifiers).

### Dashboard.log_history

```python
log_history(history: object, run: str = 'main') -> None
```

Every per-epoch list of a training history (fosvirta.nn fit's dict, or Keras' History), by epoch.

### Dashboard.rl_callback

```python
rl_callback(run: str = 'main', then: object | None = None) -> object
```

A callback for fosvirta.rl training (agent.train(env, steps, callback=dash.rl_callback())): returns, losses, entropy and exploration against environment steps. then: your own callback, called after (its result decides whether training goes on).
