# Live dashboard

`fosvirta.live.Dashboard` serves a web page with live training curves: loss, accuracy, rewards, anything you log.
The page updates as values arrive, and runs are drawn as separate lines so they can be compared.

```python
import fosvirta as fv

dash = fv.live.Dashboard(title="my experiments")      # open_browser=True opens the page
print("open", dash.url)

for epoch in range(5):
    dash.log(epoch, run="baseline", loss=1 / (epoch + 1), val_loss=1.2 / (epoch + 1))
print(len(dash.data()["points"]), "points logged")
dash.close()
```

## Logging

| Method | Logs |
|---|---|
| `log(step, run="main", **metrics)` | values at a step: `dash.log(10, loss=0.3, val_loss=0.4)` |
| `log_dict(step, metrics, run="main")` | the same, with names that are not Python identifiers |
| `log_history(history, run="main")` | a whole training history: the dict `nn` `fit` returns, or a Keras `History` |
| `rl_callback(run="main")` | a callback for `agent.train(env, steps, callback=...)`: returns, losses, entropy and exploration |

```py
history = model.fit(X, y, epochs=20)
dash.log_history(history, run="adam")                # or log each epoch as it ends

agent.train(env, 100_000, callback=dash.rl_callback(run="ppo seed 0"))
```

## Sharing

By default the page is served on `127.0.0.1`, so only this machine can open it. `host="0.0.0.0"` makes it reachable
from the network, unencrypted. `port=0` picks a free port. Older points are thinned beyond `max_points`.

Next: [Reinforcement learning](rl.md).
