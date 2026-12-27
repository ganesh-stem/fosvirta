# Clusters

A cluster spreads tables over several machines. **Workers** hold the data and do the work; a **client** (`Cluster`)
sends requests and receives results. Queries, SQL, joins and PCA run on the workers, where the data is; only results
travel.

- Every connection uses **TLS 1.3 with certificates on both sides**: a worker accepts only clients with a certificate
  from your cluster's own certificate authority, and the client checks the workers the same way.
- With `replication=2`, every part of a table is stored on two workers, and queries survive a worker failure.

## Certificates

Create the cluster's certificate authority (CA) once, then a certificate for each worker and client. Keep `ca.key`
private: whoever has it can add machines to the cluster.

```python
import os
import tempfile
import numpy as np
import fosvirta as fv

tmp = tempfile.mkdtemp()
ca_dir, certs = os.path.join(tmp, "ca"), os.path.join(tmp, "certs")
fv.create_cluster_ca(ca_dir)                                               # ca.crt and ca.key
fv.create_node_certificate(ca_dir, certs, "worker", "worker")             # role "worker"
fv.create_node_certificate(ca_dir, certs, "analyst", "client", hosts=[])  # role "client"
files = lambda name: dict(ca=os.path.join(ca_dir, "ca.crt"),
                          cert=os.path.join(certs, name + ".crt"), key=os.path.join(certs, name + ".key"))
```

A worker certificate lists the host names and addresses it may be reached at (`hosts`, by default `localhost` and
`127.0.0.1`); the client checks them. `revoke_certificate` and `create_crl` withdraw a certificate before it expires.

## Starting workers and connecting

Here three workers run inside this process, so the example works on one machine:

```python
workers = [fv.Worker(**files("worker"), num_threads=2) for _ in range(3)]
cluster = fv.Cluster([f"127.0.0.1:{w.port}" for w in workers], **files("analyst"), replication=2)
print("workers:", cluster.live_workers)
```

On real machines, run one worker per machine as a small script, with a certificate whose `hosts` include that
machine's address:

```py
import time
import fosvirta as fv

worker = fv.Worker(ca="ca.crt", cert="worker1.crt", key="worker1.key",
                   bind="0.0.0.0", port=7400, data_dir="/data/fosvirta")
while True:                       # serve until the program is stopped (Ctrl+C)
    time.sleep(60)
```

On Windows, the firewall asks at the first start whether Python may accept connections: allow it for your private network.

`Worker` options include `max_memory_mb` (budget for stored tables), `policy` (a file saying who may read, write or
load which tables), `audit_log` (a log of every request), `max_query_ms` and `max_concurrent_queries`.

## Distributing data

```python
rng = np.random.default_rng(0)
n = 200_000
path = os.path.join(tmp, "events.csv")
with open(path, "w") as f:
    f.write("user,country,amount,latency_ms\n")
    f.writelines(f"{u},{c},{a:.2f},{l:.1f}\n" for u, c, a, l in zip(
        rng.integers(0, 50_000, n), rng.choice(["de", "in", "us", "br"], n), rng.gamma(2, 20, n), rng.normal(120, 30, n)))

cluster.distribute("events", fv.read_csv(path))       # send a local table, the same share to each worker
print(cluster.tables())
```

`load_csv(name, paths)` makes each worker read its own files instead (paths relative to its `data_dir`), so data never
passes through the client. `drop(name)` removes a table.

## Queries and SQL

`query` takes the same filters and aggregates as a local [table](tables.md). Each worker computes its part and the
client merges them:

```python
r = cluster.query("events", filters=[("amount", ">", 50.0)], group_by=["country"],
                  aggregates=[("sum", "amount"), ("count", "*")])
print(r.sort("country").to_dict())

print(cluster.sql("SELECT country, AVG(latency_ms) AS latency FROM events GROUP BY country ORDER BY latency").to_dict())
```

## Joins

`cluster.join(left, right, dest, on=...)` joins two cluster tables into a new cluster table. Small right tables (up
to `broadcast_join_rows` rows) are copied to every worker; larger ones are repartitioned by key with `shuffle`, so
equal keys meet on the same worker.

```python
users = os.path.join(tmp, "users.csv")
with open(users, "w") as f:
    f.write("user,plan\n")
    f.writelines(f"{u},{['free', 'pro'][u % 2]}\n" for u in range(50_000))
cluster.distribute("users", fv.read_csv(users))
rows = cluster.join("events", "users", "events_plan", on="user")
print(rows, cluster.query("events_plan", group_by=["plan"], aggregates=[("count", "*")]).sort("plan").to_dict())
```

## PCA of a distributed table

Each worker summarizes its rows (count, means and covariance); the summaries combine into exactly the PCA of the whole
table, and only a few hundred bytes cross the network:

```python
summary = cluster.pca_summary("events", columns=["amount", "latency_ms"])
pca = fv.ml.PCA(n_components=2).partial_fit_summary(summary)
print(len(summary), "bytes;", pca.explained_variance_ratio_.round(3))
```

## When a worker fails

```python
workers[1].stop()
r = cluster.query("events", group_by=["country"], aggregates=[("count", "*")])
print("rows still counted:", int(np.sum(r.to_dict()["count"])), "of", n)
print("live workers:", len(cluster.live_workers))
for w in workers:
    w.stop()
```

Workers are watched with heartbeats (`heartbeat_ms`). A request that a failed worker was serving is retried on the
replica.

## Streams

Workers also store **topics**: append-only logs of records, split into partitions, for event streams. The client can
`create_topic`, `produce` records, `consume` them as tables (with consumer groups that split partitions between
members), and run **continuous SQL** over a topic with `stream_query`, including tumbling time windows. See
[`Cluster`](../api/fosvirta.md#cluster) in the API reference.

## Options worth knowing

| `Cluster(...)` option | |
|---|---|
| `replication` | copies of every partition (2 survives one failure) |
| `compression` | `"lz4"` halves the bytes on the wire; worth it on real networks |
| `query_timeout_ms` | limit for every query and join on the workers |
| `broadcast_join_rows` | right tables up to this size are copied instead of shuffled |
| `crl` | a certificate revocation list from `create_crl` |

Next: [Examples](../examples.md).
