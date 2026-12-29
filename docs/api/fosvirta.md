# fosvirta

The top level: tables, CSV and JSON reading, SQL, memory limits, and clusters (workers, the client, certificates).

```python
import fosvirta as fv
```

| name | summary |
|---|---|
| [`Cluster`](#cluster) | Client of a set of workers. |
| [`GroupConsumer`](#groupconsumer) | One member of a consumer group (see Cluster.consumer). |
| [`StreamQuery`](#streamquery) | Continuous SQL over a topic (see Cluster.stream_query). |
| [`Table`](#table) | A columnar table: named, typed columns stored in record batches. |
| [`Worker`](#worker) | A worker server running in this process (background threads). |
| [`create_cluster_ca`](#create_cluster_ca) | Create the cluster's private CA: &lt;dir>/ca.crt and &lt;dir>/ca.key (mode 0600). |
| [`create_crl`](#create_crl) | Write &lt;ca_dir>/crl.pem: the CA-signed list of revoked certificates (empty if none). |
| [`create_node_certificate`](#create_node_certificate) | Create &lt;out_dir>/&lt;name>.crt/.key signed by the CA. |
| [`from_dict`](#from_dict) | A Table from {name: values}: NumPy arrays, lists or pandas columns. |
| [`memory_limit`](#memory_limit) | The current memory limit in bytes (0 = off). |
| [`memory_stats`](#memory_stats) | Column memory in RAM and on disk, the limit, and the spill directory. |
| [`parquet_info`](#parquet_info) | A Parquet file's rows, row groups and columns (name, stored type, compression, nullable, supported), without reading its data. |
| [`parse_csv_values`](#parse_csv_values) | Parse a column of CSV lines (e.g. the 'value' column of consumed stream records) into a typed Table, with the given header line (column names). |
| [`parse_json_values`](#parse_json_values) | Parse a column of JSON objects (e.g. consumed stream records) into a typed Table. |
| [`read_csv`](#read_csv) | Read a CSV file into a columnar Table. |
| [`read_parquet`](#read_parquet) | Read a Parquet file into a columnar Table (row groups become record batches, large ones several). |
| [`revoke_certificate`](#revoke_certificate) | Revoke a certificate issued by the CA and rewrite &lt;ca_dir>/crl.pem. |
| [`set_memory_limit`](#set_memory_limit) | Column data stays in RAM up to this limit; beyond it, new data goes to spill files on disk and is paged in when used. |
| [`set_spill_dir`](#set_spill_dir) | Directory for spill files (a private 'fosvirta-spill-&lt;user>' folder is made inside). |
| [`simd_level`](#simd_level) | SIMD kernel used by the CSV scanner. |
| [`sql`](#sql) | Run a SQL SELECT on local tables: fosvirta.sql('SELECT region, SUM(quantity) AS q FROM sales GROUP BY region', {'sales': t}). |
| [`sql_explain`](#sql_explain) | The plan fosvirta.sql would run, as text. |
| [`write_parquet`](#write_parquet) | Write a Table as a Parquet file other tools (pandas, Spark, DuckDB) read. |
| [`CsvError`](#csverror) | Raised when a CSV file cannot be read: a missing file, a malformed row, or invalid UTF-8. |
| [`NetError`](#neterror) | Raised when a cluster connection fails: a worker cannot be reached, or the TLS handshake or certificate check fails. |
| [`ParquetError`](#parqueterror) | Raised when a Parquet file is damaged, or uses something the reader does not support: nested columns, Brotli or LZO compression, encryption. |
| [`QueryCancelled`](#querycancelled) | Raised when a running query is cancelled. |
| [`RemoteError`](#remoteerror) | Raised when a worker reports an error while running a request. |
| [`SqlError`](#sqlerror) | Raised for SQL that cannot be parsed or planned, such as an unknown table or column. |
| [`WireError`](#wireerror) | Raised when a message between cluster nodes is malformed or of an unsupported version. |

## Cluster

```python
Cluster(workers: Sequence[str], ca: str, cert: str, key: str, verify_hostname: bool = True, connect_timeout_ms: int = 10000, io_timeout_ms: int = 1800000, num_threads: int = 0, compression: str = 'none', replication: int = 1, crl: str = '', query_timeout_ms: int = 0, broadcast_join_rows: int = 1000000, heartbeat_ms: int = 1000) -> None
```

Client of a set of workers. Every connection is TLS 1.3 with mutual certificate authentication.

compression='lz4' halves the bytes on the wire (good for real networks; on loopback 'none' is faster). replication=2 stores every partition on two workers, so queries survive a worker failure. query_timeout_ms limits every query and join on the workers. Joins whose right table has at most broadcast_join_rows rows copy it to every worker instead of shuffling both sides (0 = always shuffle).

**Attributes**

| name | type | description |
|---|---|---|
| `live_workers` |  | Workers currently reachable. |
| `num_workers` | `int` | Number of workers the client was given. |

### Cluster.commit_offsets

```python
commit_offsets(topic: str, group: str, consumed: fosvirta.Table) -> None
```

### Cluster.committed

```python
committed(topic: str, group: str, partition: int) -> int | None
```

### Cluster.consume

```python
consume(topic: str, group: str, max_records: int = 10000, wait_ms: int = 0, commit: bool = True) -> fosvirta.Table
```

The next records for a consumer group, as a Table (partition, offset, timestamp_ms, key, value) ready for fosvirta.sql. commit=True moves the group past them; commit=False + commit_offsets() after processing gives at-least-once delivery. wait_ms: wait for new records when there are none.

### Cluster.consumer

```python
consumer(topic: str, group: str, session_ms: int = 10000) -> fosvirta.GroupConsumer
```

A member of a consumer group: several consumers of one group split the partitions between them.

### Cluster.create_topic

```python
create_topic(topic: str, partitions: int = 1, retention_ms: int = 604800000, retention_bytes: int = 0, segment_mb: int = 64, sync: bool = True, replication: int = 1, min_insync: int = 1) -> None
```

Create a topic (an append-only, partitioned, durable log) on the workers' stream directories. retention_ms / retention_bytes (per partition) delete old data; 0 = keep. sync: every produce is on disk before it is acknowledged.

### Cluster.delete_topic

```python
delete_topic(topic: str) -> None
```

### Cluster.describe_topic

```python
describe_topic(topic: str) -> list
```

Partitions of the topic: where each lives and its first / next offset.

### Cluster.distribute

```python
distribute(name: str, table: fosvirta.Table) -> None
```

Ship a local table to the workers, about the same number of rows to each.

### Cluster.drop

```python
drop(arg: str, /) -> None
```

### Cluster.fetch

```python
fetch(topic: str, partition: int, offset: int = 0, max_records: int = 10000, wait_ms: int = 0) -> fosvirta.Table
```

Records of one partition from an offset, as a Table (partition, offset, timestamp_ms, key, value).

### Cluster.join

```python
join(left: str, right: str, dest: str, on: object | None = None, left_on: object | None = None, right_on: object | None = None, how: str = 'inner') -> int
```

Distributed join of two cluster tables into table `dest` on the workers (both sides are shuffled by their keys, then joined locally on each worker). Returns the row count; read it with query().

### Cluster.load_csv

```python
load_csv(name: str, paths: Sequence[str], delimiter: str = ',', has_header: bool = True, dictionary_encode: bool = True, validate_utf8: bool = True) -> None
```

Each worker reads its own files (paths relative to its data_dir): paths[i] goes to worker i % num_workers.

### Cluster.pca_summary

```python
pca_summary(table: str, columns: object | None = None) -> bytes
```

An exact PCA summary of numeric columns of a cluster table (default: all of them), computed on the workers: only the summaries cross the network. fosvirta.ml.PCA(n_components).partial_fit_summary(summary) gives the PCA of the whole table, exactly as if it were one array.

### Cluster.ping

```python
ping() -> None
```

### Cluster.produce

```python
produce(topic: str, values: Sequence[str], keys: object | None = None, timestamps_ms: object | None = None) -> int
```

Append records (str values, optional keys and timestamps in ms). Records with the same key go to the same partition, in order. Returns the number appended.

### Cluster.query

```python
query(table: str, filters: list = [], group_by: Sequence[str] = [], aggregates: list = [], columns: Sequence[str] = []) -> fosvirta.Table
```

Run filter -> group_by/aggregate (or filter -> select columns) on every worker in parallel and merge the results. Same predicate/aggregate syntax as Table.filter / Table.group_by.

### Cluster.schema

```python
schema(name: str) -> list[tuple[str, str]]
```

[(column, type)] of a stored table.

### Cluster.shuffle

```python
shuffle(source: str, keys: object, dest: str) -> int
```

Repartition a table by a hash of key columns (workers exchange the data directly), so equal keys end up on the same worker, in table `dest`. Returns the row count.

### Cluster.sql

```python
sql(query: str) -> fosvirta.Table
```

Run a SQL SELECT on the cluster's tables (same SQL as fosvirta.sql). Joins run as distributed joins; WHERE and GROUP BY run on the workers.

### Cluster.stream_query

```python
stream_query(topic: str, group: str, sql: str, header: str = '', window_ms: int = 0, lateness_ms: int = 0, max_records: int = 100000, checkpoint_topic: str = '', checkpoint_every: int = 1, checkpoint_replication: int = 1, format: str = 'csv') -> fosvirta.StreamQuery
```

Continuous SQL over a topic. The stream is the table 'stream': the CSV columns named by header (else 'value'), plus partition, offset, timestamp_ms, key, and with window_ms a window_start column (tumbling windows). Aggregates update incrementally; a window is final once the newest timestamp is past its end + lateness_ms.

### Cluster.tables

```python
tables() -> list[tuple[str, int]]
```

[(name, total_rows)] across the workers.

## GroupConsumer

One member of a consumer group (see Cluster.consumer). Members of one group split the topic's partitions and re-split them when one joins, leaves or stops polling for longer than session_ms. At-least-once delivery.

**Attributes**

| name | type | description |
|---|---|---|
| `generation` | `int` | The group generation; it increases each time partitions are reassigned. |
| `member_id` | `str` | This member's identifier within the group. |
| `partitions` | `list[int]` | The partitions currently assigned to this member. |

### GroupConsumer.close

```python
close() -> None
```

### GroupConsumer.commit

```python
commit(consumed: fosvirta.Table) -> None
```

### GroupConsumer.poll

```python
poll(max_records: int = 10000, wait_ms: int = 0, commit: bool = True) -> fosvirta.Table
```

Refresh membership (the heartbeat) and read this member's partitions.

## StreamQuery

Continuous SQL over a topic (see Cluster.stream_query). poll() consumes the next records and returns the updated result.

**Attributes**

| name | type | description |
|---|---|---|
| `late_records` |  | Records dropped because their window was already final. |
| `records_seen` | `int` | Number of records processed so far. |
| `restored` |  | True if it continued from a checkpoint. |

### StreamQuery.poll

```python
poll(wait_ms: int = 0) -> fosvirta.Table
```

Consume the next batch and return: for aggregates, the current result of every open group plus the groups of windows closed now (column final = 1); otherwise the new matching rows.

### StreamQuery.results

```python
results() -> fosvirta.Table
```

Current result of the open groups, without polling.

## Table

A columnar table: named, typed columns stored in record batches. Made by `read_csv`, `parse_csv_values`, `parse_json_values`, SQL and the table operations below; operations return new tables and never change the original.

**Attributes**

| name | type | description |
|---|---|---|
| `column_names` | `list[str]` | The column names, in order. |
| `is_lazy` |  | True if some batches only reference selected rows of shared columns (after filter). |
| `num_batches` | `int` | Number of record batches. |
| `num_columns` | `int` | Number of columns. |
| `num_rows` | `int` | Number of rows. |
| `schema` | `list[tuple[str, str]]` | (name, type) for each column. |

### Table.column

```python
column(name: str) -> object
```

Column as a NumPy array (numeric) or a list (string).

### Table.filter

```python
filter(predicates: list, num_threads: int = 0) -> fosvirta.Table
```

Rows matching ALL predicates, e.g. [("region", "==", "north"), ("quantity", ">", 10)].

### Table.group_by

```python
group_by(keys: Sequence[str], aggregates: list, num_threads: int = 0) -> fosvirta.Table
```

Group and aggregate, e.g. group_by(["region"], [("count", "\*"), ("sum", "quantity"), ("mean", "unit_price", "avg_price")]). Functions: count, sum, min, max, mean.

### Table.head

```python
head(n: int = 5) -> fosvirta.Table
```

The first n rows (zero-copy).

### Table.join

```python
join(right: fosvirta.Table, on: object | None = None, left_on: object | None = None, right_on: object | None = None, how: str = 'inner', num_threads: int = 0) -> fosvirta.Table
```

Hash join: t.join(customers, on="customer_id", how="left"). The right table is the build side (put the smaller one there). Null keys never match. Right columns whose names clash get '_right'.

### Table.materialize

```python
materialize(num_threads: int = 0) -> fosvirta.Table
```

Dense copy: gathers the rows selected by earlier filters into new columns. Operators do not need this (they read through selections); use it to keep a small result and free the source.

### Table.select

```python
select(columns: Sequence[str]) -> fosvirta.Table
```

Keep these columns, in this order (zero-copy).

### Table.sort

```python
sort(by: object, descending: object = False, limit: object | None = None, threads: int = 0) -> fosvirta.Table
```

Rows ordered by the column(s) `by` (stable; nulls last ascending, first descending). With limit, only the top `limit` rows (faster).

### Table.stats

```python
stats(name: str, num_threads: int = 0) -> dict
```

count/sum/min/max/mean of a numeric column, computed in parallel.

### Table.to_dict

```python
to_dict() -> dict
```

All columns as {name: NumPy array or list}. pandas.DataFrame(t.to_dict()) builds a DataFrame.

### Table.where

```python
where(condition: str, threads: int = 0) -> fosvirta.Table
```

Rows where a SQL condition is true: t.where("price \* qty > 100 OR region IN ('north', 'south')"). Zero-copy, like filter().

### Table.window

```python
window(functions: dict, partition_by: object | None = None, order_by: object | None = None, descending: object = False, threads: int = 0) -> fosvirta.Table
```

New columns that depend on the rows around each row; the rows stay as they are. t.window({'nr': 'row_number', 'before': ('lag', 'price'), 'so_far': ('sum', 'sold'), 'week': ('mean', 'sold', -6, 0)}, partition_by='shop', order_by='day'). Functions: 'row_number', 'rank', 'dense_rank', 'percent_rank', 'cume_dist', 'count' (rows), ('ntile', parts), ('lag' | 'lead', column[, rows[, value where there is no row]]), ('sum' | 'mean' | 'min' | 'max' | 'count' | 'first_value' | 'last_value', column[, first, last]), ('nth_value', column, n[, first, last]). first and last are rows relative to the current one (-6, 0: this one and the six before), None the end of the group; without them everything up to the current row and those equal to it in the order counts, and without order_by the whole group.

### Table.with_columns

```python
with_columns(columns: dict, threads: int = 0) -> fosvirta.Table
```

New (or replaced) columns from SQL expressions: t.with_columns({'revenue': 'price \* qty'}).

## Worker

```python
Worker(ca: str, cert: str, key: str, bind: str = '127.0.0.1', port: int = 0, data_dir: str = '', num_threads: int = 0, max_message_mb: int = 2048, max_connections: int = 64, policy: str = '', audit_log: str = '', max_memory_mb: int = 0, crl: str = '', max_query_ms: int = 0, max_concurrent_queries: int = 0, stream_dir: str = '') -> None
```

A worker server running in this process (background threads). For production use the fosvirta_worker program.

policy: access policy file (who may read/write/load which tables; empty = everyone may do everything). audit_log: append-only JSON-lines log of every request. max_memory_mb: budget for stored tables (0 = unlimited). crl: revocation list from create_crl/revoke_certificate.

**Attributes**

| name | type | description |
|---|---|---|
| `port` | `int` | The TCP port it listens on. |

### Worker.reload

```python
reload() -> None
```

Re-read the policy and TLS files (incl. the CRL); connections of revoked certificates are closed.

### Worker.stop

```python
stop() -> None
```

## create_cluster_ca

```python
create_cluster_ca(dir: str, common_name: str = 'fosvirta cluster CA', valid_days: int = 3650) -> None
```

Create the cluster's private CA: &lt;dir>/ca.crt and &lt;dir>/ca.key (mode 0600). Keep ca.key offline.

## create_crl

```python
create_crl(ca_dir: str, valid_days: int = 90) -> None
```

Write &lt;ca_dir>/crl.pem: the CA-signed list of revoked certificates (empty if none). Refresh it before valid_days pass: an expired CRL makes nodes refuse every peer.

## create_node_certificate

```python
create_node_certificate(ca_dir: str, out_dir: str, name: str, role: str, hosts: Sequence[str] = ['localhost', '127.0.0.1'], valid_days: int = 825) -> None
```

Create &lt;out_dir>/&lt;name>.crt/.key signed by the CA. role: 'worker' (TLS server) or 'client'. hosts: names/IPs clients use to reach a worker.

## from_dict

```python
from_dict(columns: dict) -> fosvirta.Table
```

A Table from {name: values}: NumPy arrays, lists or pandas columns. Integers and booleans become Int64, floats Float64, text String. None and pandas' NA become nulls; so does NaN among text (among numbers it stays a number).

## memory_limit

```python
memory_limit() -> int
```

The current memory limit in bytes (0 = off).

## memory_stats

```python
memory_stats() -> dict
```

Column memory in RAM and on disk, the limit, and the spill directory.

## parquet_info

```python
parquet_info(path: str) -> dict
```

A Parquet file's rows, row groups and columns (name, stored type, compression, nullable, supported), without reading its data.

## parse_csv_values

```python
parse_csv_values(table: fosvirta.Table, column: str, header: str, num_threads: int = 0) -> fosvirta.Table
```

Parse a column of CSV lines (e.g. the 'value' column of consumed stream records) into a typed Table, with the given header line (column names). num_threads: 0 uses all cores.

## parse_json_values

```python
parse_json_values(table: fosvirta.Table, column: str = 'value', fields: str = '', num_threads: int = 0) -> fosvirta.Table
```

Parse a column of JSON objects (e.g. consumed stream records) into a typed Table. fields: 'name:int, name:float, name:string' (empty = one column per key, types inferred).

## read_csv

```python
read_csv(path: str, delimiter: str = ',', has_header: bool = True, num_threads: int = 0, inference_rows: int = 1000, dictionary_encode: bool = True, validate_utf8: bool = True, chunk_size: object | None = None) -> fosvirta.Table
```

Read a CSV file into a columnar Table. dictionary_encode stores repeated strings once (less memory, faster string filters and group-bys); high-cardinality columns stay plain automatically. chunk_size: bytes of the file per record batch (default: chosen from the file and the threads). Batches always hold enough rows (about 8192) for their columns to spill to disk when the file is large next to the memory limit.

## read_parquet

```python
read_parquet(path: str, columns: Sequence[str] | None = None, num_threads: int = 0, dictionary_encode: bool = True, validate_utf8: bool = True) -> fosvirta.Table
```

Read a Parquet file into a columnar Table (row groups become record batches, large ones several). columns: the names to read, in order (default all; columns that are not asked for are never decoded). Integers, booleans, dates and timestamps become Int64 (timestamps keep their integer value), floats and decimals Float64, text and binary String. Nested and repeated columns, and Brotli or LZO compression, raise an error.

## revoke_certificate

```python
revoke_certificate(ca_dir: str, cert_file: str, crl_valid_days: int = 90) -> None
```

Revoke a certificate issued by the CA and rewrite &lt;ca_dir>/crl.pem. Then copy crl.pem to the nodes and reload the workers.

## set_memory_limit

```python
set_memory_limit(limit: object | None) -> None
```

Column data stays in RAM up to this limit; beyond it, new data goes to spill files on disk and is paged in when used. Accepts bytes (int), '4GB', '512MB', '60%' (of RAM), or 'off'/None. Default: FOSVIRTA_MEMORY_LIMIT, else 50% of RAM.

## set_spill_dir

```python
set_spill_dir(dir: str) -> None
```

Directory for spill files (a private 'fosvirta-spill-&lt;user>' folder is made inside). '' = automatic (FOSVIRTA_SPILL_DIR, else the system's folder for temporary files: TEMP on Windows, TMPDIR or /var/tmp on Linux; RAM-backed tmpfs is skipped).

## simd_level

```python
simd_level() -> str
```

SIMD kernel used by the CSV scanner.

## sql

```python
sql(query: str, tables: dict, threads: int = 0, timeout_ms: int = 0) -> fosvirta.Table
```

Run a SQL SELECT on local tables: fosvirta.sql('SELECT region, SUM(quantity) AS q FROM sales GROUP BY region', {'sales': t}). Supports WITH and WITH RECURSIVE, VALUES, subqueries (as a value, in IN and EXISTS, also with columns of the outer query), joins (INNER, LEFT, RIGHT, FULL, CROSS), WHERE, GROUP BY, HAVING, window functions (... OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN ...)) and QUALIFY, UNION [ALL], INTERSECT, EXCEPT, ORDER BY, LIMIT, OFFSET, DISTINCT, COUNT/SUM/MIN/MAX/AVG also of DISTINCT values, expressions with CASE, LIKE, COALESCE and more. Nulls sort as the largest values. Raises fosvirta.SqlError for invalid or unsupported SQL, fosvirta.QueryCancelled after timeout_ms (0 = none). Ctrl+C stops it.

## sql_explain

```python
sql_explain(query: str, tables: dict) -> str
```

The plan fosvirta.sql would run, as text.

## write_parquet

```python
write_parquet(table: fosvirta.Table, path: str, compression: str = 'snappy', row_group_rows: int = 1048576, dictionary_encode: bool = True, num_threads: int = 0) -> None
```

Write a Table as a Parquet file other tools (pandas, Spark, DuckDB) read. compression: 'snappy', 'zstd' or 'none'. Columns with nulls are written as optional columns.

## CsvError

Raised when a CSV file cannot be read: a missing file, a malformed row, or invalid UTF-8.

## NetError

Raised when a cluster connection fails: a worker cannot be reached, or the TLS handshake or certificate check fails.

## ParquetError

Raised when a Parquet file is damaged, or uses something the reader does not support: nested columns, Brotli or LZO compression, encryption.

## QueryCancelled

Raised when a running query is cancelled.

## RemoteError

Raised when a worker reports an error while running a request.

## SqlError

Raised for SQL that cannot be parsed or planned, such as an unknown table or column.

## WireError

Raised when a message between cluster nodes is malformed or of an unsupported version.
