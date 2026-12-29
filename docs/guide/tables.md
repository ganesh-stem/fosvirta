# Tables, CSV and Parquet

A `Table` holds named, typed columns, stored in record batches. Tables come from `read_csv`, `read_parquet`, from SQL, and
from the operations on this page. Operations return a new table and never change the original.

## Reading CSV files

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
n = 200_000
with open("sales.csv", "w") as f:
    f.write("region,product,quantity,unit_price\n")
    for r, p, q, u in zip(rng.choice(["north", "south", "east", "west"], n), rng.integers(0, 50, n),
                          rng.integers(1, 20, n), rng.uniform(1, 100, n).round(2)):
        f.write(f"{r},p{p:02d},{q},{u}\n")

sales = fv.read_csv("sales.csv")
print(sales.num_rows, sales.num_columns)
print(sales.schema)     # [('region', 'string'), ('product', 'string'), ('quantity', 'int64'), ('unit_price', 'float64')]
```

`read_csv` reads the file on all cores. Its main options:

| Option | Default | Meaning |
|---|---|---|
| `delimiter` | `","` | the field separator |
| `has_header` | `True` | whether the first line holds column names |
| `inference_rows` | `1000` | rows looked at to choose each column's type (`int64`, `float64` or `string`) |
| `dictionary_encode` | `True` | store repeated strings once; faster filters and group-bys on them, less memory |
| `validate_utf8` | `True` | reject invalid UTF-8 (raises `CsvError`) |
| `num_threads` | `0` | threads to use (0 = all) |
| `chunk_size` | automatic | bytes of the file per record batch |

## Parquet files

`read_parquet` reads a Parquet file, such as one written by pandas, Spark or DuckDB, into a table, and `write_parquet`
writes one back. The row groups are decoded in parallel.

```python
import os, tempfile
import numpy as np
import fosvirta as fv

t = fv.from_dict({
    "id": np.arange(100_000),
    "score": np.linspace(0, 1, 100_000),
    "city": ["oslo", "lima", None, "kyiv"] * 25_000,        # None is a null
})
path = os.path.join(tempfile.mkdtemp(), "scores.parquet")
fv.write_parquet(t, path)                                  # Snappy-compressed by default

print(fv.parquet_info(path)["num_rows"])                   # 100000, read from the footer alone
back = fv.read_parquet(path, columns=["city", "id"])       # only these columns are decoded
print(back.column_names, back.num_rows)
print(back.group_by(["city"], [("count", "*")]).sort("city").to_dict())
```

What comes back:

| In the file | In the table |
|---|---|
| booleans, 8- to 64-bit integers, dates, timestamps | `int64` (a date is its day number, a timestamp its integer value; legacy `INT96` timestamps are nanoseconds since 1970) |
| `float`, `double`, half floats, decimals | `float64` |
| text and binary | `string` |

Optional columns keep their nulls. The reader handles Snappy, ZSTD, gzip, LZ4 and uncompressed files, data pages v1 and v2,
and the dictionary, run-length, delta and byte-stream-split encodings. Files with Brotli compression, nested
columns (lists, structs, maps) and encrypted files raise `fv.ParquetError`; for a file with some nested columns,
`columns=[...]` reads the flat ones. `write_parquet` options: `compression` (`"snappy"`, `"zstd"` or `"none"`),
`row_group_rows` (default 1,048,576) and `dictionary_encode`.

`fv.from_dict({name: values})` builds a table from NumPy arrays, lists or pandas columns. `None` and pandas' `NA` become
nulls; so does `NaN` among text, which is how pandas marks a missing one. Among numbers a `NaN` stays a number. A list that
mixes text and numbers raises an error, and so does an integer beyond 64 bits.

## Looking at a table

```python
print(sales.column_names)
print(sales.head(3).to_dict())                # the first rows, as {column: values}
prices = sales.column("unit_price")           # a NumPy array (a list for string columns)
print(prices[:5], prices.dtype)
print(sales.stats("unit_price"))              # count, null_count, sum, min, max, mean in one pass
```

## Selecting and filtering

`select` keeps columns. `filter` keeps rows matching **all** of a list of `(column, operator, value)` conditions;
the operators are `==`, `!=`, `<`, `<=`, `>`, `>=`. `where` takes a condition written as in SQL (see
[Expressions](#expressions) below).

```python
small = sales.select(["region", "quantity"])
north_bulk = sales.filter([("region", "==", "north"), ("quantity", ">=", 10)])
cheap = sales.where("unit_price < 5 AND region IN ('east', 'west')")
print(small.num_columns, north_bulk.num_rows, cheap.num_rows)
```

A filtered table refers to the selected rows of the original columns instead of copying them (`is_lazy` is True).
`materialize()` copies them into compact batches of their own, which helps when a small result of a large table is
used many times.

## Computed columns

`with_columns` adds (or replaces) columns computed from expressions over existing columns:

```python
priced = sales.with_columns({"revenue": "quantity * unit_price",
                             "size": "CASE WHEN quantity >= 10 THEN 'bulk' ELSE 'single' END"})
print(priced.head(2).to_dict())
```

## Expressions

`where` and `with_columns` use SQL expressions, the same as in [SQL](sql.md) queries:

| Kind | Examples |
|---|---|
| arithmetic | `quantity * unit_price`, `(a + b) / 2`, `-x`, `a % 7` |
| comparison | `=` or `==`, `!=` or `<>`, `<`, `<=`, `>`, `>=` |
| logic | `AND`, `OR`, `NOT`, parentheses |
| sets and ranges | `region IN ('north', 'south')`, `price BETWEEN 10 AND 20` |
| text patterns | `product LIKE 'p1%'` (`%` any text, `_` one character) |
| missing values | `x IS NULL`, `x IS NOT NULL`, `coalesce(x, 0)` |
| conditions | `CASE WHEN x > 0 THEN 'up' ELSE 'down' END` |
| functions | `abs`, `round`, `length`, `lower`, `upper`, `coalesce` |

Strings are written in single quotes. Keywords may be upper or lower case.

## Grouping

`group_by(keys, aggregates)`: each aggregate is `(function, column)` or `(function, column, output_name)`. The
functions are `count`, `sum`, `min`, `max` and `mean`; `("count", "*")` counts rows.

```python
by_region = priced.group_by(["region"], [("sum", "revenue"), ("mean", "unit_price", "avg_price"), ("count", "*")])
print(by_region.sort("region").to_dict())
```

## Sorting

`sort(by, descending=False, limit=None)`: `by` is a column name or a list of names (with `descending` a matching list
of booleans). With `limit`, only the top rows are kept, which is much faster than sorting everything.

```python
top5 = priced.group_by(["product"], [("sum", "revenue")]).sort("sum_revenue", descending=True, limit=5)
print(top5.to_dict())
both = sales.sort(["region", "unit_price"], descending=[False, True], limit=3)
print(both.to_dict())
```

## Ranks, running sums and the row before

`window` adds columns that look at other rows: of the same group (`partition_by`), in an order (`order_by`). The rows stay as they are.

```python
rng = np.random.default_rng(0)
days = fv.from_dict({"shop": np.repeat(["a", "b", "c"], 100), "day": np.tile(np.arange(100), 3), "sold": rng.integers(0, 50, 300)})
w = days.window({
    "yesterday": ("lag", "sold"),
    "so_far": ("sum", "sold"),
    "week": ("mean", "sold", -6, 0),                       # this row and the six before it
}, partition_by="shop", order_by="day")
ranked = w.window({"place": "rank"}, partition_by="shop", order_by="sold", descending=True)
print({k: v[:3] for k, v in ranked.to_dict().items()})
```

| Function | Gives |
|---|---|
| `"row_number"`, `"rank"`, `"dense_rank"`, `"percent_rank"`, `"cume_dist"`, `("ntile", 4)` | the place in the order |
| `("lag", col)`, `("lead", col)`, `("lag", col, 7)`, `("lag", col, 1, 0)` | the value of an earlier or later row, how many rows away, and what stands in for a missing one |
| `("first_value", col)`, `("last_value", col)`, `("nth_value", col, 3)` | a value of the group |
| `("sum", col)`, `"mean"`, `"min"`, `"max"`, `"count"` | with an order: up to this row; without: of the whole group; with two numbers: from so many rows before to so many after |

Five million rows in 20,000 groups take 0.1 to 0.2 seconds on a laptop, pandas 1 to 4.

## Joining

`join(right, on=..., how=...)` is a hash join on equal keys. `on` is a column name or a list; use `left_on` and
`right_on` when the names differ. `how` is `"inner"` (default) or `"left"` (keep every left row). The right table is
the one indexed, so put the smaller table on the right; if it does not fit in the memory budget, both tables are
split into partitions that are joined one at a time. Rows with a null key never match, and right columns whose names
clash with left ones get the suffix `_right`.

```python
with open("products.csv", "w") as f:
    f.write("product,category\n")
    f.writelines(f"p{i:02d},{['tools', 'toys', 'food'][i % 3]}\n" for i in range(50))
products = fv.read_csv("products.csv")

joined = priced.join(products, on="product")
print(joined.group_by(["category"], [("sum", "revenue")]).sort("category").to_dict())
```

## Converting

`to_dict()` returns `{column: values}`, with NumPy arrays for numeric columns and lists for strings, ready for
pandas (`pd.DataFrame(t.to_dict())`) or plotting.

## Text values inside a column

Messages from a queue or a log often hold a whole CSV line or JSON object in one string column. `parse_csv_values` and
`parse_json_values` turn such a column into typed columns. See their entries in the
[API reference](../api/fosvirta.md#parse_csv_values).

## Errors

| Exception | Raised when |
|---|---|
| `fv.CsvError` | a file is missing, a row is malformed, or the text is not valid UTF-8 |
| `fv.ParquetError` | a Parquet file is damaged, or uses something the reader does not support |
| `fv.SqlError` | SQL cannot be parsed or refers to an unknown table or column |

Next: [SQL](sql.md).
