# SQL

`fv.sql(query, tables)` runs a `SELECT` over tables you name in a dictionary. The result is a `Table`.

```python
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
with open("sales.csv", "w") as f:
    f.write("region,product,quantity,unit_price\n")
    for _ in range(50_000):
        f.write(f"{rng.choice(['north', 'south', 'east', 'west'])},p{rng.integers(0, 20):02d},"
                f"{rng.integers(1, 20)},{rng.uniform(1, 100):.2f}\n")
with open("products.csv", "w") as f:
    f.write("product,category\n")
    f.writelines(f"p{i:02d},{['tools', 'toys'][i % 2]}\n" for i in range(20))
sales, products = fv.read_csv("sales.csv"), fv.read_csv("products.csv")

result = fv.sql("""
    SELECT region, SUM(quantity * unit_price) AS revenue, COUNT(*) AS orders
    FROM sales
    WHERE quantity >= 5
    GROUP BY region
    ORDER BY revenue DESC
""", {"sales": sales})
print(result.to_dict())
```

## What is supported

| Clause | Supported |
|---|---|
| `SELECT` | columns, `*`, [expressions](tables.md#expressions), aliases with `AS`, `DISTINCT` |
| aggregates | `COUNT(*)`, `COUNT(col)`, `SUM`, `MIN`, `MAX`, `AVG` |
| `FROM` | a table, with an optional alias |
| `JOIN` | `[INNER] JOIN` and `LEFT [OUTER] JOIN`, with `ON` equal keys or `USING (cols)` |
| `WHERE` | any [expression](tables.md#expressions): comparisons, `AND` / `OR` / `NOT`, `IN`, `BETWEEN`, `LIKE`, `IS NULL`, `CASE` |
| `GROUP BY` / `HAVING` | grouping on columns, conditions on aggregates |
| `ORDER BY` | several keys, `ASC` / `DESC`, `NULLS FIRST` / `NULLS LAST` |
| `LIMIT` / `OFFSET` | top rows (the sort keeps only what it needs) |

Not supported yet: `RIGHT`, `FULL` and `CROSS` joins, comma-separated tables in `FROM`, `UNION`, and subqueries.
A query using them raises `fv.SqlError` with a message saying so.

## Joins and HAVING

```python
top = fv.sql("""
    SELECT p.category, s.region, SUM(s.quantity) AS units
    FROM sales s JOIN products p ON s.product = p.product
    GROUP BY p.category, s.region
    HAVING SUM(s.quantity) > 1000
    ORDER BY units DESC
    LIMIT 3
""", {"sales": sales, "products": products})
print(top.to_dict())
```

## The plan

`sql_explain` returns the plan as text without running it. Only the columns a query needs are read, and filters are
applied while scanning:

```python
print(fv.sql_explain("SELECT region, SUM(quantity) FROM sales WHERE unit_price > 50 GROUP BY region",
                     {"sales": sales}))
```

## Timeouts

`fv.sql(query, tables, timeout_ms=...)` stops a query that runs too long and raises `fv.QueryCancelled`.

## SQL on a cluster

The same SQL runs on tables spread over a cluster with `cluster.sql(query)`. See [Clusters](clusters.md).

Next: [Memory limits](memory.md).
