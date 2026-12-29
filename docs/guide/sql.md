# SQL

`fv.sql(query, tables)` runs a query over tables you name in a dictionary. The result is a `Table`.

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
| `WITH` | named steps, each can use the ones before it; `WITH RECURSIVE`: a step that goes on from its own rows |
| `SELECT` | columns, `*`, `t.*`, [expressions](tables.md#expressions), aliases with `AS`, `DISTINCT`; without `FROM` one row |
| `VALUES` | rows written down in the query: `(VALUES (1, 'a'), (2, 'b')) AS t(id, name)` |
| aggregates | `COUNT(*)`, `COUNT(col)`, `SUM`, `MIN`, `MAX`, `AVG`, each also of `DISTINCT` values |
| window functions | `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `PERCENT_RANK`, `CUME_DIST`, `NTILE`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE` and all aggregates, with `PARTITION BY`, `ORDER BY`, `ROWS` and `RANGE` frames; `QUALIFY` |
| `FROM` | tables and subqueries, with an alias, also several separated by commas |
| `JOIN` | `INNER`, `LEFT`, `RIGHT`, `FULL` with `ON` equal keys or `USING (cols)`; `CROSS` |
| subqueries | as a table, as a value, in `IN` and in `EXISTS`, also with columns of the query around them |
| `WHERE` | any [expression](tables.md#expressions): comparisons, `AND` / `OR` / `NOT`, `IN`, `BETWEEN`, `LIKE`, `IS NULL`, `CASE` |
| `GROUP BY` / `HAVING` | grouping on columns, conditions on aggregates |
| `ORDER BY` | several keys, `ASC` / `DESC`, `NULLS FIRST` / `NULLS LAST` |
| `LIMIT` / `OFFSET` | top rows (the sort keeps only what it needs) |
| `UNION`, `UNION ALL`, `INTERSECT`, `EXCEPT` | between whole `SELECT`s |

Without `NULLS FIRST` or `NULLS LAST`, missing values sort as the largest, as in PostgreSQL. Not supported: joins on anything but equal
keys, `GROUPS` frames. Such a query raises `fv.SqlError` with a message that says so.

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

## Several steps in one query

`WITH` names the steps. Window functions look at other rows of the result: the rank inside a group, the row before, a running sum.

```python
best = fv.sql("""
    WITH totals AS (
        SELECT s.region, p.category, s.product, SUM(s.quantity * s.unit_price) AS revenue
        FROM sales s JOIN products p ON s.product = p.product
        GROUP BY s.region, p.category, s.product
    )
    SELECT region, category, product, revenue,
           revenue / SUM(revenue) OVER (PARTITION BY region, category) AS share
    FROM totals
    QUALIFY ROW_NUMBER() OVER (PARTITION BY region, category ORDER BY revenue DESC) = 1
    ORDER BY region, category
""", {"sales": sales, "products": products})
print(best.to_dict())                                    # the best product of every region and category
```

Subqueries can look at the row they stand in:

```python
large = fv.sql("""
    SELECT region, COUNT(*) AS orders, COUNT(DISTINCT product) AS products
    FROM sales s
    WHERE quantity * unit_price > (SELECT 3 * AVG(quantity * unit_price) FROM sales t WHERE t.region = s.region)
      AND product IN (SELECT product FROM products WHERE category = 'toys')
    GROUP BY region ORDER BY region
""", {"sales": sales, "products": products})
print(large.to_dict())
```

This stays fast: such a subquery is worked out once for all its values and joined, not run again for every row. The same window
functions are there without SQL: [`Table.window`](tables.md#ranks-running-sums-and-the-row-before).

## Trees and networks

`WITH RECURSIVE` starts with some rows and goes on from the rows that came last, until no new ones come: all parts of a machine,
everybody below a manager, every place that can be reached. How many spokes do 25 bikes need?

```python
parts = fv.from_dict({"whole": ["bike", "wheel", "wheel", "bike", "frame", "spoke"],
                      "part": ["wheel", "spoke", "rim", "frame", "tube", "nipple"],
                      "count": [2, 32, 1, 1, 8, 1]})
need = fv.sql("""
    WITH RECURSIVE need(part, count) AS (
        VALUES ('bike', 25)
        UNION ALL
        SELECT p.part, p.count * need.count FROM parts p JOIN need ON p.whole = need.part
    )
    SELECT part, SUM(count) AS count FROM need GROUP BY part ORDER BY count DESC, part
""", {"parts": parts})
print(need.to_dict())                                    # 1600 spokes, 1600 nipples, 200 tubes, ...
```

Where rows can lead back to themselves, as roads do, write `UNION` instead of `UNION ALL`: it leaves out rows that were there
before, so the search comes to an end. Or count the rounds and stop with `WHERE`.

```python
roads = fv.from_dict({"a": ["Rome", "Oslo", "Lima", "Lima", "Cairo"], "b": ["Oslo", "Lima", "Rome", "Quito", "Rome"]})
reach = fv.sql("""
    WITH RECURSIVE reach(place) AS (SELECT 'Rome' UNION SELECT r.b FROM roads r JOIN reach ON r.a = reach.place)
    SELECT place FROM reach ORDER BY place
""", {"roads": roads})
print(reach.to_dict())                                   # Lima, Oslo, Quito, Rome
```

A round reads only the rows of the other tables that have a partner among the last ones, so a long chain through a large table is
no problem.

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

`cluster.sql(query)` runs a single `SELECT` with inner and left joins on tables spread over a cluster. The other parts above (`WITH`, subqueries, windows, `UNION`,
the other joins, aggregates of `DISTINCT` values) are refused there with a message. See [Clusters](clusters.md).

Next: [Memory limits](memory.md).
