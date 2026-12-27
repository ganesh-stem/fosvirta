# Memory limits

Table data stays in RAM up to a **memory limit**. Beyond it, data is written to **spill files** on disk and read back
when an operation needs it. Tables larger than the memory therefore still work, and results do not change.

The default limit is half of the RAM, or the `FOSVIRTA_MEMORY_LIMIT` environment variable if it is set.

```python
import time
import numpy as np
import fosvirta as fv

rng = np.random.default_rng(0)
with open("big.csv", "w") as f:
    f.write("a,b,c\n")
    np.savetxt(f, rng.normal(size=(500_000, 3)), delimiter=",", fmt="%.6f")

t = fv.read_csv("big.csv")
time.sleep(0.5)                          # data can be moved to disk a moment after it is written
before = fv.memory_stats()
fv.set_memory_limit(before["ram_bytes"] // 4)
for _ in range(50):                      # data moves to disk in the background
    s = fv.memory_stats()
    if s["ram_bytes"] <= s["limit_bytes"]:
        break
    time.sleep(0.1)
print(f"in RAM {s['ram_bytes'] >> 20} MB, on disk {s['disk_bytes'] >> 20} MB, limit {s['limit_bytes'] >> 20} MB")

print(t.stats("a"))                      # spilled columns are read back as needed
fv.set_memory_limit(None)                # no limit
```

## Functions

| Function | |
|---|---|
| `fv.set_memory_limit(limit)` | bytes (an int), a string such as `"8GB"`, `"512MB"` or `"60%"` (of the RAM), or `None` / `"off"` for no limit |
| `fv.memory_limit()` | the current limit in bytes (0 = no limit) |
| `fv.memory_stats()` | a dict with `ram_bytes`, `disk_bytes`, `limit_bytes` and the spill directory |
| `fv.set_spill_dir(path)` | where spill files go; a private folder `fosvirta-spill-<user>` is made inside |

Without `set_spill_dir`, spill files go to `FOSVIRTA_SPILL_DIR`, else to the system's folder for temporary files (Windows: `TEMP`;
Linux: `TMPDIR`, else `/var/tmp`, else `/tmp`). Folders on RAM-backed file systems (tmpfs) are skipped, since spilling to them
would save no memory. On Windows, tables that were in RAM before go to the system's page file, which must be switched on (it is
unless you changed that).

## How it works

- Data is moved to disk in whole column buffers, **oldest written first**, by a background thread.
- Only buffers of 32 KB and more are tracked; tiny ones stay in memory.
- Data written in the last moment (about 0.2 s) is not moved yet, so a table being built is not written out at once.
- CSV files that are large next to the limit are read in batches big enough to be moved out.
- Spill files are anonymous: they have no name on disk and vanish when the data is freed or the process ends, even
  after a crash.
- **Sorts, joins and group-bys** also work under the limit: a sort writes sorted runs to disk and merges them; joins and
  group-bys spill partitions they cannot hold.
- **Forked processes** (`multiprocessing`) read what was on disk before the fork together, and each writes to files of its
  own from then on. Every process has the limit for itself.

Neural networks can train on a spilled table without loading it into one array: see
[Training on a table larger than memory](nn.md#training-on-a-table-larger-than-memory).

Next: [Machine learning](ml.md).
