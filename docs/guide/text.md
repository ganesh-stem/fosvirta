# Text: search and duplicates

`fosvirta.text` finds things in many texts.

## Search by words

`SearchIndex` finds the texts that fit some words best. Rare words count more than common ones, and long texts get no advantage from their length (BM25).

```python
import numpy as np
import fosvirta as fv
text = fv.text

notes = [
    "The drone lands on the Moon.",
    "Snow on the landing site: the drone waits.",
    "A ship rolls in waves of 3 m.",
    "Waves of 6 m: the ship turns back.",
]
index = text.SearchIndex(notes)
score, row = index.search("ship waves", count=3)
for s, r in zip(score, row):
    if r >= 0:
        print(round(float(s), 2), notes[r])
```

Give `search` a list of questions and it answers them all at once. A row of -1 means that no other text has any of the words. Words are runs of
letters and digits; upper and lower case are the same for the letters a to z. There is no stemming: "landing" does not find "lands".
To search by meaning, turn the texts into vectors with a language model and give them to [`ml.VectorIndex`](ml.md#the-nearest-of-many-vectors).

## Nearly the same

Collections from the web are full of copies with a changed line. Models that train on them learn the copies by heart, and tests on them flatter.
`near_duplicates` finds them:

```python
pages = ["to be or not to be that is the question", "To be, or not to be: that is the question!", "all the world is a stage"]
first = text.near_duplicates(pages, similarity=0.8, words=5)
keep = first == np.arange(len(pages))
print(first, [p for p, k in zip(pages, keep) if k])
```

Two texts are nearly the same if they share at least 80% of their groups of five consecutive words. Likely pairs are found by hashing and then compared
exactly, so nothing is called a copy that isn't; of the real pairs at least 99.5% are found.

| What | Time |
|---|---|
| Index of 100,000 texts of 80 words | 0.22 s; bm25s 7.5 s |
| 1000 questions of 5 words | 0.06 s; bm25s 0.97 s |
| Copies among 105,000 texts of 80 words | 0.15 s |

Measured on a laptop with 12 threads; the scores are the same as those of bm25s.
