# fosvirta.text

Search by words in many texts, and texts that are nearly the same.

```python
from fosvirta import text
```

| name | summary |
|---|---|
| [`SearchIndex`](#searchindex) | Finds the texts that fit some words best (BM25). |
| [`near_duplicates`](#near_duplicates) | For each text the row of the first one that is nearly the same, or its own row: `first == np.arange(len(texts))` says which to keep. |

## SearchIndex

```python
SearchIndex(texts: object, k1: float = 1.5, b: float = 0.75, threads: int = 0) -> None
```

Finds the texts that fit some words best (BM25). Words are runs of letters and digits; upper and lower case are the same (for ASCII letters).
k1: how soon a word that comes again counts no more. b: how much long texts are held back, 0 to 1.

**Attributes**

| name | type | description |
|---|---|---|
| `words` |  | How many different words the texts have. |

### SearchIndex.search

```python
search(queries: object, count: int = 10, threads: int = 0) -> tuple
```

(scores, rows) of the `count` best texts for one question or for each of a list; row -1: no other text has any of the words.

## near_duplicates

```python
near_duplicates(texts: object, similarity: float = 0.8, words: int = 5, seed: int = 0, threads: int = 0) -> object
```

For each text the row of the first one that is nearly the same, or its own row: `first == np.arange(len(texts))` says which to keep. Two texts are nearly the same if they share at
least `similarity` of their groups of `words` consecutive words (Jaccard); a chain of such pairs is one group. Before you train on texts: copies are learned by heart.
