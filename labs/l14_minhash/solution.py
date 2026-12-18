"""Lab L14 reference: MinHash LSH near-duplicate detection.

Pipeline: word shingles -> MinHash signatures -> LSH banding -> candidate pairs
-> (optional exact Jaccard check) -> union-find clusters -> keep one per cluster.

References
----------
* Broder, 1997, "On the resemblance and containment of documents" (MinHash).
* Leskovec, Rajaraman, Ullman, "Mining of Massive Datasets", Ch. 3 (banding and
  the S-curve ``1 - (1 - s^r)^b``).
* Lee et al., 2022, "Deduplicating Training Data Makes Language Models Better",
  arXiv:2107.06499 (MinHash dedup for LM pretraining).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

# Mersenne prime 2^31 - 1. With x, a, b < P, a * x + b < 2^62 fits in int64.
MERSENNE_P: int = (1 << 31) - 1


def shingle_hash(shingle: str) -> int:
    """Hash a shingle to an integer in ``[0, MERSENNE_P)`` (stable across runs).

    Examples
    --------
    >>> shingle_hash("a b c") == shingle_hash("a b c")
    True
    """
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % MERSENNE_P


def make_hash_params(num_perm: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``num_perm`` universal hash functions ``h(x) = (a x + b) mod P``.

    Parameters
    ----------
    num_perm : int
        Number of hash functions (signature length).
    seed : int, optional
        RNG seed.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``a`` in ``[1, P)`` and ``b`` in ``[0, P)``, both int64 of shape ``(num_perm,)``.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE_P, size=num_perm, dtype=np.int64)
    b = rng.integers(0, MERSENNE_P, size=num_perm, dtype=np.int64)
    return a, b


def shingles(text: str, k: int = 5) -> set[str]:
    """Return the set of word k-shingles of ``text``.

    Text is lowercased and split on whitespace; each shingle is ``k`` consecutive
    words joined by one space. A text with fewer than ``k`` (but at least one)
    words gives a single shingle of all its words; an empty text gives an empty set.

    Parameters
    ----------
    text : str
        Document text.
    k : int, optional
        Shingle size in words.

    Returns
    -------
    set[str]
        The shingle set.

    Examples
    --------
    >>> sorted(shingles("The cat sat on", k=3))
    ['cat sat on', 'the cat sat']
    """
    words = text.lower().split()
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity ``|A ∩ B| / |A ∪ B|`` (1.0 for two empty sets).

    Examples
    --------
    >>> jaccard({"x", "y"}, {"y", "z"})
    0.3333333333333333
    """
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def minhash_signature(shingle_set: set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the MinHash signature of a shingle set.

    ``sig[i] = min over x in S of (a[i] * shingle_hash(x) + b[i]) mod P``. Because
    each ``h_i`` acts like a random permutation, ``P(sig_A[i] == sig_B[i]) ≈ J(A, B)``
    (Broder, 1997).

    Parameters
    ----------
    shingle_set : set[str]
        Shingles of one document.
    a, b : numpy.ndarray
        Hash parameters from ``make_hash_params``.

    Returns
    -------
    numpy.ndarray
        int64 array of shape ``(num_perm,)``. An empty set gives all ``MERSENNE_P``
        (a value no real hash can take).

    Examples
    --------
    >>> a, b = make_hash_params(4, seed=0)
    >>> s = shingles("one two three four five six", k=2)
    >>> bool((minhash_signature(s, a, b) == minhash_signature(set(s), a, b)).all())
    True
    """
    if not shingle_set:
        return np.full(a.shape, MERSENNE_P, dtype=np.int64)
    x = np.array([shingle_hash(s) for s in shingle_set], dtype=np.int64)
    return ((a[None, :] * x[:, None] + b[None, :]) % MERSENNE_P).min(axis=0)


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimate Jaccard similarity as the fraction of equal signature slots.

    The estimate is unbiased with standard deviation ``sqrt(J (1 - J) / num_perm)``.

    Examples
    --------
    >>> estimate_jaccard(np.array([1, 2, 3, 4]), np.array([1, 0, 3, 0]))
    0.5
    """
    return float(np.mean(sig_a == sig_b))


def lsh_collision_probability(s: float, bands: int, rows: int) -> float:
    """Probability that two documents with Jaccard ``s`` share at least one band.

    A band of ``r`` rows matches with probability ``s^r``; with ``b`` independent
    bands the pair becomes a candidate with probability ``1 - (1 - s^r)^b``.

    Examples
    --------
    >>> round(lsh_collision_probability(0.8, bands=20, rows=5), 4)
    0.9996
    """
    return 1.0 - (1.0 - s**rows) ** bands


def lsh_threshold(bands: int, rows: int) -> float:
    """Approximate Jaccard where the S-curve is steepest: ``(1 / b) ** (1 / r)``.

    Examples
    --------
    >>> round(lsh_threshold(20, 5), 3)
    0.549
    """
    return (1.0 / bands) ** (1.0 / rows)


def lsh_candidate_pairs(signatures: np.ndarray, bands: int, rows: int) -> set[tuple[int, int]]:
    """Find candidate pairs with LSH banding.

    Split each signature into ``bands`` consecutive bands of ``rows`` values. Two
    documents are a candidate pair if they are identical in at least one band.
    Hash each band (with its band index) into a bucket; every pair inside a
    bucket is a candidate.

    Parameters
    ----------
    signatures : numpy.ndarray
        Shape ``(n_docs, num_perm)`` with ``num_perm == bands * rows``.
    bands, rows : int
        Banding parameters.

    Returns
    -------
    set[tuple[int, int]]
        Pairs ``(i, j)`` with ``i < j``.

    Examples
    --------
    >>> sigs = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4]])
    >>> sorted(lsh_candidate_pairs(sigs, bands=2, rows=2))
    [(0, 1), (0, 2)]
    """
    n_docs, num_perm = signatures.shape
    if num_perm != bands * rows:
        raise ValueError(f"num_perm={num_perm} != bands*rows={bands * rows}")
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        chunk = signatures[:, band * rows : (band + 1) * rows]
        for doc in range(n_docs):
            buckets[chunk[doc].tobytes()].append(doc)
        for members in buckets.values():
            for x, i in enumerate(members):
                for j in members[x + 1 :]:
                    pairs.add((i, j))
    return pairs


class UnionFind:
    """Disjoint-set forest with path compression and union by size.

    Examples
    --------
    >>> uf = UnionFind(4)
    >>> uf.union(0, 2)
    True
    >>> uf.find(2) == uf.find(0), uf.find(1) == uf.find(0)
    (True, False)
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        """Return the root of ``x``, compressing the path on the way."""
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, x: int, y: int) -> bool:
        """Merge the sets of ``x`` and ``y``; return ``False`` if already merged."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.size[rx] < self.size[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        self.size[rx] += self.size[ry]
        return True


def cluster(n: int, pairs: set[tuple[int, int]]) -> list[list[int]]:
    """Group ``n`` items into connected components of the ``pairs`` graph.

    Returns
    -------
    list[list[int]]
        Each cluster sorted ascending; clusters sorted by their first element.
        Singletons are included.

    Examples
    --------
    >>> cluster(5, {(0, 3), (3, 4)})
    [[0, 3, 4], [1], [2]]
    """
    uf = UnionFind(n)
    for i, j in pairs:
        uf.union(i, j)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return sorted(groups.values())


def dedup(
    docs: list[str],
    k: int = 5,
    bands: int = 20,
    rows: int = 5,
    threshold: float | None = 0.8,
    seed: int = 0,
) -> list[int]:
    """Near-deduplicate ``docs`` and return the indices to keep.

    Steps: shingle, sign with ``bands * rows`` hash functions, find LSH candidate
    pairs, drop candidates whose exact Jaccard is below ``threshold`` (skip this
    check when ``threshold`` is ``None``), cluster with union-find, and keep the
    smallest index of every cluster.

    Parameters
    ----------
    docs : list[str]
        Documents.
    k : int, optional
        Shingle size in words.
    bands, rows : int, optional
        LSH banding parameters.
    threshold : float or None, optional
        Minimum exact Jaccard to confirm a candidate pair.
    seed : int, optional
        Seed for the hash functions.

    Returns
    -------
    list[int]
        Sorted indices of the kept documents.
    """
    if not docs:
        return []
    sets = [shingles(d, k) for d in docs]
    a, b = make_hash_params(bands * rows, seed)
    sigs = np.stack([minhash_signature(s, a, b) for s in sets])
    pairs = lsh_candidate_pairs(sigs, bands, rows)
    if threshold is not None:
        pairs = {(i, j) for i, j in pairs if jaccard(sets[i], sets[j]) >= threshold}
    return [c[0] for c in cluster(len(docs), pairs)]
