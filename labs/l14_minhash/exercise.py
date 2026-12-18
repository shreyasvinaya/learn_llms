"""Lab L14 exercise: MinHash LSH near-duplicate detection.

Pipeline: word shingles -> MinHash signatures -> LSH banding -> candidate pairs
-> (optional exact Jaccard check) -> union-find clusters -> keep one per cluster.

Fill in every function that raises ``NotImplementedError``. The hash helpers are
given. Run ``LAB_TARGET=exercise uv run pytest tests/labs/test_l14_minhash.py -q``.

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
from collections import defaultdict  # noqa: F401  (handy for buckets and clusters)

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
        The shingle set. Example: ``shingles("The cat sat on", k=3)`` is
        ``{"the cat sat", "cat sat on"}``.
    """
    raise NotImplementedError("TODO: lowercase, split, join each window of k words with ' '")


def jaccard(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity ``|A ∩ B| / |A ∪ B|`` (1.0 for two empty sets)."""
    raise NotImplementedError("TODO: len(a & b) / len(a | b), with the empty-set special case")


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

    Notes
    -----
    Vectorize: hash every shingle into an int64 vector ``x`` of shape ``(n,)``,
    broadcast to ``(n, num_perm)``, take ``% MERSENNE_P``, then ``min(axis=0)``.
    Keep everything int64: the product ``a * x`` fits only because both are < 2^31.
    """
    raise NotImplementedError("TODO: broadcast (a*x + b) % P over shingles, min over axis 0")


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimate Jaccard similarity as the fraction of equal signature slots.

    The estimate is unbiased with standard deviation ``sqrt(J (1 - J) / num_perm)``.
    Return a Python ``float``.
    """
    raise NotImplementedError("TODO: mean of elementwise equality")


def lsh_collision_probability(s: float, bands: int, rows: int) -> float:
    """Probability that two documents with Jaccard ``s`` share at least one band.

    Notes
    -----
    One band of ``r`` rows matches when all ``r`` slots match. Bands are
    independent. Work out P(no band matches) first. With b=20, r=5 and s=0.8 the
    answer is about 0.9996.
    """
    raise NotImplementedError("TODO: 1 - (1 - s^r)^b")


def lsh_threshold(bands: int, rows: int) -> float:
    """Approximate Jaccard where the S-curve is steepest: ``(1 / b) ** (1 / r)``."""
    raise NotImplementedError("TODO: one line")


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

    Raises
    ------
    ValueError
        If ``num_perm != bands * rows``.

    Notes
    -----
    Use a fresh ``dict`` of buckets per band so equal values in *different* bands
    do not collide. ``row.tobytes()`` is a hashable key for a numpy slice.
    """
    raise NotImplementedError("TODO: per band, bucket docs by their band slice, emit pairs")


class UnionFind:
    """Disjoint-set forest with path compression and union by size."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        """Return the root of ``x``, compressing the path on the way.

        Notes
        -----
        Walk up to the root, then walk again and point every node on the path
        straight at the root. An iterative loop avoids Python's recursion limit.
        """
        raise NotImplementedError("TODO: find root, then path compression")

    def union(self, x: int, y: int) -> bool:
        """Merge the sets of ``x`` and ``y``; return ``False`` if already merged.

        Notes
        -----
        Attach the root of the smaller tree under the root of the larger one and
        update ``size`` of the new root.
        """
        raise NotImplementedError("TODO: union by size")


def cluster(n: int, pairs: set[tuple[int, int]]) -> list[list[int]]:
    """Group ``n`` items into connected components of the ``pairs`` graph.

    Returns
    -------
    list[list[int]]
        Each cluster sorted ascending; clusters sorted by their first element.
        Singletons are included. Example: ``cluster(5, {(0, 3), (3, 4)})`` is
        ``[[0, 3, 4], [1], [2]]``.
    """
    raise NotImplementedError("TODO: union every pair, group items by find(i), sort")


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
        Sorted indices of the kept documents (``[]`` for no documents).
    """
    raise NotImplementedError("TODO: chain the functions above")
