"""Lab L15 exercise: benchmark decontamination with an n-gram index.

Index every benchmark item by its word n-grams, scan training documents for
shared n-grams, and drop documents that overlap a benchmark item.

Fill in every function that raises ``NotImplementedError``. ``ngrams`` and the two
dataclasses are given. Run
``LAB_TARGET=exercise uv run pytest tests/labs/test_l15_decontamination.py -q``.

References
----------
* Brown et al., 2020, "Language Models are Few-Shot Learners", arXiv:2005.14165,
  Appendix C (13-gram overlap, lowercase, punctuation-free tokens; frequent
  n-grams ignored).
* Touvron et al., 2023, "Llama 2", arXiv:2307.09288, Appendix A.6 (token-level
  overlap fraction per benchmark item to label "clean" and "dirty" subsets).
"""

from __future__ import annotations

import re  # noqa: F401
import unicodedata  # noqa: F401
from collections import defaultdict  # noqa: F401
from dataclasses import dataclass, field


def normalize_tokens(text: str) -> list[str]:
    r"""Lowercase, NFKC-normalize and split text into alphanumeric word tokens.

    Punctuation and whitespace only separate tokens, so ``"Hello, World!"`` and
    ``"hello world"`` give the same tokens.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    list[str]
        Tokens: maximal runs of word characters (``\w``) after ``casefold``.

    Notes
    -----
    ``unicodedata.normalize`` folds full-width digits; ``str.casefold`` is a
    stronger ``lower``. One ``re.findall`` call does the split.

    Examples
    --------
    >>> normalize_tokens("Hello, WORLD! It's ２０２６.")
    ['hello', 'world', 'it', 's', '2026']
    """
    raise NotImplementedError(
        "TODO: NFKC normalize, casefold, then re.findall a word-character pattern"
    )


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Return all contiguous n-grams of ``tokens`` (empty if fewer than ``n``)."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


@dataclass
class BenchmarkIndex:
    """N-gram index over benchmark items.

    Attributes
    ----------
    n : int
        Nominal n-gram length. Items shorter than ``n`` tokens are indexed by one
        n-gram of their full length.
    table : dict[tuple[str, ...], set[str]]
        N-gram -> ids of the items that contain it.
    item_sizes : dict[str, int]
        Item id -> number of distinct n-grams of the item that are in ``table``.
        Items with no indexed n-gram are absent.
    """

    n: int
    table: dict[tuple[str, ...], set[str]] = field(default_factory=dict)
    item_sizes: dict[str, int] = field(default_factory=dict)

    def lengths(self) -> set[int]:
        """Return the distinct n-gram lengths stored in ``table``."""
        return {len(g) for g in self.table}


@dataclass
class RemovalReport:
    """What ``decontaminate`` removed and why.

    Attributes
    ----------
    n_docs : int
        Number of documents scanned.
    removed : dict[str, dict[str, float]]
        Removed doc id -> {item id: overlap fraction} for the items that caused it.
    contaminated_items : dict[str, list[str]]
        Item id -> sorted ids of removed docs that contain it.
    """

    n_docs: int
    removed: dict[str, dict[str, float]]
    contaminated_items: dict[str, list[str]]

    def summary(self) -> str:
        """Return a short human-readable summary."""
        lines = [
            f"scanned {self.n_docs} docs, removed {len(self.removed)}, "
            f"contaminated items {len(self.contaminated_items)}"
        ]
        for item, docs in sorted(self.contaminated_items.items()):
            lines.append(f"  {item}: {', '.join(docs)}")
        return "\n".join(lines)


def build_index(
    items: dict[str, str], n: int = 13, max_items_per_ngram: int | None = None
) -> BenchmarkIndex:
    """Build an n-gram index over benchmark items.

    Each item is tokenized with ``normalize_tokens``. An item with at least ``n``
    tokens contributes its distinct n-grams; a shorter, non-empty item contributes
    one n-gram made of all its tokens; an empty item contributes nothing.

    If ``max_items_per_ngram`` is set, n-grams found in more than that many items
    are dropped: they are shared templates (e.g. "which of the following is
    true"), not leaked answers. GPT-3 (Brown et al., 2020, App. C) pruned on the
    other side: it ignored 13-grams that matched more than 10 training documents.
    ``item_sizes`` counts what is left.

    Parameters
    ----------
    items : dict[str, str]
        Item id -> item text (question plus answer).
    n : int, optional
        N-gram length; GPT-3 used 13.
    max_items_per_ngram : int or None, optional
        Drop n-grams shared by more than this many items.

    Returns
    -------
    BenchmarkIndex
        The index.

    Notes
    -----
    Use ``ngrams(toks, min(n, len(toks)))``. Prune *before* counting
    ``item_sizes``, and leave items with zero surviving n-grams out of it.

    Examples
    --------
    >>> idx = build_index({"q1": "a b c d", "q2": "x y"}, n=3)
    >>> sorted(idx.table), idx.item_sizes
    ([('a', 'b', 'c'), ('b', 'c', 'd'), ('x', 'y')], {'q1': 2, 'q2': 1})
    """
    raise NotImplementedError(
        "TODO: tokenize items, add n-grams to a defaultdict(set), prune, count sizes"
    )


def find_overlaps(text: str, index: BenchmarkIndex) -> dict[str, float]:
    """Find benchmark items that share n-grams with a training document.

    For every item with at least one shared n-gram, the overlap is
    ``(# distinct indexed n-grams of the item found in the text) / item_sizes[item]``.

    Parameters
    ----------
    text : str
        Training document.
    index : BenchmarkIndex
        Index from ``build_index``.

    Returns
    -------
    dict[str, float]
        Item id -> overlap fraction in (0, 1]. Items with no match are absent.

    Notes
    -----
    Short items are indexed with shorter n-grams, so loop over
    ``index.lengths()``. Count *distinct* matched n-grams per item: a set per item.

    Examples
    --------
    >>> idx = build_index({"q1": "a b c d"}, n=3)
    >>> find_overlaps("Z A, B C z", idx)
    {'q1': 0.5}
    """
    raise NotImplementedError(
        "TODO: slide windows of every indexed length over the doc tokens, collect matches"
    )


def decontaminate(
    docs: dict[str, str], index: BenchmarkIndex, min_overlap: float = 0.0
) -> tuple[dict[str, str], RemovalReport]:
    """Remove training documents that overlap benchmark items.

    A document is removed if some item has overlap ``>= min_overlap`` with it
    (only items with at least one shared n-gram count, so ``min_overlap=0``
    removes a doc on any single shared n-gram). GPT-3 tried that first and gave
    it up because it removed too many long documents such as books; it cut out the
    matched spans instead (see the README stretch goals).

    Parameters
    ----------
    docs : dict[str, str]
        Doc id -> text.
    index : BenchmarkIndex
        Benchmark index.
    min_overlap : float, optional
        Overlap fraction an item needs to trigger removal.

    Returns
    -------
    tuple[dict[str, str], RemovalReport]
        The kept docs (same order as the input) and the removal report. The
        report lists, per removed doc, only items with overlap ``>= min_overlap``.

    Notes
    -----
    ``contaminated_items`` maps each item to the sorted ids of the removed docs
    that hit it. Items below ``min_overlap`` do not appear anywhere in the report.
    """
    raise NotImplementedError(
        "TODO: call find_overlaps per doc, keep hits >= min_overlap, fill the report"
    )
