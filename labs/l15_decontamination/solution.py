"""Lab L15 reference: benchmark decontamination with an n-gram index.

Index every benchmark item by its word n-grams, scan training documents for
shared n-grams, and drop documents that overlap a benchmark item.

References
----------
* Brown et al., 2020, "Language Models are Few-Shot Learners", arXiv:2005.14165,
  Appendix C (13-gram overlap, lowercase, punctuation-free tokens; frequent
  n-grams ignored).
* Touvron et al., 2023, "Llama 2", arXiv:2307.09288, Appendix A.6 (token-level
  overlap fraction per benchmark item to label "clean" and "dirty" subsets).
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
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

    Examples
    --------
    >>> normalize_tokens("Hello, WORLD! It's ２０２６.")
    ['hello', 'world', 'it', 's', '2026']
    """
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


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

    Examples
    --------
    >>> idx = build_index({"q1": "a b c d", "q2": "x y"}, n=3)
    >>> sorted(idx.table), idx.item_sizes
    ([('a', 'b', 'c'), ('b', 'c', 'd'), ('x', 'y')], {'q1': 2, 'q2': 1})
    """
    table: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for item_id, text in items.items():
        toks = normalize_tokens(text)
        if toks:
            for g in ngrams(toks, min(n, len(toks))):
                table[g].add(item_id)
    if max_items_per_ngram is not None:
        table = defaultdict(set, {g: s for g, s in table.items() if len(s) <= max_items_per_ngram})
    sizes: dict[str, int] = defaultdict(int)
    for ids in table.values():
        for item_id in ids:
            sizes[item_id] += 1
    return BenchmarkIndex(n=n, table=dict(table), item_sizes=dict(sizes))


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

    Examples
    --------
    >>> idx = build_index({"q1": "a b c d"}, n=3)
    >>> find_overlaps("Z A, B C z", idx)
    {'q1': 0.5}
    """
    toks = normalize_tokens(text)
    matched: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for length in index.lengths():
        for g in set(ngrams(toks, length)):
            for item_id in index.table.get(g, ()):
                matched[item_id].add(g)
    return {item: len(gs) / index.item_sizes[item] for item, gs in matched.items()}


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
    """
    kept: dict[str, str] = {}
    removed: dict[str, dict[str, float]] = {}
    by_item: dict[str, list[str]] = defaultdict(list)
    for doc_id, text in docs.items():
        hits = {k: v for k, v in find_overlaps(text, index).items() if v >= min_overlap}
        if hits:
            removed[doc_id] = hits
            for item_id in hits:
                by_item[item_id].append(doc_id)
        else:
            kept[doc_id] = text
    items = {k: sorted(v) for k, v in by_item.items()}
    return kept, RemovalReport(n_docs=len(docs), removed=removed, contaminated_items=items)
