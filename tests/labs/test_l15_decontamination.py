import numpy as np
import pytest
from conftest import load_lab

impl = load_lab("l15_decontamination")


def words(rng: np.random.Generator, n: int) -> list[str]:
    return [f"v{i}" for i in rng.integers(0, 20000, size=n)]


def messy(tokens: list[str]) -> str:
    """Re-render tokens with different case and punctuation (same normalized tokens)."""
    out = []
    for i, t in enumerate(tokens):
        t = t.upper() if i % 3 == 0 else t
        out.append(t + ("," if i % 4 == 1 else "") + (" -" if i % 7 == 2 else ""))
    return "  ".join(out) + "?!"


# ---------------------------------------------------------------- tokens / index


def test_normalize_tokens() -> None:
    assert impl.normalize_tokens("Hello, WORLD! It's ２０２６.") == [
        "hello",
        "world",
        "it",
        "s",
        "2026",
    ]
    assert impl.normalize_tokens("A-b\n\tc...") == ["a", "b", "c"]
    assert impl.normalize_tokens("Straße") == ["strasse"]  # casefold, not lower
    assert impl.normalize_tokens(" ,;! ") == []


def test_build_index_basic() -> None:
    idx = impl.build_index({"q1": "a b c d", "q2": "x y", "q3": "?!"}, n=3)
    assert idx.n == 3
    assert idx.table == {("a", "b", "c"): {"q1"}, ("b", "c", "d"): {"q1"}, ("x", "y"): {"q2"}}
    assert idx.item_sizes == {"q1": 2, "q2": 1}
    assert idx.lengths() == {2, 3}


def test_build_index_distinct_and_shared() -> None:
    idx = impl.build_index({"q1": "a b a b a b", "q2": "c a b a"}, n=3)
    # q1 3-grams: (a b a), (b a b) distinct; q2: (c a b), (a b a)
    assert idx.table[("a", "b", "a")] == {"q1", "q2"}
    assert idx.item_sizes == {"q1": 2, "q2": 2}


def test_build_index_prunes_template_ngrams() -> None:
    template = "which of the following statements is true about"
    items = {f"q{i}": f"{template} topic{i} answer{i} detail{i}" for i in range(5)}
    full = impl.build_index(items, n=4)
    assert full.table[("which", "of", "the", "following")] == set(items)
    assert full.item_sizes["q0"] == 8  # 11 tokens -> 8 four-grams
    pruned = impl.build_index(items, n=4, max_items_per_ngram=2)
    assert ("which", "of", "the", "following") not in pruned.table
    # Only 4-grams touching the unique tail survive: 3 of them.
    assert pruned.item_sizes == {f"q{i}": 3 for i in range(5)}
    assert all(len(s) <= 2 for s in pruned.table.values())


def test_build_index_prune_limit_is_inclusive() -> None:
    items = {"q1": "a b c x", "q2": "a b c y", "q3": "a b c z"}
    idx = impl.build_index(items, n=3, max_items_per_ngram=3)  # (a b c) in exactly 3 items
    assert idx.table[("a", "b", "c")] == {"q1", "q2", "q3"}
    assert ("a", "b", "c") not in impl.build_index(items, n=3, max_items_per_ngram=2).table


# ---------------------------------------------------------------- overlap


def test_find_overlaps_hand_computed() -> None:
    idx = impl.build_index({"q1": "a b c d"}, n=3)
    assert impl.find_overlaps("Z A, B C z", idx) == {"q1": 0.5}
    assert impl.find_overlaps("a b c d", idx) == {"q1": 1.0}
    assert impl.find_overlaps("a b x c d", idx) == {}
    # Repeating the same n-gram does not raise the overlap.
    assert impl.find_overlaps("a b c a b c a b c", idx) == {"q1": 0.5}


def test_find_overlaps_partial_fraction() -> None:
    rng = np.random.default_rng(0)
    item = words(rng, 30)
    idx = impl.build_index({"item": " ".join(item)}, n=13)
    assert idx.item_sizes["item"] == 18
    doc = words(rng, 50) + item[:20] + words(rng, 50)
    assert impl.find_overlaps(" ".join(doc), idx) == {"item": pytest.approx(8 / 18)}
    doc12 = words(rng, 50) + item[5:17] + words(rng, 50)  # only 12 tokens: no 13-gram
    assert impl.find_overlaps(" ".join(doc12), idx) == {}


def test_find_overlaps_short_items_and_mixed_lengths() -> None:
    idx = impl.build_index({"short": "Paris is the capital", "long": " ".join("abcdefgh")}, n=5)
    assert idx.lengths() == {4, 5}
    hits = impl.find_overlaps("Fact: PARIS is the capital! Also a b c d e f.", idx)
    assert hits == {"short": 1.0, "long": pytest.approx(2 / 4)}


# ---------------------------------------------------------------- decontamination


@pytest.fixture(scope="module")
def planted() -> tuple[dict[str, str], dict[str, str]]:
    rng = np.random.default_rng(123)
    items = {f"bench-{i}": " ".join(words(rng, 40)) for i in range(10)}
    docs = {f"doc-{i:03d}": " ".join(words(rng, 300)) for i in range(60)}
    plan = {"doc-003": "bench-2", "doc-017": "bench-5", "doc-040": "bench-2"}
    for doc_id, item_id in plan.items():
        toks = docs[doc_id].split()
        docs[doc_id] = (
            " ".join(toks[:100]) + " " + messy(items[item_id].split()) + " " + " ".join(toks[100:])
        )
    # doc-050 leaks only the first 16 tokens of bench-7: 4 of its 28 13-grams.
    toks = docs["doc-050"].split()
    docs["doc-050"] = " ".join(toks[:10] + items["bench-7"].split()[:16] + toks[10:])
    # doc-051 leaks 12 tokens: below n, must not be detected.
    toks = docs["doc-051"].split()
    docs["doc-051"] = " ".join(toks[:10] + items["bench-8"].split()[5:17] + toks[10:])
    return items, docs


def test_decontaminate_finds_planted(planted: tuple[dict[str, str], dict[str, str]]) -> None:
    items, docs = planted
    idx = impl.build_index(items, n=13)
    kept, report = impl.decontaminate(docs, idx)
    assert report.n_docs == 60
    assert set(report.removed) == {"doc-003", "doc-017", "doc-040", "doc-050"}
    assert report.removed["doc-003"] == {"bench-2": 1.0}
    assert report.removed["doc-017"] == {"bench-5": 1.0}
    assert report.removed["doc-050"] == {"bench-7": pytest.approx(4 / 28)}
    assert report.contaminated_items == {
        "bench-2": ["doc-003", "doc-040"],
        "bench-5": ["doc-017"],
        "bench-7": ["doc-050"],
    }
    assert list(kept) == [d for d in docs if d not in report.removed]
    assert all(kept[d] == docs[d] for d in kept)
    assert "removed 4" in report.summary()


def test_decontaminate_min_overlap(planted: tuple[dict[str, str], dict[str, str]]) -> None:
    items, docs = planted
    idx = impl.build_index(items, n=13)
    kept, report = impl.decontaminate(docs, idx, min_overlap=0.5)
    assert set(report.removed) == {"doc-003", "doc-017", "doc-040"}
    assert "doc-050" in kept
    assert "bench-7" not in report.contaminated_items


def test_decontaminate_clean_corpus() -> None:
    rng = np.random.default_rng(5)
    items = {f"b{i}": " ".join(words(rng, 30)) for i in range(5)}
    docs = {f"d{i}": " ".join(words(rng, 200)) for i in range(20)}
    kept, report = impl.decontaminate(docs, impl.build_index(items, n=13))
    assert kept == docs
    assert report.removed == {} and report.contaminated_items == {}


def test_decontaminate_min_overlap_boundary_and_report() -> None:
    idx = impl.build_index({"q1": "a b c d", "q2": "p q r s t u"}, n=3)
    # "zz" and "aa" docs out of id order; both hit q1 fully and q2 at 1/4.
    docs = {"zz": "a b c d and p q r", "mid": "a b c only", "aa": "p q r then a b c d"}
    kept, report = impl.decontaminate(docs, idx, min_overlap=0.5)
    # Overlap exactly 0.5 ("mid" holds 1 of the 2 q1 3-grams) is removed.
    assert report.removed["mid"] == {"q1": 0.5}
    # Items below min_overlap are not reported, even for removed docs.
    assert report.removed["zz"] == {"q1": 1.0}
    assert report.removed["aa"] == {"q1": 1.0}
    assert report.contaminated_items == {"q1": ["aa", "mid", "zz"]}
    assert kept == {}
