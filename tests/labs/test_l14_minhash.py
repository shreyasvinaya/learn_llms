import math
from collections import deque

import numpy as np
import pytest
from conftest import load_lab

impl = load_lab("l14_minhash")
P = impl.MERSENNE_P


def make_pair(n_shared: int, n_only_a: int, n_only_b: int, tag: str = "") -> tuple[set, set]:
    shared = {f"{tag}s{i}" for i in range(n_shared)}
    a = shared | {f"{tag}a{i}" for i in range(n_only_a)}
    b = shared | {f"{tag}b{i}" for i in range(n_only_b)}
    return a, b


def random_doc(rng: np.random.Generator, n_words: int = 200) -> list[str]:
    return [f"w{i}" for i in rng.integers(0, 5000, size=n_words)]


# ---------------------------------------------------------------- shingles / jaccard


def test_shingles() -> None:
    assert impl.shingles("The cat sat on", k=3) == {"the cat sat", "cat sat on"}
    assert impl.shingles("A  b\nC", k=5) == {"a b c"}
    assert impl.shingles("", k=3) == set()
    assert impl.shingles("x y x y x y", k=2) == {"x y", "y x"}
    assert len(impl.shingles(" ".join(str(i) for i in range(10)), k=4)) == 7


def test_jaccard() -> None:
    assert impl.jaccard({"x", "y"}, {"y", "z"}) == pytest.approx(1 / 3)
    assert impl.jaccard(set(), set()) == 1.0
    assert impl.jaccard({"x"}, set()) == 0.0
    a, b = make_pair(30, 35, 35)
    assert impl.jaccard(a, b) == pytest.approx(0.3)


# ---------------------------------------------------------------- signatures


def test_signature_matches_brute_force() -> None:
    a, b = impl.make_hash_params(16, seed=3)
    s = {f"shingle {i}" for i in range(40)}
    sig = impl.minhash_signature(s, a, b)
    assert sig.shape == (16,)
    assert sig.dtype == np.int64
    hashes = [impl.shingle_hash(x) for x in s]
    expected = [
        min((int(ai) * h + int(bi)) % P for h in hashes) for ai, bi in zip(a, b, strict=True)
    ]
    assert sig.tolist() == expected


def test_signature_empty_and_order_invariance() -> None:
    a, b = impl.make_hash_params(8, seed=0)
    assert impl.minhash_signature(set(), a, b).tolist() == [P] * 8
    s1 = impl.shingles("one two three four five six seven", k=2)
    s2 = set(sorted(s1, reverse=True))
    np.testing.assert_array_equal(
        impl.minhash_signature(s1, a, b), impl.minhash_signature(s2, a, b)
    )


def test_estimate_jaccard_basic() -> None:
    assert impl.estimate_jaccard(np.array([1, 2, 3, 4]), np.array([1, 0, 3, 0])) == 0.5
    assert isinstance(impl.estimate_jaccard(np.array([1]), np.array([1])), float)


@pytest.mark.parametrize(
    ("shared", "only_a", "only_b"),
    [(20, 40, 40), (50, 25, 25), (80, 10, 10), (100, 0, 300)],  # J = 0.2, 0.5, 0.8, 0.25
)
def test_estimate_is_unbiased_and_concentrated(shared: int, only_a: int, only_b: int) -> None:
    sa, sb = make_pair(shared, only_a, only_b)
    j = impl.jaccard(sa, sb)
    num_perm, trials = 128, 40
    ests = []
    for seed in range(trials):
        a, b = impl.make_hash_params(num_perm, seed=seed)
        ests.append(
            impl.estimate_jaccard(
                impl.minhash_signature(sa, a, b), impl.minhash_signature(sb, a, b)
            )
        )
    std_one = math.sqrt(j * (1 - j) / num_perm)
    assert abs(np.mean(ests) - j) < 4 * std_one / math.sqrt(trials)
    assert abs(np.std(ests) - std_one) < 0.35 * std_one


# ---------------------------------------------------------------- LSH


def test_collision_probability_values() -> None:
    f = impl.lsh_collision_probability
    assert f(0.0, 20, 5) == 0.0
    assert f(1.0, 20, 5) == pytest.approx(1.0)
    assert f(0.37, 1, 1) == pytest.approx(0.37)
    assert f(0.8, 20, 5) == pytest.approx(1 - (1 - 0.8**5) ** 20)
    assert f(0.5, 4, 2) == pytest.approx(1 - 0.75**4)
    grid = [f(s / 20, 10, 4) for s in range(21)]
    assert all(x < y for x, y in zip(grid, grid[1:], strict=False))


def test_threshold() -> None:
    assert impl.lsh_threshold(20, 5) == pytest.approx(0.05**0.2)
    t = impl.lsh_threshold(50, 8)
    # At the threshold the collision probability is 1 - (1 - 1/b)^b, close to 1 - 1/e.
    assert impl.lsh_collision_probability(t, 50, 8) == pytest.approx(1 - (1 - 1 / 50) ** 50)


def test_candidate_pairs_small() -> None:
    sigs = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4]])
    assert impl.lsh_candidate_pairs(sigs, bands=2, rows=2) == {(0, 1), (0, 2)}
    # Equal values in different bands must not collide.
    swapped = np.array([[1, 2, 3, 4], [3, 4, 1, 2]])
    assert impl.lsh_candidate_pairs(swapped, bands=2, rows=2) == set()
    with pytest.raises(ValueError):
        impl.lsh_candidate_pairs(sigs, bands=3, rows=2)


def test_candidate_pairs_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    bands, rows = 6, 2
    sigs = rng.integers(0, 3, size=(30, bands * rows)).astype(np.int64)
    expected = {
        (i, j)
        for i in range(30)
        for j in range(i + 1, 30)
        if any(
            (sigs[i, k * rows : (k + 1) * rows] == sigs[j, k * rows : (k + 1) * rows]).all()
            for k in range(bands)
        )
    }
    got = impl.lsh_candidate_pairs(sigs, bands, rows)
    assert got == expected
    assert all(i < j for i, j in got)


@pytest.mark.parametrize("shared", [30, 50, 70])  # J = 0.3, 0.5, 0.7 (union of 100)
def test_s_curve_empirical(shared: int) -> None:
    sa, sb = make_pair(shared, (100 - shared) // 2, (100 - shared) // 2, tag="c")
    j = impl.jaccard(sa, sb)
    bands, rows, trials = 10, 4, 400
    hits = 0
    for seed in range(trials):
        a, b = impl.make_hash_params(bands * rows, seed=1000 + seed)
        sigs = np.stack([impl.minhash_signature(sa, a, b), impl.minhash_signature(sb, a, b)])
        hits += impl.lsh_candidate_pairs(sigs, bands, rows) == {(0, 1)}
    p = impl.lsh_collision_probability(j, bands, rows)
    assert abs(hits / trials - p) < 4 * math.sqrt(p * (1 - p) / trials) + 1e-9


# ---------------------------------------------------------------- union-find / clustering


def test_union_find() -> None:
    uf = impl.UnionFind(6)
    assert uf.union(0, 1) is True
    assert uf.union(1, 0) is False
    uf.union(2, 3)
    uf.union(2, 4)
    big_root = uf.find(4)
    uf.union(0, 2)  # size 2 joins size 3: root of the size-3 tree must win
    assert uf.find(0) == big_root
    assert uf.size[big_root] == 5
    assert uf.find(5) == 5


def test_path_compression() -> None:
    uf = impl.UnionFind(5)
    uf.parent = [0, 0, 1, 2, 3]  # a chain 4 -> 3 -> 2 -> 1 -> 0
    assert uf.find(4) == 0
    assert uf.parent == [0, 0, 0, 0, 0]


def test_cluster() -> None:
    assert impl.cluster(5, {(0, 3), (3, 4)}) == [[0, 3, 4], [1], [2]]
    assert impl.cluster(3, set()) == [[0], [1], [2]]
    rng = np.random.default_rng(1)
    n = 60
    pairs = {tuple(sorted(map(int, rng.choice(n, 2, replace=False)))) for _ in range(40)}
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    seen: set[int] = set()
    expected = []
    for s in range(n):
        if s in seen:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u] - seen:
                seen.add(v)
                q.append(v)
        expected.append(sorted(comp))
    assert impl.cluster(n, pairs) == sorted(expected)


# ---------------------------------------------------------------- end to end


def test_dedup_end_to_end() -> None:
    rng = np.random.default_rng(42)
    originals = [random_doc(rng) for _ in range(8)]
    docs = [" ".join(d) for d in originals]
    # near-duplicates: change 2 of 200 words (Jaccard about 0.9 with k=5)
    for src in (0, 3, 3, 5):
        d = list(originals[src])
        for pos in rng.choice(len(d), 2, replace=False):
            d[pos] = "CHANGED"
        docs.append(" ".join(d))
    docs.append(docs[6].upper())  # exact duplicate after lowercasing
    keep = impl.dedup(docs, k=5, bands=20, rows=5, threshold=0.8, seed=0)
    assert keep == list(range(8))
    assert impl.dedup([], k=5) == []


def test_dedup_threshold_rejects_false_positives() -> None:
    rng = np.random.default_rng(7)
    base = random_doc(rng, 300)
    other = list(base)
    for pos in range(0, 300, 12):  # breaks about 40% of the 5-shingles
        other[pos] = "X"
    docs = [" ".join(base), " ".join(other)]
    sa, sb = impl.shingles(docs[0], 5), impl.shingles(docs[1], 5)
    assert 0.3 < impl.jaccard(sa, sb) < 0.8
    # bands=100, rows=1: almost any pair with J > 0 becomes a candidate.
    assert impl.dedup(docs, k=5, bands=100, rows=1, threshold=None) == [0]
    assert impl.dedup(docs, k=5, bands=100, rows=1, threshold=0.8) == [0, 1]
    # The threshold is inclusive: a pair at exactly the threshold is merged.
    j = impl.jaccard(sa, sb)
    assert impl.dedup(docs, k=5, bands=100, rows=1, threshold=j) == [0]
