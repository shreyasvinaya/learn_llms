from conftest import load_lab

impl = load_lab("l22_eval_harness")

import itertools  # noqa: E402
import math  # noqa: E402
import zlib  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

METHODS = ("sum", "mean_token", "per_char")
CORPUS = impl.builtin_corpus()
ITEMS = impl.builtin_items()
LM = impl.CharNGramLM(CORPUS)
CLOZE = impl.DEFAULT_TEMPLATES[0]


def table_scorer(table: dict[str, list[float]]) -> impl.Scorer:
    """A fake scorer: per-token log-probs looked up by continuation."""
    return lambda ctx, cont: list(table[cont])


def hash_scorer(ctx: str, cont: str) -> list[float]:
    """A deterministic fake scorer whose scores depend on context and tokens."""
    out = []
    for tok in impl.tokenize(cont):
        h = zlib.crc32(f"{ctx}|{tok}".encode())
        out.append(-0.1 - 5.0 * (h % 10_000) / 10_000)
    return out


def ref_scores(scorer: impl.Scorer, ctx: str, conts: list[str]) -> dict[str, list[float]]:
    sums = [sum(scorer(ctx, c)) for c in conts]
    return {
        "sum": sums,
        "mean_token": [s / len(scorer(ctx, c)) for s, c in zip(sums, conts, strict=True)],
        "per_char": [s / len(c.lstrip()) for s, c in zip(sums, conts, strict=True)],
    }


def ref_accuracy(scorer: impl.Scorer, items: list, method: str, template: Any) -> float:
    hits = 0
    for it in items:
        ctx, conts = template.render(it)
        hits += int(np.argmax(ref_scores(scorer, ctx, conts)[method])) == it.answer
    return hits / len(items)


# ---------------------------------------------------------------- provided model


def test_char_lm_is_a_distribution() -> None:
    for hist in ["", "Q", "the quick bro", "zzzz~~"]:
        total = sum(math.exp(LM.char_logprob(hist, ch)) for ch in LM.VOCAB)
        assert total == pytest.approx(1.0, abs=1e-9)
    ctx, cont = "Question: what?", " the  red planet"
    lps = LM(ctx, cont)
    assert len(lps) == len(impl.tokenize(cont)) == 3
    chain = sum(LM.char_logprob(ctx + cont[:i], cont[i]) for i in range(len(cont)))
    assert sum(lps) == pytest.approx(chain, rel=1e-12)


def test_char_lm_short_history_is_padded_with_spaces() -> None:
    # A history shorter than order - 1 is left-padded: "abc" acts like " abc".
    lm = impl.CharNGramLM(["xx abcd abcd abcd"], order=5)
    assert lm.char_logprob("abc", "d") == pytest.approx(lm.char_logprob("zz abc", "d"))
    assert lm.char_logprob("abc", "d") > lm.char_logprob("   c", "d") + 0.1  # not just "c"


# ---------------------------------------------------------------- part 1: MC scoring


def test_mc_scores_hand_values() -> None:
    scorer = table_scorer({" a": [-1.0], " bb cc": [-2.0, -4.0]})
    got = impl.mc_scores(scorer, "Q:", [" a", " bb cc"])
    assert set(got) == set(METHODS)
    assert got["sum"] == pytest.approx([-1.0, -6.0])
    assert got["mean_token"] == pytest.approx([-1.0, -3.0])
    # per_char divides by the option text without the leading space, as
    # lm-evaluation-harness acc_norm does: len("a") = 1, len("bb cc") = 5.
    assert got["per_char"] == pytest.approx([-1.0, -1.2])


def test_three_normalizations_pick_three_different_options() -> None:
    # A crafted item where length bias matters: each method picks a different option.
    table = {
        " Paris": [-2.0],  # sum -2.0 (best),  mean -2.0, per char -0.4
        " the capital city of France": [-0.5] * 5,  # sum -2.5, mean -0.5, per char -0.096 (best)
        " a b c": [-0.7] * 3,  # sum -2.1, mean -0.7, per char -0.42
        " x y z w v u t": [-0.4] * 7,  # sum -2.8, mean -0.4 (best), per char -0.215
    }
    conts = list(table)
    scorer = table_scorer(table)
    assert impl.mc_predict(scorer, "Q:", conts, "sum") == 0
    assert impl.mc_predict(scorer, "Q:", conts, "per_char") == 1
    assert impl.mc_predict(scorer, "Q:", conts, "mean_token") == 3


def test_length_bias_with_the_toy_model() -> None:
    # The model memorized "A thermometer." but a short wrong option still has the
    # highest total log-prob; per-character normalization fixes the choice.
    item = next(it for it in ITEMS if it.id == "leak08")
    ctx, conts = CLOZE.render(item)
    assert impl.mc_predict(LM, ctx, conts, "sum") != item.answer
    assert impl.mc_predict(LM, ctx, conts, "per_char") == item.answer
    acc_sum = impl.mc_accuracy(LM, ITEMS, "sum", CLOZE)
    acc_char = impl.mc_accuracy(LM, ITEMS, "per_char", CLOZE)
    assert acc_sum == pytest.approx(ref_accuracy(LM, ITEMS, "sum", CLOZE))
    assert acc_char == pytest.approx(ref_accuracy(LM, ITEMS, "per_char", CLOZE))
    assert acc_char > acc_sum + 0.15


def test_mc_scores_match_reference_on_real_items() -> None:
    for item in ITEMS:
        for template in impl.DEFAULT_TEMPLATES[:3]:
            ctx, conts = template.render(item)
            got = impl.mc_scores(LM, ctx, conts)
            ref = ref_scores(LM, ctx, conts)
            for m in METHODS:
                assert got[m] == pytest.approx(ref[m], rel=1e-12)


def test_mc_predict_ties_and_bad_method() -> None:
    scorer = table_scorer({" a": [-1.0], " b": [-1.0], " c": [-3.0]})
    assert impl.mc_predict(scorer, "Q:", [" c", " a", " b"], "sum") == 1
    with pytest.raises(ValueError):
        impl.mc_predict(scorer, "Q:", [" a"], "acc_norm")


def test_mc_correct_matches_reference() -> None:
    for template in impl.DEFAULT_TEMPLATES:
        for m in METHODS:
            got = impl.mc_correct(hash_scorer, ITEMS, m, template)
            assert isinstance(got, np.ndarray) and got.shape == (len(ITEMS),)
            assert set(np.unique(got)) <= {0.0, 1.0}
            assert float(got.mean()) == pytest.approx(ref_accuracy(hash_scorer, ITEMS, m, template))


# ---------------------------------------------------------------- part 2: pass@k


def brute_force(n: int, c: int, k: int, all_correct: bool) -> float:
    samples = [1] * c + [0] * (n - c)
    subsets = list(itertools.combinations(samples, k))
    agg = all if all_correct else any
    return sum(agg(s) for s in subsets) / len(subsets)


def test_pass_at_k_matches_brute_force() -> None:
    for n in range(1, 8):
        for c in range(n + 1):
            for k in range(1, n + 1):
                got = impl.pass_at_k(n, c, k)
                assert isinstance(got, float)
                assert got == pytest.approx(brute_force(n, c, k, False), abs=1e-12), (n, c, k)


def test_pass_hat_k_matches_brute_force() -> None:
    for n in range(1, 8):
        for c in range(n + 1):
            for k in range(1, n + 1):
                got = impl.pass_hat_k(n, c, k)
                assert got == pytest.approx(brute_force(n, c, k, True), abs=1e-12), (n, c, k)


def test_pass_at_k_is_unbiased() -> None:
    # E[estimate] over c ~ Binomial(n, p) must equal the true pass@k = 1 - (1-p)^k.
    # The plug-in estimate 1 - (1 - c/n)^k fails this.
    n, p = 12, 0.3
    for k in (1, 2, 5, 12):
        expect = sum(
            math.comb(n, c) * p**c * (1 - p) ** (n - c) * impl.pass_at_k(n, c, k)
            for c in range(n + 1)
        )
        assert expect == pytest.approx(1 - (1 - p) ** k, abs=1e-12)


def test_pass_at_k_edge_cases_and_lesson_values() -> None:
    assert impl.pass_at_k(10, 0, 3) == 0.0
    assert impl.pass_at_k(10, 8, 3) == 1.0  # n - c < k: every 3-subset has a correct one
    assert impl.pass_at_k(10, 10, 10) == 1.0
    assert impl.pass_at_k(20, 5, 1) == pytest.approx(0.25)
    assert impl.pass_at_k(20, 5, 5) == pytest.approx(1 - 3003 / 15504)
    assert impl.pass_hat_k(20, 15, 4) == pytest.approx(1365 / 4845)
    assert impl.pass_hat_k(10, 2, 3) == 0.0
    for bad in [(10, 3, 0), (10, 3, 11), (10, 11, 2), (10, -1, 2)]:
        with pytest.raises(ValueError):
            impl.pass_at_k(*bad)


def test_pass_at_k_large_n() -> None:
    for n, c, k in [(5000, 37, 1000), (4000, 1, 1), (3000, 2990, 5), (6000, 3, 200)]:
        exact = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
        got = impl.pass_at_k(n, c, k)
        assert isinstance(got, float)
        assert got == pytest.approx(float(exact), rel=1e-9, abs=1e-12)
    # monotone in k and in c
    ks = [impl.pass_at_k(200, 7, k) for k in range(1, 201)]
    assert all(b >= a - 1e-15 for a, b in itertools.pairwise(ks))
    cs = [impl.pass_at_k(200, c, 10) for c in range(201)]
    assert all(b >= a - 1e-15 for a, b in itertools.pairwise(cs))


# ---------------------------------------------------------------- part 3: error bars


def test_standard_error() -> None:
    assert impl.standard_error(0.6, 198) == pytest.approx(0.0348, abs=5e-5)
    assert 1.96 * impl.standard_error(0.5, 30) == pytest.approx(0.179, abs=5e-4)
    assert impl.standard_error(0.0, 10) == 0.0
    assert impl.standard_error(1.0, 10) == 0.0
    for p, n in [(1.2, 10), (-0.1, 10), (0.5, 0)]:
        with pytest.raises(ValueError):
            impl.standard_error(p, n)


def test_bootstrap_ci_basic() -> None:
    assert impl.bootstrap_ci(np.ones(50)) == (1.0, 1.0)
    x = (np.random.default_rng(1).random(300) < 0.6).astype(float)
    lo, hi = impl.bootstrap_ci(x, n_boot=500, seed=3)
    assert isinstance(lo, float) and isinstance(hi, float)
    assert lo < x.mean() < hi
    assert (lo, hi) == impl.bootstrap_ci(x, n_boot=500, seed=3)  # seeded
    lo90, hi90 = impl.bootstrap_ci(x, n_boot=2000, alpha=0.10, seed=3)
    lo95, hi95 = impl.bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=3)
    assert hi90 - lo90 < hi95 - lo95


def test_bootstrap_ci_width_matches_normal_approximation() -> None:
    x = (np.random.default_rng(2).random(2000) < 0.7).astype(float)
    lo, hi = impl.bootstrap_ci(x, n_boot=4000, seed=0)
    se = impl.standard_error(float(x.mean()), len(x))
    assert (hi - lo) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.07)


def test_bootstrap_ci_coverage() -> None:
    # Repeat the experiment: the 95% CI should contain the true accuracy ~95% of the time.
    # The percentile bootstrap covers slightly less than 95% at this size (~93-95%).
    p, n, trials = 0.63, 150, 800
    covered = 0
    for s in range(trials):
        x = (np.random.default_rng(10_000 + s).random(n) < p).astype(float)
        lo, hi = impl.bootstrap_ci(x, n_boot=1000, seed=s)
        covered += lo <= p <= hi
    assert 0.91 <= covered / trials <= 0.975


def lesson_pair() -> tuple[np.ndarray, np.ndarray]:
    """D13 worked example: A 72.0%, B 74.5%; 60 items right for A only, 85 for B only."""
    a = np.array([1] * 660 + [1] * 60 + [0] * 85 + [0] * 195, dtype=float)
    b = np.array([1] * 660 + [0] * 60 + [1] * 85 + [0] * 195, dtype=float)
    return a, b


def test_paired_bootstrap_matches_closed_form() -> None:
    a, b = lesson_pair()
    d = b - a
    se_paired = math.sqrt((np.mean(d**2) - d.mean() ** 2) / len(d))  # 0.0120
    se_unpaired = math.sqrt(0.72 * 0.28 / 1000 + 0.745 * 0.255 / 1000)  # 0.0198
    lo, hi = impl.bootstrap_diff_ci(a, b, paired=True, n_boot=4000, seed=0)
    assert lo < 0.025 < hi
    assert (hi - lo) / (2 * 1.96 * se_paired) == pytest.approx(1.0, abs=0.1)
    ulo, uhi = impl.bootstrap_diff_ci(a, b, paired=False, n_boot=4000, seed=0)
    assert (uhi - ulo) / (2 * 1.96 * se_unpaired) == pytest.approx(1.0, abs=0.1)
    assert ulo < 0.0 < uhi  # unpaired: "not significant"


def test_paired_is_narrower_only_when_results_are_correlated() -> None:
    rng = np.random.default_rng(5)
    u = rng.random(1000)  # item difficulty shared by both models
    a, b = (u < 0.70).astype(float), (u < 0.75).astype(float)
    lo, hi = impl.bootstrap_diff_ci(a, b, paired=True, n_boot=2000, seed=1)
    ulo, uhi = impl.bootstrap_diff_ci(a, b, paired=False, n_boot=2000, seed=1)
    assert lo <= 0.05 <= hi
    assert hi - lo < 0.6 * (uhi - ulo)
    # Independent models: pairing neither helps nor hurts much.
    a2 = (rng.random(1000) < 0.70).astype(float)
    b2 = (rng.random(1000) < 0.75).astype(float)
    lo2, hi2 = impl.bootstrap_diff_ci(a2, b2, paired=True, n_boot=2000, seed=1)
    ulo2, uhi2 = impl.bootstrap_diff_ci(a2, b2, paired=False, n_boot=2000, seed=1)
    assert (hi2 - lo2) / (uhi2 - ulo2) == pytest.approx(1.0, abs=0.15)


def test_bootstrap_diff_edge_cases() -> None:
    a = np.array([1.0, 0.0] * 50)
    assert impl.bootstrap_diff_ci(a, a) == (0.0, 0.0)
    with pytest.raises(ValueError):
        impl.bootstrap_diff_ci(a, a[:-1], paired=True)
    lo, hi = impl.bootstrap_diff_ci(a, a[:-1], paired=False, n_boot=200)
    assert lo < 0.0 < hi


# ---------------------------------------------------------------- part 4: formats


def test_format_sensitivity_matches_reference() -> None:
    templates = impl.DEFAULT_TEMPLATES
    for m in METHODS:
        res = impl.format_sensitivity(hash_scorer, ITEMS, templates, m)
        ref = {t.name: ref_accuracy(hash_scorer, ITEMS, m, t) for t in templates}
        assert list(res.per_template) == [t.name for t in templates]
        for name, acc in ref.items():
            assert res.per_template[name] == pytest.approx(acc)
        vals = list(ref.values())
        assert res.mean == pytest.approx(sum(vals) / len(vals))
        assert res.min == pytest.approx(min(vals))
        assert res.max == pytest.approx(max(vals))
        assert res.spread == pytest.approx(max(vals) - min(vals))
    with pytest.raises(ValueError):
        impl.format_sensitivity(hash_scorer, ITEMS, [CLOZE, CLOZE])


def test_format_sensitivity_toy_model() -> None:
    # Same model, same items: the format alone moves accuracy by about 37 points.
    res = impl.format_sensitivity(LM, ITEMS, impl.DEFAULT_TEMPLATES, "per_char")
    assert res.spread > 0.2
    assert res.max == pytest.approx(res.per_template["cloze"])


# ---------------------------------------------------------------- part 5: contamination


def words(rng: np.random.Generator, n: int) -> list[str]:
    return [f"w{i}" for i in rng.integers(0, 50_000, size=n)]


def messy(tokens: list[str]) -> str:
    """Same normalized words, different case and punctuation."""
    return " ".join(t.upper() + ("," if i % 4 == 1 else "") for i, t in enumerate(tokens)) + "?!"


def test_contamination_planted_items() -> None:
    rng = np.random.default_rng(0)
    items = {f"q{i}": " ".join(words(rng, 30)) for i in range(6)}
    toks = {k: v.split() for k, v in items.items()}
    corpus = [
        " ".join(words(rng, 50)) + " " + messy(toks["q0"]) + " " + " ".join(words(rng, 20)),
        "intro " + " ".join(toks["q1"][5:20]) + " outro",  # 15 words -> 3 of 18 13-grams
        "x " + " ".join(toks["q2"][:12]) + " y",  # 12 words: no 13-gram
        " ".join(toks["q3"][:20]),  # q3 split across two documents: 8 windows fit in
        " ".join(toks["q3"][20:]),  # the first half, none span the border
        " ".join(words(rng, 200)),
    ]
    res = impl.contamination(items, corpus)
    assert res.overlap["q0"] == pytest.approx(1.0)
    assert res.overlap["q1"] == pytest.approx(3 / 18)
    assert res.overlap["q2"] == 0.0
    assert res.overlap["q3"] == pytest.approx(8 / 18)
    assert res.overlap["q4"] == res.overlap["q5"] == 0.0
    assert res.contaminated == ["q0", "q1", "q3"]
    assert res.fraction == pytest.approx(0.5)
    strict = impl.contamination(items, corpus, min_overlap=0.7)
    assert strict.contaminated == ["q0"]
    short = impl.contamination(items, corpus, n=8)
    assert short.overlap["q2"] == pytest.approx(5 / 23)


def test_contamination_short_items_and_normalization() -> None:
    items = {"a": "Ｗhat is ２＋２?", "b": "what is 3", "c": "?!", "d": "2 is four"}
    res = impl.contamination(items, ["Quiz: WHAT IS 2+2 -- four", "what is", "2 is"])
    assert res.overlap == {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}
    assert res.contaminated == ["a"]
    assert res.fraction == pytest.approx(0.25)


def test_contamination_counts_distinct_ngrams() -> None:
    # G_n(x) is a set: a repeated phrase counts once (D13). 20 x "la" has 8 window
    # positions but one distinct 13-gram, which the corpus contains.
    res = impl.contamination({"song": "la " * 20, "other": "na " * 20}, ["la " * 13 + "end"])
    assert res.overlap == {"song": 1.0, "other": 0.0}
    half = impl.contamination({"x": "a b c d e f a b c d e f"}, ["a b c"], n=3)
    assert half.overlap["x"] == pytest.approx(1 / 6)  # 6 distinct 3-grams, 1 found


def test_contamination_finds_builtin_leaks() -> None:
    texts = {it.id: f"{it.question} {it.options[it.answer]}" for it in ITEMS}
    res = impl.contamination(texts, CORPUS)
    assert res.contaminated == sorted(i for i in texts if i.startswith("leak"))
    assert res.fraction == pytest.approx(8 / 24)


# ---------------------------------------------------------------- part 6: report (open-ended)


def check_report(rows: list, scorer: impl.Scorer, items: list, templates: tuple) -> None:
    assert [r["method"] for r in rows] == list(METHODS)
    n = len(items)
    for r in rows:
        missing = set(impl.REPORT_FIELDS) - set(r)
        assert not missing, f"missing fields {missing}"
        m, acc = r["method"], r["accuracy"]
        assert r["n"] == n
        assert acc == pytest.approx(ref_accuracy(scorer, items, m, templates[0]))
        assert r["se"] == pytest.approx(math.sqrt(acc * (1 - acc) / n))
        assert r["ci_low"] <= acc <= r["ci_high"]
        if 0 < acc < 1:
            assert 0.5 < (r["ci_high"] - r["ci_low"]) / (2 * 1.96 * r["se"]) < 1.6
        assert r["format_min"] <= acc <= r["format_max"]  # templates[0] is one of them
        assert r["format_min"] <= r["format_mean"] <= r["format_max"]
        assert r["format_spread"] == pytest.approx(r["format_max"] - r["format_min"])
        f = r["contaminated_fraction"]
        assert 0.0 <= f <= 1.0 and round(f * n) == pytest.approx(f * n)
        if 0 < f < 1:
            mix = f * r["accuracy_dirty"] + (1 - f) * r["accuracy_clean"]
            assert mix == pytest.approx(acc)
        if f == 0:
            assert math.isnan(r["accuracy_dirty"])
            assert r["accuracy_clean"] == pytest.approx(acc)


def test_report_toy_model() -> None:
    rows = impl.report(LM, ITEMS, impl.DEFAULT_TEMPLATES, CORPUS, n_boot=500)
    check_report(rows, LM, ITEMS, impl.DEFAULT_TEMPLATES)
    assert all(r["contaminated_fraction"] == pytest.approx(8 / 24) for r in rows)
    per_char = rows[METHODS.index("per_char")]
    assert per_char["accuracy_dirty"] > per_char["accuracy_clean"]  # memorization shows
    assert isinstance(impl.format_table(rows), str)


def test_report_other_scorer_and_templates() -> None:
    templates = (impl.DEFAULT_TEMPLATES[4], impl.DEFAULT_TEMPLATES[0], impl.DEFAULT_TEMPLATES[2])
    rows = impl.report(hash_scorer, ITEMS, templates, ["nothing to see here"], n_boot=500)
    check_report(rows, hash_scorer, ITEMS, templates)
    assert all(r["contaminated_fraction"] == 0.0 for r in rows)
