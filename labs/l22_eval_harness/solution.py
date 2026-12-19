r"""Lab L22 reference: a small evaluation harness.

Five parts, each a piece of a real eval harness:

1. Log-likelihood multiple-choice scoring with three normalizations
   (``sum``, ``mean_token``, ``per_char``).
2. The unbiased pass@k estimator (and pass^k).
3. Standard errors, percentile bootstrap confidence intervals, and a paired
   bootstrap for the difference between two models on the same items.
4. Prompt-format sensitivity: the same items under several prompt templates.
5. Word n-gram contamination check of eval items against a training corpus.

``report`` combines them into one table.

References
----------
* Gao, 2021, "Multiple Choice Normalization in LM Evaluation", EleutherAI blog,
  https://blog.eleuther.ai/multiple-choice-normalization/ (``acc`` and ``acc_norm``
  in lm-evaluation-harness, https://github.com/EleutherAI/lm-evaluation-harness).
* Gu et al., 2024, "OLMES: A Standard for Language Model Evaluations",
  arXiv:2406.08446 (cloze vs multiple-choice formulation, normalizations).
* Chen et al., 2021, "Evaluating Large Language Models Trained on Code",
  arXiv:2107.03374, Appendix A (unbiased pass@k, stable numpy form).
* Yao et al., 2024, "tau-bench: A Benchmark for Tool-Agent-User Interaction in
  Real-World Domains", arXiv:2406.12045 (pass^k).
* Efron, 1979, "Bootstrap Methods: Another Look at the Jackknife", Annals of
  Statistics 7(1), https://doi.org/10.1214/aos/1176344552 (the bootstrap).
* Miller, 2024, "Adding Error Bars to Evals: A Statistical Approach to Language
  Model Evaluations", arXiv:2411.00640 (standard errors, paired comparisons).
* Sclar et al., 2023, "Quantifying Language Models' Sensitivity to Spurious
  Features in Prompt Design", arXiv:2310.11324 (format spread).
* Brown et al., 2020, "Language Models are Few-Shot Learners", arXiv:2005.14165,
  Appendix C (13-gram overlap on normalized words).
* Chowdhery et al., 2022, "PaLM: Scaling Language Modeling with Pathways",
  arXiv:2204.02311 (8-gram, 70% overlap contamination rule).
* Chen and Goodman, 1996, "An Empirical Study of Smoothing Techniques for
  Language Modeling", arXiv:cmp-lg/9606011 (interpolated n-gram smoothing).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from labs.l22_eval_harness.data import CORPUS, ITEMS

Scorer = Callable[[str, str], list[float]]
"""``scorer(context, continuation)`` returns one log-prob (natural log) per
continuation token, each conditioned on the context and the earlier tokens."""

METHODS = ("sum", "mean_token", "per_char")

# ====================================================================== provided helpers


def tokenize(text: str) -> list[str]:
    """Split text into word tokens that keep their leading whitespace (provided).

    Joining the tokens gives back ``text`` exactly. This mimics a BPE tokenizer
    that puts the space before a word into the word's token.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    list[str]
        Tokens.

    Examples
    --------
    >>> tokenize(" the capital  city")
    [' the', ' capital', '  city']
    >>> "".join(tokenize("a b ")) == "a b "
    True
    """
    return re.findall(r"\s*\S+|\s+", text)


class CharNGramLM:
    r"""Character n-gram language model with interpolated smoothing (provided).

    The probability of the next character ``x`` after history ``h`` mixes the
    add-k estimates of every order ``j = 0..order-1`` (Jelinek-Mercer
    interpolation, see Chen and Goodman, arXiv:cmp-lg/9606011):

    .. math::

        P(x \mid h) = \sum_{j} \lambda_j \frac{N(h_{-j:}\,x) + k}{N(h_{-j:}) + kV},

    where :math:`h_{-j:}` is the last ``j`` characters of the history, ``V`` the
    vocabulary size and :math:`\lambda_j \propto 2^j`. Every probability is
    positive and they sum to 1. A small ``k`` lets the model memorize text it has
    seen once, which is what makes contamination visible in this lab.

    Calling the model as ``lm(context, continuation)`` makes it a :data:`Scorer`:
    it returns one log-prob per :func:`tokenize` token of the continuation (the sum
    of the log-probs of the token's characters).

    Parameters
    ----------
    corpus : Iterable[str]
        Training documents.
    order : int
        Number of interpolated orders (the longest history is ``order - 1``
        characters).
    add_k : float
        Pseudo-count added to every character count.

    Examples
    --------
    >>> lm = CharNGramLM(["the cat sat on the mat. " * 5], order=4)
    >>> lp = lm("the cat sat on", " the mat")
    >>> len(lp), all(x < 0 for x in lp)
    (2, True)
    """

    VOCAB = "".join(chr(i) for i in range(32, 127)) + "\n"

    def __init__(self, corpus: Iterable[str], order: int = 5, add_k: float = 0.1) -> None:
        self.order = order
        self.add_k = add_k
        self.vocab_size = len(self.VOCAB)
        self.counts: list[Counter[str]] = [Counter() for _ in range(order)]
        self.ctx_counts: list[Counter[str]] = [Counter() for _ in range(order)]
        for doc in corpus:
            text = self._clean(doc)
            for i, ch in enumerate(text):
                for j in range(order):
                    if i - j < 0:
                        break
                    hist = text[i - j : i]
                    self.counts[j][hist + ch] += 1
                    self.ctx_counts[j][hist] += 1
        raw = np.array([2.0**j for j in range(order)])
        self.lambdas = raw / raw.sum()

    def _clean(self, text: str) -> str:
        """Map text to the vocabulary: NFKC, and unknown characters to ``?``."""
        text = unicodedata.normalize("NFKC", text)
        return "".join(ch if ch in self.VOCAB else "?" for ch in text)

    def char_logprob(self, history: str, ch: str) -> float:
        """Return ``log P(ch | history)`` (natural log).

        Parameters
        ----------
        history : str
            Text before ``ch`` (only the last ``order - 1`` characters matter).
        ch : str
            One character of the vocabulary.

        Returns
        -------
        float
            The log-probability.
        """
        p = 0.0
        for j in range(self.order):
            hist = history[-j:].rjust(j) if j > 0 else ""  # short history: pad with spaces
            num = self.counts[j][hist + ch] + self.add_k
            den = self.ctx_counts[j][hist] + self.add_k * self.vocab_size
            p += self.lambdas[j] * num / den
        return math.log(p)

    def __call__(self, context: str, continuation: str) -> list[float]:
        """Score ``continuation`` after ``context``: one log-prob per token."""
        text = self._clean(context)
        out = []
        for tok in tokenize(self._clean(continuation)):
            lp = 0.0
            for ch in tok:
                lp += self.char_logprob(text, ch)
                text += ch
            out.append(lp)
        return out


@dataclass(frozen=True)
class MCItem:
    """One multiple-choice item (provided).

    Attributes
    ----------
    id : str
        Unique item id.
    question : str
        The question text.
    options : tuple[str, ...]
        Answer options (without leading space).
    answer : int
        Index of the correct option.
    """

    id: str
    question: str
    options: tuple[str, ...]
    answer: int


@dataclass(frozen=True)
class PromptTemplate:
    r"""How to turn an :class:`MCItem` into a context and continuations (provided).

    With ``labels=None`` this is the cloze formulation (CF): options are not shown,
    and each continuation is ``" " + option``. With labels it is the
    multiple-choice formulation (MCF): options are listed with their labels and
    each continuation is ``" " + label``.

    Attributes
    ----------
    name : str
        Short name for tables.
    question_prefix : str
        Text before the question, e.g. ``"Question: "``.
    labels : tuple[str, ...] | None
        Option labels such as ``("A", "B", "C", "D")``, or ``None`` for cloze.
    label_sep : str
        Text between a label and its option, e.g. ``". "`` or ``") "``.
    option_sep : str
        Text after each listed option, e.g. ``"\n"``.
    answer_prefix : str
        Text that ends the context, e.g. ``"Answer:"``.
    """

    name: str
    question_prefix: str = "Question: "
    labels: tuple[str, ...] | None = None
    label_sep: str = ". "
    option_sep: str = "\n"
    answer_prefix: str = "Answer:"

    def render(self, item: MCItem) -> tuple[str, list[str]]:
        r"""Return ``(context, continuations)`` for ``item``.

        Parameters
        ----------
        item : MCItem
            The item.

        Returns
        -------
        tuple[str, list[str]]
            The context and one continuation per option.

        Examples
        --------
        >>> it = MCItem("q", "2+2?", ("3", "4"), 1)
        >>> PromptTemplate("cloze").render(it)
        ('Question: 2+2?\nAnswer:', [' 3', ' 4'])
        >>> PromptTemplate("mcf", labels=("A", "B")).render(it)
        ('Question: 2+2?\nA. 3\nB. 4\nAnswer:', [' A', ' B'])
        """
        ctx = f"{self.question_prefix}{item.question}\n"
        if self.labels is None:
            return ctx + self.answer_prefix, [f" {o}" for o in item.options]
        if len(self.labels) < len(item.options):
            raise ValueError(f"template {self.name!r} has too few labels")
        for lab, opt in zip(self.labels, item.options, strict=False):
            ctx += f"{lab}{self.label_sep}{opt}{self.option_sep}"
        return ctx + self.answer_prefix, [f" {lab}" for lab in self.labels[: len(item.options)]]


def builtin_items() -> list[MCItem]:
    """Return the built-in toy eval items from ``data.py`` (provided).

    Returns
    -------
    list[MCItem]
        24 four-option items; ids starting with ``"leak"`` are planted in the corpus.
    """
    return [MCItem(i, q, tuple(opts), a) for i, q, opts, a in ITEMS]


def builtin_corpus() -> list[str]:
    """Return the built-in toy training corpus from ``data.py`` (provided).

    Returns
    -------
    list[str]
        Training documents, some of which quote eval items.
    """
    return list(CORPUS)


DEFAULT_TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate("cloze"),
    PromptTemplate("cloze_qa", question_prefix="Q: ", answer_prefix="A:"),
    PromptTemplate("mcf_ABCD", labels=("A", "B", "C", "D")),
    PromptTemplate("mcf_ABCD_paren", labels=("A", "B", "C", "D"), label_sep=") "),
    PromptTemplate("mcf_1234", labels=("1", "2", "3", "4")),
    PromptTemplate("mcf_1234_inline", labels=("1", "2", "3", "4"), option_sep="; "),
)


@dataclass
class FormatSensitivity:
    """Accuracy of the same items under several templates (provided).

    Attributes
    ----------
    per_template : dict[str, float]
        Template name to accuracy.
    mean, min, max : float
        Mean, minimum and maximum of the accuracies.
    spread : float
        ``max - min``.
    """

    per_template: dict[str, float]
    mean: float
    min: float
    max: float
    spread: float


@dataclass
class ContaminationResult:
    """Result of an n-gram contamination check (provided).

    Attributes
    ----------
    overlap : dict[str, float]
        Item id to the fraction of the item's n-grams found in the corpus.
    contaminated : list[str]
        Sorted ids of contaminated items.
    fraction : float
        ``len(contaminated) / number of items``.
    """

    overlap: dict[str, float]
    contaminated: list[str]
    fraction: float


def normalize_words(text: str) -> list[str]:
    """NFKC-normalize, casefold and split into word tokens (provided; as in L15).

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    list[str]
        Runs of word characters.

    Examples
    --------
    >>> normalize_words("Hello, WORLD! It's ２０２６.")
    ['hello', 'world', 'it', 's', '2026']
    """
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """Return the set of contiguous word n-grams (provided).

    Parameters
    ----------
    words : Sequence[str]
        Tokens.
    n : int
        N-gram length.

    Returns
    -------
    set[tuple[str, ...]]
        Distinct n-grams; empty if ``len(words) < n``.

    Examples
    --------
    >>> sorted(ngrams(["a", "b", "c"], 2))
    [('a', 'b'), ('b', 'c')]
    """
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def format_table(rows: Sequence[dict[str, float | int | str]]) -> str:
    """Render rows of a report as a plain-text table (provided).

    Parameters
    ----------
    rows : Sequence[dict[str, float | int | str]]
        Rows with the same keys.

    Returns
    -------
    str
        The table.

    Examples
    --------
    >>> print(format_table([{"method": "sum", "accuracy": 0.5}]))
    method  accuracy
    sum     0.500
    """
    if not rows:
        return ""
    keys = list(rows[0])

    def fmt(v: float | int | str) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    cells = [keys] + [[fmt(r[k]) for k in keys] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(keys))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in cells
    )


# ====================================================================== part 1: MC scoring


def mc_scores(scorer: Scorer, context: str, continuations: Sequence[str]) -> dict[str, list[float]]:
    r"""Score each continuation of a multiple-choice item three ways.

    For each continuation with token log-probs :math:`\ell_1..\ell_T` and
    ``C = len(continuation.lstrip())`` characters (the option text without the
    leading space that separates it from the prompt):

    * ``"sum"``: :math:`\sum_t \ell_t` (lm-evaluation-harness ``acc``),
    * ``"mean_token"``: :math:`\frac{1}{T}\sum_t \ell_t` (per-token normalization),
    * ``"per_char"``: :math:`\frac{1}{C}\sum_t \ell_t` (``acc_norm``).

    This matches lm-evaluation-harness, which scores ``" " + choice`` but divides
    by ``len(choice)``. The space is still scored, as part of the first token.
    See Gao, 2021, https://blog.eleuther.ai/multiple-choice-normalization/, and
    the harness code (``process_results`` in ``lm_eval/api/task.py``), OLMES,
    arXiv:2406.08446.

    Parameters
    ----------
    scorer : Scorer
        Returns per-token log-probs of a continuation given a context.
    context : str
        The prompt.
    continuations : Sequence[str]
        One continuation per option.

    Returns
    -------
    dict[str, list[float]]
        Keys :data:`METHODS`; each value has one score per continuation.

    Examples
    --------
    >>> fake = lambda ctx, cont: [-1.0] * len(cont.split())
    >>> mc_scores(fake, "Q:", [" a", " b c d"])
    {'sum': [-1.0, -3.0], 'mean_token': [-1.0, -1.0], 'per_char': [-1.0, -0.6]}
    """
    out: dict[str, list[float]] = {m: [] for m in METHODS}
    for cont in continuations:
        lps = scorer(context, cont)
        n_chars = len(cont.lstrip())
        if not lps or n_chars == 0:
            raise ValueError("every continuation needs a non-space character")
        total = float(sum(lps))
        out["sum"].append(total)
        out["mean_token"].append(total / len(lps))
        out["per_char"].append(total / n_chars)
    return out


def mc_predict(scorer: Scorer, context: str, continuations: Sequence[str], method: str) -> int:
    """Return the index of the best-scoring continuation under ``method``.

    Ties go to the lowest index (like ``np.argmax``).

    Parameters
    ----------
    scorer : Scorer
        The scorer.
    context : str
        The prompt.
    continuations : Sequence[str]
        Options as continuations.
    method : str
        One of :data:`METHODS`.

    Returns
    -------
    int
        The predicted option index.

    Examples
    --------
    >>> fake = lambda ctx, cont: [-1.0] * len(cont.split())
    >>> mc_predict(fake, "Q:", [" b c d", " a"], "sum")
    1
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return int(np.argmax(mc_scores(scorer, context, continuations)[method]))


def mc_correct(
    scorer: Scorer, items: Sequence[MCItem], method: str, template: PromptTemplate
) -> np.ndarray:
    """Return a 0/1 array that marks the items answered correctly.

    Parameters
    ----------
    scorer : Scorer
        The scorer.
    items : Sequence[MCItem]
        The eval items.
    method : str
        One of :data:`METHODS`.
    template : PromptTemplate
        How to render each item.

    Returns
    -------
    np.ndarray
        Float array of shape ``(len(items),)`` with values 0.0 or 1.0.
    """
    out = np.zeros(len(items))
    for i, item in enumerate(items):
        ctx, conts = template.render(item)
        out[i] = float(mc_predict(scorer, ctx, conts, method) == item.answer)
    return out


def mc_accuracy(
    scorer: Scorer, items: Sequence[MCItem], method: str, template: PromptTemplate
) -> float:
    """Return the accuracy of ``scorer`` on ``items``.

    Parameters
    ----------
    scorer : Scorer
        The scorer.
    items : Sequence[MCItem]
        The eval items (at least one).
    method : str
        One of :data:`METHODS`.
    template : PromptTemplate
        How to render each item.

    Returns
    -------
    float
        Fraction of items answered correctly.
    """
    if not items:
        raise ValueError("need at least one item")
    return float(mc_correct(scorer, items, method, template).mean())


# ====================================================================== part 2: pass@k


def pass_at_k(n: int, c: int, k: int) -> float:
    r"""Unbiased estimate of pass@k from ``n`` samples with ``c`` correct.

    .. math::

        \widehat{\text{pass@}k} = 1 - \binom{n-c}{k} \Big/ \binom{n}{k}.

    Compute it without building huge binomials or factorials, so it stays exact
    to float precision for ``n`` in the thousands (Chen et al., 2021, "Evaluating
    Large Language Models Trained on Code", arXiv:2107.03374, Appendix A).

    Parameters
    ----------
    n : int
        Samples per problem (``n >= 1``).
    c : int
        Correct samples (``0 <= c <= n``).
    k : int
        Budget (``1 <= k <= n``).

    Returns
    -------
    float
        Probability that at least one of ``k`` samples drawn without replacement
        from the ``n`` is correct.

    Examples
    --------
    >>> round(pass_at_k(20, 5, 1), 3), round(pass_at_k(20, 5, 5), 3)
    (0.25, 0.806)
    >>> pass_at_k(10, 0, 3), pass_at_k(10, 8, 3)
    (0.0, 1.0)
    """
    _check_nck(n, c, k)
    if n - c < k:
        return 1.0  # every k-subset contains a correct sample
    # C(n-c, k) / C(n, k) = prod_{i=n-c+1}^{n} (1 - k/i): no huge integers.
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_hat_k(n: int, c: int, k: int) -> float:
    r"""Unbiased estimate of pass^k: all of ``k`` samples are correct.

    .. math::

        \widehat{\text{pass}^k} = \binom{c}{k} \Big/ \binom{n}{k}.

    From tau-bench (Yao et al., 2024, arXiv:2406.12045).

    Parameters
    ----------
    n : int
        Samples per problem.
    c : int
        Correct samples.
    k : int
        Number of attempts that must all succeed.

    Returns
    -------
    float
        The estimate.

    Examples
    --------
    >>> round(pass_hat_k(20, 15, 4), 3)
    0.282
    """
    _check_nck(n, c, k)
    if c < k:
        return 0.0
    i = np.arange(k)  # C(c, k) / C(n, k) = prod_{i<k} (c - i) / (n - i)
    return float(np.prod((c - i) / (n - i)))


def _check_nck(n: int, c: int, k: int) -> None:
    """Raise ``ValueError`` unless ``0 <= c <= n`` and ``1 <= k <= n``."""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")


# ====================================================================== part 3: error bars


def standard_error(p: float, n: int) -> float:
    r"""Return the standard error of an accuracy ``p`` measured on ``n`` independent items.

    :math:`\mathrm{SE} = \sqrt{p(1-p)/n}` (Miller, 2024, arXiv:2411.00640).

    Parameters
    ----------
    p : float
        Accuracy in ``[0, 1]``.
    n : int
        Number of items (``n >= 1``).

    Returns
    -------
    float
        The standard error.

    Examples
    --------
    >>> round(standard_error(0.6, 198), 4)
    0.0348
    """
    if not 0.0 <= p <= 1.0 or n < 1:
        raise ValueError(f"need 0 <= p <= 1 and n >= 1, got p={p}, n={n}")
    return math.sqrt(p * (1.0 - p) / n)


def bootstrap_ci(
    correct: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``correct``.

    Resample the items with replacement ``n_boot`` times, take the mean of each
    resample, and return the ``alpha/2`` and ``1 - alpha/2`` quantiles (Efron,
    1979, https://doi.org/10.1214/aos/1176344552).

    Parameters
    ----------
    correct : np.ndarray
        Per-item scores, shape ``(n,)`` (0/1 for accuracy).
    n_boot : int
        Number of resamples.
    alpha : float
        ``1 - alpha`` is the confidence level.
    seed : int
        Seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[float, float]
        ``(low, high)``.

    Examples
    --------
    >>> lo, hi = bootstrap_ci(np.array([1.0] * 70 + [0.0] * 30))
    >>> bool(lo < 0.7 < hi)
    True
    """
    x = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_diff_ci(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    paired: bool = True,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``mean(correct_b) - mean(correct_a)``.

    Paired: both models were run on the same items, so resample *item indices*
    and use the same indices for A and B. Items that both models get right (or
    both wrong) then add no noise to the difference. Unpaired: resample A and B
    independently, as if they came from different item sets. See Miller, 2024,
    arXiv:2411.00640, and Efron, 1979, https://doi.org/10.1214/aos/1176344552.

    Parameters
    ----------
    correct_a, correct_b : np.ndarray
        Per-item scores, shape ``(n,)`` each (same length when ``paired``).
    paired : bool
        Paired (same items) or unpaired resampling.
    n_boot : int
        Number of resamples.
    alpha : float
        ``1 - alpha`` is the confidence level.
    seed : int
        Seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[float, float]
        ``(low, high)`` for B minus A.

    Examples
    --------
    >>> a = np.array([1.0, 0.0] * 50)
    >>> lo, hi = bootstrap_diff_ci(a, a)
    >>> (lo, hi)
    (0.0, 0.0)
    """
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    if paired:
        if a.shape != b.shape:
            raise ValueError("paired bootstrap needs the same items for A and B")
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        diffs = (b - a)[idx].mean(axis=1)
    else:
        ia = rng.integers(0, len(a), size=(n_boot, len(a)))
        ib = rng.integers(0, len(b), size=(n_boot, len(b)))
        diffs = b[ib].mean(axis=1) - a[ia].mean(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ====================================================================== part 4: formats


def format_sensitivity(
    scorer: Scorer,
    items: Sequence[MCItem],
    templates: Sequence[PromptTemplate],
    method: str = "sum",
) -> FormatSensitivity:
    """Accuracy of the same items under each template, and its spread.

    Same model, same items, only the prompt format changes. A large spread means
    a single-format score is not reliable (Sclar et al., 2023, arXiv:2310.11324).

    Parameters
    ----------
    scorer : Scorer
        The scorer.
    items : Sequence[MCItem]
        The eval items.
    templates : Sequence[PromptTemplate]
        Templates with distinct names (at least one).
    method : str
        Scoring method, one of :data:`METHODS`.

    Returns
    -------
    FormatSensitivity
        Per-template accuracy plus mean, min, max and spread.
    """
    names = [t.name for t in templates]
    if not templates or len(set(names)) != len(names):
        raise ValueError("need at least one template, with distinct names")
    accs = {t.name: mc_accuracy(scorer, items, method, t) for t in templates}
    vals = np.array(list(accs.values()))
    return FormatSensitivity(
        per_template=accs,
        mean=float(vals.mean()),
        min=float(vals.min()),
        max=float(vals.max()),
        spread=float(vals.max() - vals.min()),
    )


# ====================================================================== part 5: contamination


def contamination(
    items: dict[str, str], corpus: Iterable[str], n: int = 13, min_overlap: float = 0.0
) -> ContaminationResult:
    r"""Word n-gram contamination check of eval items against a corpus.

    Normalize item and corpus text with :func:`normalize_words`. For each item
    :math:`x`, the overlap is the fraction of its distinct n-grams that appear
    anywhere in the corpus:

    .. math::

        \text{overlap}(x) = \frac{|G_n(x) \cap G_n(\text{corpus})|}{|G_n(x)|}.

    An item shorter than ``n`` words uses its whole word sequence as its single
    n-gram. An item with no words has overlap 0. An item is contaminated when
    ``overlap > 0`` and ``overlap >= min_overlap``; the default flags an item on
    any shared n-gram, as GPT-3 did (Brown et al., 2020, arXiv:2005.14165,
    Appendix C). PaLM (Chowdhery et al., 2022, arXiv:2204.02311) used ``n=8``
    and ``min_overlap=0.7``.

    Parameters
    ----------
    items : dict[str, str]
        Item id to item text (at least one item).
    corpus : Iterable[str]
        Training documents. N-grams never cross document borders.
    n : int
        N-gram length in words.
    min_overlap : float
        Threshold on the overlap fraction.

    Returns
    -------
    ContaminationResult
        Per-item overlap, contaminated ids and the contaminated fraction.

    Examples
    --------
    >>> res = contamination({"a": "The cat sat.", "b": "A dog ran."},
    ...                     ["we saw that THE CAT, sat!"], n=13)
    >>> res.overlap, res.contaminated, res.fraction
    ({'a': 1.0, 'b': 0.0}, ['a'], 0.5)
    """
    if not items:
        raise ValueError("need at least one item")
    item_grams: dict[str, set[tuple[str, ...]]] = {}
    for item_id, text in items.items():
        words = normalize_words(text)
        item_grams[item_id] = ngrams(words, min(n, len(words))) if words else set()
    lengths = {len(next(iter(g))) for g in item_grams.values() if g}
    wanted: set[tuple[str, ...]] = set().union(*item_grams.values())
    found: set[tuple[str, ...]] = set()
    for doc in corpus:
        words = normalize_words(doc)
        for length in lengths:
            found |= ngrams(words, length) & wanted
    overlap = {i: (len(g & found) / len(g) if g else 0.0) for i, g in item_grams.items()}
    dirty = sorted(i for i, f in overlap.items() if f > 0 and f >= min_overlap)
    return ContaminationResult(
        overlap=overlap, contaminated=dirty, fraction=len(dirty) / len(items)
    )


# ====================================================================== part 6: report


REPORT_FIELDS = (
    "method",
    "n",
    "accuracy",
    "se",
    "ci_low",
    "ci_high",
    "format_mean",
    "format_min",
    "format_max",
    "format_spread",
    "contaminated_fraction",
    "accuracy_clean",
    "accuracy_dirty",
)


def report(
    scorer: Scorer,
    items: Sequence[MCItem],
    templates: Sequence[PromptTemplate],
    corpus: Sequence[str],
    n_gram: int = 13,
    n_boot: int = 1000,
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Build one eval table: one row per scoring method in :data:`METHODS`.

    Each row has at least the keys in :data:`REPORT_FIELDS`. ``accuracy``, ``se``
    and the CI use the first template, ``templates[0]``. The ``format_*`` columns
    use all templates. ``accuracy_clean`` and ``accuracy_dirty`` are the accuracy
    on items the contamination check did not and did flag (``nan`` if a subset is
    empty). How you turn an item into text for the contamination check is your
    choice.

    Parameters
    ----------
    scorer : Scorer
        The scorer.
    items : Sequence[MCItem]
        The eval items.
    templates : Sequence[PromptTemplate]
        Templates; ``templates[0]`` is the main one.
    corpus : Sequence[str]
        Training documents for the contamination check.
    n_gram : int
        N-gram length for the contamination check.
    n_boot : int
        Bootstrap resamples.
    seed : int
        Bootstrap seed.

    Returns
    -------
    list[dict[str, float | int | str]]
        One row per method.
    """
    texts = {it.id: f"{it.question} {it.options[it.answer]}" for it in items}
    cont = contamination(texts, corpus, n=n_gram)
    dirty = np.array([it.id in set(cont.contaminated) for it in items])
    rows: list[dict[str, float | int | str]] = []
    for method in METHODS:
        correct = mc_correct(scorer, items, method, templates[0])
        acc = float(correct.mean())
        lo, hi = bootstrap_ci(correct, n_boot=n_boot, seed=seed)
        fmt = format_sensitivity(scorer, items, templates, method)
        rows.append(
            {
                "method": method,
                "n": len(items),
                "accuracy": acc,
                "se": standard_error(acc, len(items)),
                "ci_low": lo,
                "ci_high": hi,
                "format_mean": fmt.mean,
                "format_min": fmt.min,
                "format_max": fmt.max,
                "format_spread": fmt.spread,
                "contaminated_fraction": cont.fraction,
                "accuracy_clean": float(correct[~dirty].mean()) if (~dirty).any() else math.nan,
                "accuracy_dirty": float(correct[dirty].mean()) if dirty.any() else math.nan,
            }
        )
    return rows


if __name__ == "__main__":
    corpus = builtin_corpus()
    lm = CharNGramLM(corpus)
    print(format_table(report(lm, builtin_items(), DEFAULT_TEMPLATES, corpus)))
