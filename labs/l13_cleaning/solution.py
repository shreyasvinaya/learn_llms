"""Lab L13 reference: heuristic text cleaning and PII scrubbing.

Implements the rule-based filters that pretraining pipelines run on raw web text:

* Unicode normalization (NFKC plus removal of invisible characters).
* Gopher quality rules and repetition rules (Rae et al., 2021, "Scaling Language
  Models: Methods, Analysis & Insights from Training Gopher", arXiv:2112.11446,
  Appendix A.1.1).
* C4 line and page rules (Raffel et al., 2020, "Exploring the Limits of Transfer
  Learning with a Unified Text-to-Text Transformer", arXiv:1910.10683, Section 2.2).
* Regex redaction of e-mail addresses, IPv4 addresses and phone numbers.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

# Gopher stop words: a document must contain at least two of them.
GOPHER_STOP_WORDS: frozenset[str] = frozenset(
    {"the", "be", "to", "of", "and", "that", "have", "with"}
)
BULLETS: tuple[str, ...] = ("•", "-", "*", "‣", "◦", "–", "—")
ELLIPSES: tuple[str, ...] = ("...", "…")
C4_TERMINAL: tuple[str, ...] = (".", "!", "?", '"')
C4_POLICY_PHRASES: tuple[str, ...] = (
    "terms of use",
    "privacy policy",
    "cookie policy",
    "uses cookies",
    "use of cookies",
    "use cookies",
)
EMAIL_TOKEN = "<EMAIL>"
IP_TOKEN = "<IP>"
PHONE_TOKEN = "<PHONE>"

# Gopher repetition thresholds (Rae et al., 2021, Table A1).
TOP_NGRAM_MAX: dict[int, float] = {2: 0.20, 3: 0.18, 4: 0.16}
DUP_NGRAM_MAX: dict[int, float] = {5: 0.15, 6: 0.14, 7: 0.13, 8: 0.12, 9: 0.11, 10: 0.10}


def split_words(text: str) -> list[str]:
    """Split text into whitespace-separated words (the Gopher definition of a word)."""
    return text.split()


def split_lines(text: str) -> list[str]:
    """Return the stripped, non-empty lines of ``text``."""
    return [line.strip() for line in text.split("\n") if line.strip()]


def split_paragraphs(text: str) -> list[str]:
    """Return the stripped, non-empty paragraphs (blocks separated by blank lines)."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def normalize_text(text: str) -> str:
    r"""Normalize Unicode and whitespace.

    Steps, in order:

    1. Convert ``\r\n`` and lone ``\r`` to ``\n``.
    2. Apply NFKC normalization (folds full-width forms, ligatures, non-breaking spaces).
    3. Delete format characters (Unicode category ``Cf``, e.g. zero-width space,
       BOM) and control characters (category ``Cc``) except ``\n`` and ``\t``.
    4. Collapse every run of spaces and tabs to one space and strip each line.

    Parameters
    ----------
    text : str
        Raw text.

    Returns
    -------
    str
        Normalized text. Line breaks are kept.

    Examples
    --------
    >>> normalize_text("ﬁne\u200b  ｗｏｒｋ\r\nok ")
    'fine work\nok'
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cf", "Cc")
    )
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))


def gopher_quality_reasons(text: str) -> list[str]:
    """Apply the Gopher quality rules and return the names of the rules that fail.

    Rules (Rae et al., 2021, Appendix A.1.1). A document is removed when:

    * ``word_count``: it has fewer than 50 or more than 100,000 words;
    * ``mean_word_length``: its mean word length is outside [3, 10] characters;
    * ``symbol_ratio``: the count of ``#``, or the count of ellipses (``...`` or
      ``…``), divided by the word count, is above 0.1 (two separate ratios, as in
      the paper: "for either the hash symbol or the ellipsis");
    * ``bullet_lines``: more than 90% of lines start with a bullet;
    * ``ellipsis_lines``: more than 30% of lines end with an ellipsis;
    * ``alpha_words``: fewer than 80% of words contain an alphabetic character;
    * ``stop_words``: fewer than 2 distinct stop words from
      ``GOPHER_STOP_WORDS`` appear (lowercased, punctuation stripped).

    Parameters
    ----------
    text : str
        Normalized document text.

    Returns
    -------
    list[str]
        Names of failed rules, in the order above. Empty list means keep.

    Examples
    --------
    >>> gopher_quality_reasons("too short")
    ['word_count', 'stop_words']
    """
    words = split_words(text)
    n = len(words)
    if n == 0:
        return ["word_count"]
    lines = split_lines(text)
    reasons = []
    if not 50 <= n <= 100_000:
        reasons.append("word_count")
    mean_len = sum(len(w) for w in words) / n
    if not 3 <= mean_len <= 10:
        reasons.append("mean_word_length")
    n_hash = text.count("#")
    n_ellipsis = sum(text.count(e) for e in ELLIPSES)
    if max(n_hash, n_ellipsis) / n > 0.1:
        reasons.append("symbol_ratio")
    if sum(line.startswith(BULLETS) for line in lines) > 0.9 * len(lines):
        reasons.append("bullet_lines")
    if sum(line.endswith(ELLIPSES) for line in lines) > 0.3 * len(lines):
        reasons.append("ellipsis_lines")
    if sum(any(c.isalpha() for c in w) for w in words) < 0.8 * n:
        reasons.append("alpha_words")
    stripped = {w.lower().strip(string.punctuation) for w in words}
    if len(stripped & GOPHER_STOP_WORDS) < 2:
        reasons.append("stop_words")
    return reasons


def _covered_chars(words: list[str], starts: list[int], n: int) -> int:
    """Count characters of the words covered by n-grams starting at ``starts``."""
    covered = [False] * len(words)
    for i in starts:
        covered[i : i + n] = [True] * n
    return sum(len(w) for w, c in zip(words, covered, strict=True) if c)


def repetition_stats(text: str) -> dict[str, float]:
    r"""Compute the Gopher repetition statistics of a document.

    Lines are the stripped non-empty lines; paragraphs are blocks separated by
    blank lines. A line (paragraph) is a *duplicate* if an identical line
    (paragraph) appeared earlier in the document. Character fractions divide by
    the total characters of all lines (paragraphs).

    For word n-grams (words from ``split_words``), character counts are sums of
    word lengths (whitespace is not counted) and a word covered by several
    n-grams counts once:

    * ``top_{n}gram`` for n in 2..4: fraction of word characters covered by all
      occurrences of the most frequent n-gram. It is 0 when no n-gram occurs
      twice. If several n-grams share the top count, take the largest fraction.
    * ``dup_{n}gram`` for n in 5..10: fraction of word characters covered by
      the repeated occurrences of n-grams, that is every occurrence of an
      n-gram except its first one (scan left to right).

    Parameters
    ----------
    text : str
        Normalized document text.

    Returns
    -------
    dict[str, float]
        Keys ``dup_line_frac``, ``dup_para_frac``, ``dup_line_char_frac``,
        ``dup_para_char_frac``, ``top_2gram`` ... ``top_4gram`` and
        ``dup_5gram`` ... ``dup_10gram``. All values are in [0, 1].

    Examples
    --------
    >>> s = repetition_stats("a b\na b\nc d")
    >>> round(s["dup_line_frac"], 3), s["top_2gram"]
    (0.333, 0.6666666666666666)
    """
    stats: dict[str, float] = {}
    for name, units in (("line", split_lines(text)), ("para", split_paragraphs(text))):
        seen: set[str] = set()
        dup_count = dup_chars = 0
        for u in units:
            if u in seen:
                dup_count += 1
                dup_chars += len(u)
            seen.add(u)
        total_chars = sum(len(u) for u in units)
        stats[f"dup_{name}_frac"] = dup_count / len(units) if units else 0.0
        stats[f"dup_{name}_char_frac"] = dup_chars / total_chars if total_chars else 0.0

    words = split_words(text)
    total = sum(len(w) for w in words)
    for n in range(2, 11):
        grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        frac = 0.0
        if n <= 4:
            counts = Counter(grams)
            top = max(counts.values(), default=0)
            if top >= 2:
                frac = max(
                    _covered_chars(words, [i for i, g in enumerate(grams) if g == best], n)
                    for best, c in counts.items()
                    if c == top
                )
                frac /= total
            stats[f"top_{n}gram"] = frac
        else:
            seen_grams: set[tuple[str, ...]] = set()
            repeats = []
            for i, g in enumerate(grams):
                if g in seen_grams:
                    repeats.append(i)
                seen_grams.add(g)
            stats[f"dup_{n}gram"] = _covered_chars(words, repeats, n) / total if total else 0.0
    return stats


def gopher_repetition_reasons(text: str) -> list[str]:
    """Apply the Gopher repetition thresholds and return the names that fail.

    Thresholds (Rae et al., 2021, Table A1): ``dup_line_frac`` > 0.30,
    ``dup_para_frac`` > 0.30, ``dup_line_char_frac`` > 0.20,
    ``dup_para_char_frac`` > 0.20, ``top_{n}gram`` > ``TOP_NGRAM_MAX[n]`` and
    ``dup_{n}gram`` > ``DUP_NGRAM_MAX[n]``.

    Parameters
    ----------
    text : str
        Normalized document text.

    Returns
    -------
    list[str]
        Keys of ``repetition_stats`` that exceed their threshold, in the key
        order of ``repetition_stats``. Empty list means keep.
    """
    limits = {
        "dup_line_frac": 0.30,
        "dup_para_frac": 0.30,
        "dup_line_char_frac": 0.20,
        "dup_para_char_frac": 0.20,
        **{f"top_{n}gram": v for n, v in TOP_NGRAM_MAX.items()},
        **{f"dup_{n}gram": v for n, v in DUP_NGRAM_MAX.items()},
    }
    return [k for k, v in repetition_stats(text).items() if v > limits[k]]


def c4_clean(text: str, bad_words: frozenset[str] = frozenset()) -> str | None:
    r"""Apply the C4 page and line rules.

    Page rules, checked on the input (case-insensitive): drop the page if it
    contains ``lorem ipsum``, a curly bracket ``{``, or any word (lowercased,
    punctuation stripped) from ``bad_words``.

    Line rules: keep a stripped line only if it ends with terminal punctuation
    (``C4_TERMINAL``), has at least 5 words, does not contain the word
    ``javascript`` (case-insensitive substring), and contains none of
    ``C4_POLICY_PHRASES`` (case-insensitive, from the TFDS ``c4_utils`` code).

    Finally, drop the page if the kept lines contain fewer than 3 sentences,
    where a sentence is a run of ``.``, ``!`` or ``?`` followed by whitespace,
    a quote or the end of the text.

    Parameters
    ----------
    text : str
        Normalized page text.
    bad_words : frozenset[str], optional
        Lowercase blocklist words. The C4 paper used the "List of Dirty, Naughty,
        Obscene or Otherwise Bad Words"; it is empty here.

    Returns
    -------
    str or None
        The kept lines joined with ``\n``, or ``None`` if the page is dropped.

    Examples
    --------
    >>> page = "Menu\nThe cat sat on the mat. It was warm. Then it slept well!\n"
    >>> c4_clean(page)
    'The cat sat on the mat. It was warm. Then it slept well!'
    """
    low = text.lower()
    if "lorem ipsum" in low or "{" in text:
        return None
    if bad_words and {w.strip(string.punctuation) for w in low.split()} & bad_words:
        return None
    kept = []
    for line in split_lines(text):
        line_low = line.lower()
        if (
            line.endswith(C4_TERMINAL)
            and len(line.split()) >= 5
            and "javascript" not in line_low
            and not any(p in line_low for p in C4_POLICY_PHRASES)
        ):
            kept.append(line)
    out = "\n".join(kept)
    if len(re.findall(r"[.!?]+(?=[\s\"']|$)", out)) < 3:
        return None
    return out


_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
IP_RE = re.compile(rf"(?<![\d.]){_OCTET}(?:\.{_OCTET}){{3}}(?!\.?\d)")
PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)"
)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace e-mail addresses, IPv4 addresses and phone numbers with tokens.

    Order matters: e-mails first (so their digits are not read as phones), then
    IPv4 addresses (every octet 0-255; not part of a longer dotted number),
    then North-American-style phone numbers: an optional ``+`` country code of
    1-3 digits, a 3-digit area code (optionally in parentheses), 3 digits and 4
    digits, separated by nothing, a space, ``.`` or ``-``. A phone match must
    not touch other word characters on either side.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    tuple[str, dict[str, int]]
        Redacted text (using ``EMAIL_TOKEN``, ``IP_TOKEN``, ``PHONE_TOKEN``) and
        the number of replacements per kind: keys ``email``, ``ip``, ``phone``.

    Examples
    --------
    >>> redact_pii("mail a.b@x.org from 10.0.0.1 or call (555) 123-4567.")
    ('mail <EMAIL> from <IP> or call <PHONE>.', {'email': 1, 'ip': 1, 'phone': 1})
    """
    counts: dict[str, int] = {}
    for name, pattern, token in (
        ("email", EMAIL_RE, EMAIL_TOKEN),
        ("ip", IP_RE, IP_TOKEN),
        ("phone", PHONE_RE, PHONE_TOKEN),
    ):
        text, counts[name] = pattern.subn(token, text)
    return text, counts


def clean_document(text: str) -> str | None:
    """Run the full pipeline: normalize, Gopher filters, then PII redaction.

    Parameters
    ----------
    text : str
        Raw document.

    Returns
    -------
    str or None
        The cleaned, redacted document, or ``None`` if any Gopher quality or
        repetition rule fails.
    """
    text = normalize_text(text)
    if gopher_quality_reasons(text) or gopher_repetition_reasons(text):
        return None
    return redact_pii(text)[0]
