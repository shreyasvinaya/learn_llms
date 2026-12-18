"""Lab L13 exercise: heuristic text cleaning and PII scrubbing.

Fill in every function that raises ``NotImplementedError``. The constants and the
small split helpers are given. Papers:

* Gopher rules: Rae et al., 2021, arXiv:2112.11446, Appendix A.1.1.
* C4 rules: Raffel et al., 2020, arXiv:1910.10683, Section 2.2.

Run ``LAB_TARGET=exercise uv run pytest tests/labs/test_l13_cleaning.py -q``.
"""

from __future__ import annotations

import re
import string  # noqa: F401  (string.punctuation is useful)
import unicodedata  # noqa: F401  (unicodedata.normalize / unicodedata.category)
from collections import Counter  # noqa: F401  (useful for top n-grams)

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


def _covered_chars(words: list[str], starts: list[int], n: int) -> int:
    """Count characters of the words covered by n-grams starting at ``starts``.

    A word covered by several n-grams counts once.
    """
    covered = [False] * len(words)
    for i in starts:
        covered[i : i + n] = [True] * n
    return sum(len(w) for w, c in zip(words, covered, strict=True) if c)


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

    Notes
    -----
    Do step 1 before step 3: ``\r`` is itself a ``Cc`` character.
    ``unicodedata.normalize("NFKC", s)`` and ``unicodedata.category(ch)`` do the
    Unicode work. ``re.sub(r"[ \t]+", " ", line)`` handles step 4 per line.
    """
    raise NotImplementedError("TODO: CRLF->LF, NFKC, drop Cf/Cc (keep \\n \\t), collapse spaces")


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
        An empty document returns ``["word_count"]`` only.

    Notes
    -----
    Use ``split_words`` and ``split_lines``. ``str.startswith`` and
    ``str.endswith`` accept a tuple. Count symbols with ``text.count``. For stop
    words, build the set ``{w.lower().strip(string.punctuation)}`` and intersect.
    """
    raise NotImplementedError("TODO: compute the 7 Gopher statistics and collect failed names")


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
        ``dup_5gram`` ... ``dup_10gram``. All values are in [0, 1]; use 0.0
        when a denominator is zero.

    Notes
    -----
    Word n-grams: ``[tuple(words[i : i + n]) for i in range(len(words) - n + 1)]``.
    ``_covered_chars(words, starts, n)`` turns a list of n-gram start
    positions into a character count without double counting overlaps.
    Example: for ``"a b\na b\nc d"``, ``dup_line_frac`` is 1/3 and ``top_2gram``
    is 4/6 (``("a", "b")`` occurs at 0 and 2 and covers 4 of 6 word characters).
    """
    raise NotImplementedError("TODO: line/para duplicate fractions, then top and dup n-grams")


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
    raise NotImplementedError("TODO: build a key->limit dict and compare with repetition_stats")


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

    Notes
    -----
    Count sentences with ``re.findall(r"[.!?]+(?=[\s\"']|$)", kept_text)``.
    """
    raise NotImplementedError("TODO: page rules -> None, filter lines, then the 3-sentence rule")


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    r"""Replace e-mail addresses, IPv4 addresses and phone numbers with tokens.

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

    Notes
    -----
    ``pattern.subn(token, text)`` returns the new text and the count.
    An octet 0-255 is ``(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)``. Use lookarounds
    such as ``(?<![\d.])`` and ``(?!\.?\d)`` so ``999.1.1.1`` and
    ``1.2.3.4.5`` are not redacted, and ``(?<![\w+])`` / ``(?!\w)`` so a phone
    pattern does not fire inside a 14-digit number.
    """
    raise NotImplementedError("TODO: three compiled regexes applied with subn in order")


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
    raise NotImplementedError("TODO: chain normalize_text, both Gopher checks and redact_pii")
