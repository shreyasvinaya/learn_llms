"""Check that every URL in the given Markdown/JSON files resolves.

Usage: ``uv run python scripts/check_links.py content/modeling/M06-attention.md quizzes/M06.json``
(no args = all lessons and quizzes). YouTube links go through oEmbed, which fails for dead videos
and prints the real title so you can check it matches the link text.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")
UA = {"User-Agent": "Mozilla/5.0 (link-checker for a study guide)"}
OEMBED = "https://www.youtube.com/oembed?format=json&url="
# Sites that block scripts but are fine in a browser: report, do not fail.
SOFT = {401, 403, 405, 406, 429, 999}


def extract_urls(text: str) -> list[str]:
    """
    Return the unique URLs in ``text`` in first-seen order.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    list of str
        URLs with trailing punctuation removed.

    Examples
    --------
    >>> extract_urls("see [a](https://x.org/a). and https://x.org/a")
    ['https://x.org/a']
    """
    seen: dict[str, None] = {}
    for u in URL_RE.findall(text):
        seen.setdefault(u.rstrip(".,;:*"), None)
    return list(seen)


def is_youtube(url: str) -> bool:
    """
    Tell whether ``url`` points to a YouTube video or playlist.

    Parameters
    ----------
    url : str
        A URL.

    Returns
    -------
    bool
        True for youtube.com and youtu.be links.

    Examples
    --------
    >>> is_youtube("https://youtu.be/kCc8FmEb1nY")
    True
    """
    host = urllib.parse.urlparse(url).netloc.lower()
    return host.endswith("youtube.com") or host == "youtu.be"


def check(url: str) -> tuple[str, str, str]:
    """
    Fetch one URL and classify it.

    Parameters
    ----------
    url : str
        The URL to check.

    Returns
    -------
    tuple of (str, str, str)
        ``(status, url, note)`` where status is ``OK``, ``WARN`` (site blocks scripts) or ``FAIL``.
    """
    target = url
    if is_youtube(url):
        target = OEMBED + urllib.parse.quote(url, safe="")
    try:
        req = urllib.request.Request(target, headers=UA)
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read(200_000)
        if is_youtube(url):
            meta = json.loads(body)
            return "OK", url, f"{meta.get('title')} — {meta.get('author_name')}"
        return "OK", url, ""
    except urllib.error.HTTPError as e:
        return ("WARN" if e.code in SOFT else "FAIL"), url, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 - any network error is a failed link
        return "FAIL", url, f"{type(e).__name__}: {e}"


def main(paths: list[str]) -> int:
    """
    Check all URLs in ``paths`` and print one line per URL.

    Parameters
    ----------
    paths : list of str
        Files to scan; empty means every lesson and quiz.

    Returns
    -------
    int
        0 when no link failed, 1 otherwise.
    """
    files = [Path(p) for p in paths] or sorted(
        [*ROOT.glob("content/**/*.md"), *ROOT.glob("quizzes/*.json")]
    )
    urls = extract_urls("\n".join(f.read_text() for f in files))
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(check, urls))
    for status, url, note in results:
        print(f"{status:4} {url}  {note}".rstrip())
    fails = sum(s == "FAIL" for s, _, _ in results)
    warns = sum(s == "WARN" for s, _, _ in results)
    print(f"\n{len(urls)} links, {fails} failed, {warns} blocked-by-site")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
