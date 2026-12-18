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


def parse_watch_page(html: str) -> tuple[str, str]:
    """
    Read a YouTube watch page and tell whether the video can be played.

    oEmbed answers HTTP 401 for live videos whose owner turned off embedding (for example
    the Stanford lecture uploads), so a 401 alone does not mean the link is dead.

    Parameters
    ----------
    html : str
        The HTML of ``https://www.youtube.com/watch?v=...``.

    Returns
    -------
    tuple of (str, str)
        ``(playability, title)``: playability is YouTube's status such as ``OK``,
        ``ERROR`` or ``LOGIN_REQUIRED`` (empty when not found); title has the
        `` - YouTube`` suffix removed.

    Examples
    --------
    >>> parse_watch_page('<title>Talk - YouTube</title>"playabilityStatus":{"status":"OK"')
    ('OK', 'Talk')
    """
    status = re.search(r'"playabilityStatus":\{"status":"([A-Z_]+)"', html)
    title = re.search(r"<title>(.*?)</title>", html, flags=re.S)
    name = title.group(1).strip().removesuffix(" - YouTube") if title else ""
    return (status.group(1) if status else ""), name


def check_youtube_page(url: str) -> tuple[str, str, str]:
    """
    Check a YouTube link through its watch page (used when oEmbed refuses it).

    Parameters
    ----------
    url : str
        A YouTube video URL.

    Returns
    -------
    tuple of (str, str, str)
        ``(status, url, note)``: ``OK`` when the video plays, else ``FAIL``.
    """
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        html = r.read(2_000_000).decode("utf-8", "replace")
    playability, title = parse_watch_page(html)
    if playability == "OK":
        return "OK", url, f"{title} (embedding disabled)"
    return "FAIL", url, f"YouTube playability {playability or 'unknown'}: {title}"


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
        if is_youtube(url) and e.code == 401:
            try:
                return check_youtube_page(url)
            except Exception as e2:  # noqa: BLE001 - fall back to a soft warning
                return "WARN", url, f"HTTP 401, watch page: {type(e2).__name__}"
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
