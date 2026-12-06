"""
Research tools — the agent's only inbound channel for web *content*.

`search_browser` merely opens a browser tab and returns True; nothing the page
says ever comes back to the model. These tools close that gap: they fetch the
pages, extract the readable text, **write it to disk**, and hand the policy back
a short digest plus a `research_id`.

The storage is the point. A 1.5-2.6B policy model cannot hold a few thousand
words of source material in its context, and the history window truncates every
past result anyway (see config.HISTORY_RESULT_CHARS). So the model is never
asked to remember the content — it is told, in the result string itself, that
the text is on disk and exactly which call retrieves it:

    research_topic("agentic ai")  -> digest + research_id, full text saved
    read_research(research_id)    -> a readable window of the stored text
    list_research()               -> what has been stored by any earlier run

Nothing here needs a third-party package: urllib and html.parser are stdlib, so
requirements.txt is unchanged. No API key is required.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import List, Optional

# ── storage location ─────────────────────────────────────────────────────────
# <repo root>/research_store, overridable so runs can be sandboxed in tests.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
STORE_DIR = os.environ.get("RESEARCH_STORE") or os.path.join(_REPO_ROOT, "research_store")
INDEX_PATH = os.path.join(STORE_DIR, "index.json")

USER_AGENT = "Mozilla/5.0 (compatible; LayaResearchAgent/1.0; local desktop agent)"
FETCH_TIMEOUT = 15          # seconds per request
MAX_BYTES_PER_PAGE = 400_000
MAX_CHARS_STORED_PER_SOURCE = 20_000
POLITE_DELAY = 0.8          # seconds between fetches to the open web
DEFAULT_READ_CHARS = 1500   # window size returned by read_research


# ─────────────────────────────────────────────────────────────────────────────
# HTML -> readable text (stdlib only)
# ─────────────────────────────────────────────────────────────────────────────
_SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "section", "article",
               "h1", "h2", "h3", "h4", "h5", "h6"}


class _TextExtractor(HTMLParser):
    """Collect visible text, dropping scripts/styles/navigation chrome."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: List[str] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._in_title and not self.title:
            self.title = data.strip()
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        lines = [ln.strip() for ln in raw.split("\n")]
        # Drop one- or two-word nav fragments; keep real sentences.
        keep = [ln for ln in lines if len(ln) > 2 and (len(ln.split()) > 2 or ln.endswith("."))]
        out = "\n".join(keep)
        return re.sub(r"\n{3,}", "\n\n", out).strip()


def _html_to_text(html: str) -> (str, str):
    """Return (title, readable_text). Never raises."""
    try:
        p = _TextExtractor()
        p.feed(html)
        return p.title, p.text()
    except Exception:
        stripped = re.sub(r"<[^>]+>", " ", html)
        return "", re.sub(r"\s+", " ", stripped).strip()


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "html" not in ctype and "text" not in ctype:
            raise ValueError("not a text/html page (%s)" % (ctype or "unknown"))
        raw = resp.read(MAX_BYTES_PER_PAGE)
    charset = "utf-8"
    m = re.search(r"charset=([\w-]+)", ctype)
    if m:
        charset = m.group(1)
    return raw.decode(charset, errors="replace")


# ─────────────────────────────────────────────────────────────────────────────
# Search (DuckDuckGo lite endpoint — no API key)
# ─────────────────────────────────────────────────────────────────────────────
class _ResultLinkParser(HTMLParser):
    """Pull result URLs and their anchor text out of the DDG lite/html page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._href = None
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        a = dict(attrs)
        href = a.get("href", "")
        cls = a.get("class", "") or ""
        if "result__a" in cls or "result-link" in cls or _is_external(href):
            self._href = _clean_ddg_href(href)
            self._buf = []

    def handle_data(self, data):
        if self._href is not None:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href:
            title = " ".join("".join(self._buf).split())
            if self._href.startswith("http") and title:
                self.results.append((title, self._href))
            self._href = None
            self._buf = []


_DDG_SKIP = ("duckduckgo.com", "javascript:", "#")


def _is_external(href: str) -> bool:
    return href.startswith("http") or href.startswith("//duckduckgo.com/l/")


def _clean_ddg_href(href: str) -> str:
    """DDG wraps results as /l/?uddg=<encoded>. Unwrap to the real URL."""
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        try:
            q = urllib.parse.urlparse(href).query
            target = urllib.parse.parse_qs(q).get("uddg", [""])[0]
            if target:
                return urllib.parse.unquote(target)
        except Exception:
            pass
    return href


def _search(query: str, limit: int) -> List[tuple]:
    """Return [(title, url), ...] from DuckDuckGo. Empty list on failure."""
    for endpoint in ("https://lite.duckduckgo.com/lite/?q=",
                     "https://html.duckduckgo.com/html/?q="):
        try:
            html = _fetch(endpoint + urllib.parse.quote_plus(query))
        except Exception:
            continue
        p = _ResultLinkParser()
        try:
            p.feed(html)
        except Exception:
            pass
        seen, out = set(), []
        for title, url in p.results:
            dom = urllib.parse.urlparse(url).netloc.lower()
            if not dom or any(s in url for s in _DDG_SKIP) or dom in seen:
                continue
            seen.add(dom)
            out.append((title, url))
            if len(out) >= limit:
                break
        if out:
            return out
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Store
# ─────────────────────────────────────────────────────────────────────────────
def _load_index() -> list:
    try:
        with open(INDEX_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_index(index: list) -> None:
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)


def _next_id(index: list) -> str:
    """Short, sequential and easy for a small model to copy back: res_001."""
    n = 0
    for e in index:
        m = re.fullmatch(r"res_(\d+)", str(e.get("id", "")))
        if m:
            n = max(n, int(m.group(1)))
    return "res_%03d" % (n + 1)


def _resolve_id(index: list, research_id: str) -> Optional[dict]:
    """Accept the exact id, or fall back to matching the stored query text —
    a weak model is far likelier to echo the topic than the identifier."""
    key = str(research_id or "").strip().strip("'\"").lower()
    if not key:
        return None
    for e in index:
        if str(e["id"]).lower() == key:
            return e
    if not key.startswith("res_"):
        for e in index:
            if key in str(e.get("query", "")).lower():
                return e
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Public tools
# ─────────────────────────────────────────────────────────────────────────────
def research_topic(query: str, max_sources: int = 3) -> str:
    """
    Search the web for `query`, read the top pages, and SAVE their text to disk.

    Returns a short digest that names the research_id under which the full text
    is stored. The content is deliberately NOT returned in full: it is on disk,
    and read_research() retrieves it whenever it is needed.
    """
    query = str(query or "").strip().strip("'\"")
    if not query:
        return "ERROR: research_topic needs a 'query' (the topic to look up)."
    try:
        max_sources = max(1, min(int(max_sources), 5))
    except (TypeError, ValueError):
        max_sources = 3

    print("[Research] Searching the web for: %r" % query)
    hits = _search(query, max_sources)
    if not hits:
        return ("ERROR: web search returned no usable results for %r. "
                "The network may be unavailable. Nothing was stored." % query)

    index = _load_index()
    rid = _next_id(index)
    folder = os.path.join(STORE_DIR, rid)
    os.makedirs(folder, exist_ok=True)

    sources, notes, total = [], [], 0
    for i, (title, url) in enumerate(hits, 1):
        if i > 1:
            time.sleep(POLITE_DELAY)
        print("[Research] Fetching (%d/%d) %s" % (i, len(hits), url[:80]))
        try:
            page_title, text = _html_to_text(_fetch(url))
        except Exception as e:
            print("[Research]   skipped: %s" % e)
            continue
        if len(text) < 200:
            print("[Research]   skipped: too little readable text")
            continue
        text = text[:MAX_CHARS_STORED_PER_SOURCE]
        name = page_title or title
        with open(os.path.join(folder, "source_%d.txt" % i), "w", encoding="utf-8") as f:
            f.write("TITLE: %s\nURL: %s\n\n%s" % (name, url, text))
        sources.append({"n": i, "title": name[:120], "url": url, "chars": len(text)})
        notes.append("## [%d] %s\nURL: %s\n\n%s" % (i, name, url, text))
        total += len(text)

    if not sources:
        return ("ERROR: found %d result(s) for %r but none could be read "
                "(blocked, non-HTML, or empty). Nothing was stored." % (len(hits), query))

    with open(os.path.join(folder, "notes.md"), "w", encoding="utf-8") as f:
        f.write("# Research: %s\n\n%s" % (query, "\n\n---\n\n".join(notes)))
    entry = {"id": rid, "query": query, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "sources": sources, "total_chars": total, "folder": folder}
    index.append(entry)
    _save_index(index)
    print("[Research] Stored %d source(s), %d chars as %s" % (len(sources), total, rid))

    # The first two lines carry the identifier, because later prompts truncate
    # each past result to config.HISTORY_RESULT_CHARS characters.
    lines = [
        "OK: researched %r — %d source(s) read and SAVED." % (query, len(sources)),
        "STORED AS research_id='%s'  (%d characters on disk)." % (rid, total),
        "You do NOT need to remember this text. To read it later, call:",
        "    read_research(research_id='%s')" % rid,
        "",
        "Sources stored:",
    ]
    for s in sources:
        dom = urllib.parse.urlparse(s["url"]).netloc
        lines.append("  [%d] %s  (%s, %d chars)" % (s["n"], s["title"], dom, s["chars"]))
    preview = re.sub(r"\s+", " ", notes[0].split("\n\n", 1)[-1])[:320]
    lines += ["", "Preview of source [1]:", "  " + preview + "…"]
    return "\n".join(lines)


def read_research(research_id: str, start: int = 0,
                  max_chars: int = DEFAULT_READ_CHARS) -> str:
    """
    Read back text saved earlier by research_topic.

    `research_id` is the id returned by research_topic (e.g. 'res_001'); the
    topic text also works. Long material is returned one window at a time, and
    the result states how to request the next window.
    """
    index = _load_index()
    if not index:
        return ("ERROR: nothing has been researched yet. "
                "Call research_topic(query='<topic>') first.")
    entry = _resolve_id(index, research_id)
    if not entry:
        known = ", ".join("%s (%s)" % (e["id"], e["query"][:30]) for e in index[-5:])
        return ("ERROR: no stored research matches %r. Available: %s"
                % (research_id, known))

    path = os.path.join(entry.get("folder") or os.path.join(STORE_DIR, entry["id"]),
                        "notes.md")
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return "ERROR: stored research %s could not be read (%s)." % (entry["id"], e)

    try:
        start = max(0, int(start))
        max_chars = max(200, min(int(max_chars), 6000))
    except (TypeError, ValueError):
        start, max_chars = 0, DEFAULT_READ_CHARS

    total = len(content)
    if start >= total:
        return ("OK: end of stored research '%s' reached (%d characters total). "
                "Nothing further to read." % (entry["id"], total))

    window = content[start:start + max_chars]
    end = start + len(window)
    head = ("OK: stored research '%s' on %r — characters %d-%d of %d."
            % (entry["id"], entry["query"], start, end, total))
    tail = ("MORE AVAILABLE: call read_research(research_id='%s', start=%d) "
            "for the next part." % (entry["id"], end)) if end < total else \
           "END OF STORED RESEARCH — this was the final part."
    return "%s\n--- stored content ---\n%s\n--- end of window ---\n%s" % (head, window, tail)


def list_research(query: str = "") -> str:
    """
    List research already saved on disk, by this run or any earlier one.

    Use this before researching a topic again: if it is already stored, read it
    with read_research instead of fetching it a second time.
    """
    index = _load_index()
    if not index:
        return ("OK: no research has been stored yet. "
                "Call research_topic(query='<topic>') to gather and save some.")
    needle = str(query or "").strip().lower()
    rows = [e for e in index if not needle or needle in str(e.get("query", "")).lower()]
    if not rows:
        return ("OK: nothing stored matches %r, though %d other topic(s) are saved. "
                "Call research_topic to gather it." % (query, len(index)))
    lines = ["OK: %d stored research item(s)%s. Read any of them with "
             "read_research(research_id=...):" % (len(rows), " matching %r" % query if needle else "")]
    for e in rows[-10:]:
        lines.append("  %s  %r — %d source(s), %d chars, saved %s"
                     % (e["id"], e["query"][:60], len(e.get("sources", [])),
                        e.get("total_chars", 0), e.get("created", "?")))
    return "\n".join(lines)
