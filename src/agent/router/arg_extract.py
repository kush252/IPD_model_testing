# -*- coding: utf-8 -*-
"""Pull tool arguments out of a goal without generating anything.

WHY THIS EXISTS
---------------
Measured on this machine (research/probe_latency.py):

    correlation(planner latency, OUTPUT tokens) = +1.000
    correlation(planner latency, INPUT tokens)  = -0.818

The planner costs ~26 s per step and spends it generating ~228 tokens of prose
reasoning before it emits a tool call. Ollama's think=False does not suppress it
on LFM2.5 -- byte-identical output either way.

A Laya head picks the tool with no generation at all. But a tool without its
arguments cannot be executed, and generating arguments is what the planner was
for. So the fast path needs arguments from somewhere cheap: this module reads
them out of the goal text directly.

IT IS ALLOWED TO FAIL, AND SAYING SO IS THE POINT
--------------------------------------------------
Every extractor returns None when it is not sure, and the caller falls back to
the planner. A wrong argument is far worse than a slow one -- it types the wrong
text, opens the wrong folder, deletes the wrong file. Coverage is a nice-to-have;
precision is the requirement.

WHICH CLAUSE?
-------------
In "open notepad, type meeting notes, then press enter" the argument depends on
which step we are on. The clause index comes from how many steps are already
done, which is the same decomposition compose_multistep.py used to build the
training data, so train and inference agree about what a step is.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

#: Same connectors compose_multistep.py chains goals with. Order matters: the
#: longer, more specific forms must be tried before bare " and ".
CONNECTORS = [
    ", and then ", " and then ", ", then ", " then ", ", once that is done ",
    ", followed by ", " after that ", ", and ", " and ",
]

#: Keys pyautogui accepts as a single key press.
_SINGLE_KEYS = {
    "enter", "return", "escape", "esc", "tab", "space", "backspace", "delete",
    "up", "down", "left", "right", "home", "end", "pageup", "pagedown",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
}
_MODIFIERS = {"ctrl", "control", "alt", "shift", "win", "windows", "cmd", "super"}

#: A Windows path: quoted, or bare with a drive letter.
_PATH = re.compile(r'"([^"]{2,})"|\'([^\']{2,})\'|([A-Za-z]:\\[^\s,;"\']*)')
_URL = re.compile(r'\b((?:https?://)?(?:[\w-]+\.)+(?:com|org|net|io|dev|in|co|edu|gov)'
                  r'(?:/[^\s,;]*)?)\b', re.I)


def split_clauses(goal: str) -> List[str]:
    """Break a multi-step goal into its ordered clauses."""
    parts = [goal or ""]
    for c in CONNECTORS:
        nxt = []
        for p in parts:
            nxt.extend(re.split(re.escape(c), p, flags=re.I))
        parts = nxt
    return [p.strip(" ,.") for p in parts if p.strip(" ,.")]


def clause_for_step(goal: str, history) -> str:
    """The clause this step is working on, falling back to the whole goal.

    Returns the whole goal rather than guessing when the history is deeper than
    the clause count -- that happens on retries and recovery, where the step is
    not simply 'the next clause'.
    """
    clauses = split_clauses(goal)
    i = len(history or [])
    if not clauses:
        return goal or ""
    return clauses[i] if i < len(clauses) else goal or ""


# ── per-argument extractors; each returns None when unsure ───────────────────

def _quoted(text: str) -> Optional[str]:
    m = re.search(r'"([^"]+)"|\'([^\']+)\'', text)
    if not m:
        return None
    return next((g for g in m.groups() if g), None)


#: Trailing noise on a path: "... in D:\x\y please", "... D:\x folder".
_PATH_TAIL = re.compile(r"\s+(?:folder|directory|dir|please|now|thanks)\s*$", re.I)

#: Phrases that introduce HOW to do something rather than WHAT to act on.
#: "run notepad via cmd" -> the app is notepad, not "notepad via cmd".
_METHOD = re.compile(r"\s+(?:via|using|from|with|through|by|in)\s+", re.I)

# ── noise stripping ─────────────────────────────────────────────────────────
# Politeness, filler and method phrases wrap almost every real instruction, and
# leaving any of it in produces a wrong argument rather than a missing one:
# "notepad now", "hello world for me", "best laptops under 50000 when you get a
# sec". Strip it from the clause ONCE, before any extractor runs, instead of
# teaching every regex about it separately.

#: How the action is performed. Everything from here on is method, not object.
_METHOD_TAIL = re.compile(
    r"\s+(?:via|using|through|with|from|by)\s+(?:the\s+)?"
    r"(?:cmd|command[\s-]?(?:line|prompt)|terminal|console|run\s*box|"
    r"start\s*menu|windows\s*search|search\s*bar|explorer|file\s*explorer)\b.*$",
    re.I)

#: Politeness and filler, possibly stacked: "now please thanks".
#
#: `thank+s` rather than `thanks` so a doubled letter from the typo augmenter
#: ("thankks") is absorbed too. That cost one of three precision errors in the
#: 2026-12-08 eval. Written as a general tolerance rather than a literal
#: "thankks" alternative: enumerating observed misspellings is whack-a-mole,
#: and a survey of every trailing word in all three splits found no other
#: misspelt filler occurring even three times, so there is no list to enumerate.
_FILLER_TAIL = re.compile(
    r"(?:[\s,?.!]*\b(?:please|pls|thank+s|thank\s*you|now|for\s*me|asap|"
    r"if\s+you\s+can|when\s+you\s+get\s+a\s+sec|would\s+you|ok|okay)\b)+"
    r"[\s,?.!]*$", re.I)

#: Lead-ins that are about the request, not its content.
_LEAD = re.compile(
    r"^\s*(?:pls|please|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to|"
    r"i\s+need\s+you\s+to|i\s+want\s+to|i\s+need\s+to|"
    r"use\s+(?:windows\s+search|the\s+start\s+menu)\s+to|"
    r"go\s+ahead\s+and|just)\s+", re.I)


def _strip_noise(text: str) -> str:
    """Remove politeness, lead-ins and method phrases from a clause."""
    t = " ".join((text or "").split())
    for _ in range(3):                       # lead-ins stack: "pls can you ..."
        new = _LEAD.sub("", t)
        if new == t:
            break
        t = new
    t = _METHOD_TAIL.sub("", t)
    t = _FILLER_TAIL.sub("", t)
    return t.strip().strip(",.?!")


def _path(text: str) -> Optional[str]:
    """A Windows path. Must cope with spaces -- D:\\Kush\\2nd Year\\... is real.

    A space cannot terminate the match or every path with a space in it is
    truncated (that bug produced 'D:\\Kush\\2nd'). Commas can, because paths here
    never contain one and a trailing clause often follows: "list D:\\x, not the
    folders".
    """
    q = _quoted(text)
    if q and ("\\" in q or "/" in q):
        return q.strip()
    m = re.search(r"([A-Za-z]:\\[^,;\"']*)", text or "")
    if not m:
        return None
    v = m.group(1).strip().strip(".?!")

    # Stop before a SECOND path. "copy all the notes from D:\a\temp into
    # D:\Kush\archive" otherwise yields "D:\a\temp into D:\Kush\archive",
    # because the backslash rule below happily spans both. Two-path operations
    # are in DEFER anyway, but a one-path tool can still meet a sentence that
    # mentions two.
    second = re.search(r"\s[A-Za-z]:\\", v)
    if second:
        v = v[:second.start()].strip()

    # Trailing prose runs straight on from the path: "... IPD\temp by topic",
    # "... Downloads for me", "... temp in explorer". Keep tokens up to the LAST
    # one containing a backslash; everything after it is commentary.
    #
    # Limitation, accepted on purpose: a path whose FINAL segment contains a
    # space ("D:\My Documents") is truncated to "D:\My". That is a wrong answer,
    # so it would be better to return None -- but it cannot be told apart from
    # "D:\Kush for me" without touching the disk. Precision beats coverage here
    # and such a path should be quoted in the goal, which the branch above
    # handles exactly.
    toks = v.split(" ")
    last = max((i for i, t in enumerate(toks) if "\\" in t), default=0)
    v = " ".join(toks[:last + 1]).strip()
    v = _PATH_TAIL.sub("", v).strip()

    # Strip trailing punctuation AGAIN, after the truncation above.
    # The earlier .strip(".?!") ran on the whole match, which for
    # "what is inside D:\Kush\...\temp? now" ends in "now" -- so it removed
    # nothing, and the truncation then kept "...\temp?" with the question mark
    # welded to the final token. That was one of three precision errors in the
    # 2026-12-08 eval. Only punctuation is stripped, never a path character.
    v = v.rstrip(" \t.?!,;:")
    return v or None


def _filename(text: str) -> Optional[str]:
    """A file, not the folder holding it.

    get_file_metadata takes a file. Using the generic path extractor returned
    the DIRECTORY for "what is the size of report.pdf in D:\\...\\temp", which is
    a different question. Prefer a full path ending in an extension, else the
    bare filename.
    """
    full = re.search(r"([A-Za-z]:\\[^\s,;\"']*\.[A-Za-z0-9]{1,5})\b", text or "")
    if full:
        return full.group(1)
    bare = re.search(r"\b([\w.-]+\.[A-Za-z0-9]{1,5})\b", text or "")
    return bare.group(1) if bare else None


def _app(text: str) -> Optional[str]:
    # "find notepad through the start menu" used to return "menu": re.search
    # takes the LEFTMOST verb match and "start" occurs inside "start menu".
    # Stripping the method phrase first removes the decoy entirely.
    m = re.search(r"\b(?:open|launch|start|run|bring up|fire up|boot up|"
                  r"pull up|get me|find|go into)\s+(?:the\s+)?(.{2,60}?)\s*$",
                  _strip_noise(text), re.I)
    if not m:
        return None
    name = _METHOD.split(m.group(1), 1)[0]
    name = re.sub(r"\s+(?:app|application|window|program|please)\s*$", "", name,
                  flags=re.I)
    name = name.strip().strip(".,?!")
    # "open it", "open that" carry no name. Nor does anything with a path in it.
    if name.lower() in {"it", "that", "this", "them", "one", ""}:
        return None
    if "\\" in name or "/" in name or len(name.split()) > 3:
        return None
    return name


def _type_text(text: str) -> Optional[str]:
    q = _quoted(text)
    if q:
        return q
    m = re.search(r"\b(?:type|write|enter|input)\s+(?:out\s+|in\s+)?(.+)$",
                  _strip_noise(text), re.I)
    if not m:
        return None
    v = m.group(1).strip().strip(".,?!")
    return v or None


def _key(text: str) -> Optional[str]:
    m = re.search(r"\b(?:press|hit|push|tap)\s+(?:the\s+)?([\w +]{1,30})",
                  (text or ""), re.I)
    if not m:
        return None
    raw = m.group(1).strip().lower()
    raw = re.sub(r"\s+(key|button|arrow)$", "", raw).strip()
    raw = {"return": "enter", "esc": "escape"}.get(raw, raw)
    return raw if raw in _SINGLE_KEYS else None


def _hotkey(text: str) -> Optional[List[str]]:
    m = re.search(r"\b(?:press|hit|push)\s+(?:the\s+)?([\w]+(?:\s*\+\s*|\s+)"
                  r"[\w]+(?:\s*\+\s*|\s+)?[\w]*)", (text or ""), re.I)
    if not m:
        return None
    parts = [p for p in re.split(r"[\s+]+", m.group(1).strip().lower()) if p]
    parts = [{"control": "ctrl", "windows": "win", "super": "win"}.get(p, p)
             for p in parts]
    if len(parts) < 2 or parts[0] not in _MODIFIERS:
        return None
    return parts


def _url(text: str) -> Optional[str]:
    m = _URL.search(text or "")
    if not m:
        return None
    u = m.group(1)
    return u if u.startswith("http") else "https://" + u


#: Politeness and filler that trails a query: "... under 50000? please thanks".
_QUERY_TAIL = re.compile(r"[\s,?.!]*(?:please|for me|thanks|thank you|now)[\s,?.!]*$",
                         re.I)


def _query(text: str) -> Optional[str]:
    """The thing being searched for, without the verb that introduced it.

    The lead-in can be several words -- "search the web for the weather in X" --
    and leaving any of it in produces "for the weather in X", which is a
    different query. So consume the whole lead-in including a trailing "for" and
    a leading article.
    """
    # "ab+o+ut" rather than "about" on purpose: the dataset's INV_var rows carry
    # deliberate typos ("find out aboout quantum computing"), and a query that
    # keeps the misspelt preposition is a different query.
    m = re.search(
        r"\b(?:web\s+search|search\s+results|search(?:\s+the\s+web)?"
        r"(?:\s+online)?|google|look\s+up|find\s+out|"
        r"what\s+does\s+the\s+internet\s+say|what(?:'s|\s+is|\s+are)|"
        r"how\s+much|how\s+many|tell\s+me|background|read\s+up|research)"
        r"(?:\s+for|\s+ab+o+ut|\s+on)?\s+(?:the\s+|a\s+|an\s+)?(.+)$",
        _strip_noise(text), re.I)
    if not m:
        return None
    v = m.group(1).strip()
    v = _QUERY_TAIL.sub("", v).strip().strip(".,?!")
    return v or None


#: tool -> (arg name, extractor). Tools absent here always defer to the planner.
EXTRACTORS = {
    "open_app":                ("app_name",  _app),
    "open_application_gui":    ("app_name",  _app),
    "open_application_cmd":    ("app_name",  _app),
    "type_text":               ("text",      _type_text),
    "press_key":               ("key",       _key),
    "press_hotkey":            ("keys",      _hotkey),
    "open_url":                ("url",       _url),
    "search_browser":          ("query",     _query),
    "research_topic":          ("topic",     _query),
    "list_directory":          ("directory", _path),
    "get_all_file_names":      ("directory", _path),
    "open_folder":             ("directory", _path),
    "organize_files":          ("directory", _path),
    "get_file_metadata":       ("path",      _filename),
}

#: Tools that genuinely take no arguments -- always safe on the fast path.
NO_ARGS = {"take_screenshot", "get_mouse_position", "get_unread_emails",
           "get_upcoming_events", "list_research"}

#: Never extracted, always deferred. Two-path operations (a source AND a
#: destination) and anything destructive: inferring the second path from one
#: sentence is how files get written to the wrong place. Mouse coordinates are
#: not in the text at all.
DEFER = {"move_file", "copy_file", "rename_file", "create_folder", "delete_item",
         "search_files", "click", "double_click", "right_click", "move_mouse",
         "send_email", "create_event", "wait_for_new_email", "read_research"}


def extract_args(tool: str, goal: str, history=None) -> Optional[Dict[str, Any]]:
    """Arguments for `tool` on this step, or None to defer to the planner.

    None is a normal, expected answer. The caller must treat it as "use the
    planner", never as "run with no arguments".
    """
    if tool in NO_ARGS:
        return {}
    if tool in DEFER or tool not in EXTRACTORS:
        return None

    name, fn = EXTRACTORS[tool]
    clause = clause_for_step(goal, history)

    value = fn(clause)
    if value is None and len(split_clauses(goal)) <= 1:
        # Only retry against the whole goal when there is just one clause, i.e.
        # when "the whole goal" and "this clause" are the same text and the
        # retry is free.
        #
        # Falling back on a MULTI-clause goal was measured doing real damage: on
        # "look up best laptops on google then snap what is on screen, once that
        # is done run notepad" the clause extractor correctly declined, the
        # fallback scanned the whole goal and returned "then snap what is on
        # screen, once that is done run notepad" as the search query. A decline
        # costs one planner call; that answer searches the web for nonsense.
        value = fn(goal or "")
    if value is None:
        return None
    return {name: value}


__all__ = ["extract_args", "split_clauses", "clause_for_step", "EXTRACTORS",
           "NO_ARGS", "DEFER"]
