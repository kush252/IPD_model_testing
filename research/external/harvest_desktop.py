# -*- coding: utf-8 -*-
"""Harvest WindowsAgentArena + OSWorld instructions and pre-label them for review.

WHY THESE TWO CORPORA
---------------------
Of every OS-automation dataset surveyed on 2026-12-06, these are the only ones whose
instruction text is human-written with no qualification needed:

  WindowsAgentArena  154 tasks, MIT. Authored by the paper's authors with Microsoft
                     Windows Engineering teams. No crowdsourcing, no LLM generation.
                     Best register match to a real desktop user anywhere -- e.g.
                     "Hey, I need a quick way back to this site. Could you whip up a
                     shortcut on my desktop for me?"
  OSWorld            368 tasks, Apache-2.0. The `source` field is a real provenance
                     trail: superuser.com, YouTube tutorials, quora, stackoverflow,
                     help.ubuntu.com. Only 58 are author-written; the rest derive
                     from genuine user-posted problems.

AgentNet is 25x larger and also MIT, but its instructions were passed through an LLM
summariser that "refines vague user-written goals", so it cannot support an
externally-authored-phrasing claim without a caveat. It is kept as scale, not as
evidence. OmniACT is human-written with 4-7 paraphrases each, but its instructions
are single-widget micro-actions ("Collapse side panel", median 7 words) -- the wrong
granularity for a goal router.

WHAT THIS SCRIPT DOES NOT DO
----------------------------
It does not produce finished labels. No public dataset pairs natural-language
instructions with semantic tool calls over this tool surface -- every OS dataset's
labels are coordinate-level pyautogui.click(x, y). So the goal->tool mapping has to
be authored, and this script only proposes it. Every row goes to a human.

The proposals are deliberately conservative: where a rule is a guess it says so in
`confidence`, and the honest default is `out_of_scope`, because a large share of
these tasks (VS Code, GIMP, LibreOffice, browser *settings*) genuinely cannot be
expressed by any of the 33 tools. Those rows are not waste -- externally-authored
desktop instructions that no tool can serve are exactly the abstention material that
no public corpus provides for Windows.

REVIEW WORKFLOW
---------------
Edit `out/review_desktop.csv`. One column matters:

    correct_tool   leave BLANK to accept the proposal.
                   Otherwise write the right tool name, or `out_of_scope`,
                   or `unclear` if the instruction is genuinely ambiguous.

Then run `apply_review.py` to turn the corrected file into dataset entries.
Rows are ordered most-doubtful-first so that stopping early still buys the most.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "dataset"))

OUT_OF_SCOPE = "out_of_scope"

#: App folders whose tasks are categorically outside the 33-tool surface. Being
#: explicit beats letting a keyword rule fire on "open the file in VS Code".
UNSUPPORTED_APPS = {
    "vs_code": "code editor automation",
    "gimp": "image editing",
    "vlc": "media player control",
    "libreoffice_calc": "spreadsheet editing",
    "libreoffice_writer": "word processor editing",
    "libreoffice_impress": "presentation editing",
    "microsoft_paint": "image editing",
    "windows_calc": "calculator UI",
    "excel": "spreadsheet editing",
    "word": "word processor editing",
    "ppt": "presentation editing",
}

#: Ordered rules. First match wins, so the specific must precede the general.
#: Each entry: (compiled pattern, tool, confidence, why)
def _rules():
    R = []
    add = lambda pat, tool, conf, why: R.append(
        (re.compile(pat, re.I), tool, conf, why))

    # ── email ────────────────────────────────────────────────────────────────
    add(r"\b(forward|reply to|send)\b.{0,40}\bemail|\bemail\b.{0,30}\b(to|send)\b",
        "send_email", "low", "email + send verb; our send_email takes a recipient "
        "and body, which these tasks may not supply")
    add(r"\b(unread|check|read|look at|open).{0,20}\b(inbox|mail|email)",
        "get_unread_emails", "medium", "read-side email phrasing")
    add(r"\b(inbox|thunderbird|mailbox|e-?mail)\b", "get_unread_emails", "low",
        "mentions email but the action is unclear -- many Thunderbird tasks are "
        "filter/folder setup, which we have no tool for")

    # ── calendar ─────────────────────────────────────────────────────────────
    add(r"\b(create|add|schedule|book).{0,25}\b(event|meeting|appointment)",
        "create_event", "medium", "calendar write phrasing")
    add(r"\b(calendar|upcoming events|my schedule)\b", "get_upcoming_events", "low",
        "mentions calendar; read vs write not determined")

    # ── file_explorer ────────────────────────────────────────────────────────
    add(r"\b(rename)\b", "rename_file", "high", "explicit rename verb")
    add(r"\bcopy\b.{0,80}\b(to|into|from)\b", "copy_file", "high", "copy + destination")
    add(r"\bmove\b.{0,80}\b(to|into|from)\b", "move_file", "high", "move + destination")
    add(r"\b(delete|remove|get rid of)\b.{0,30}\b(file|folder|directory|\.\w{2,4})",
        "delete_item", "high", "delete + file object")
    add(r"\b(create|make|add)\b.{0,25}\b(folder|directory)\b", "create_folder",
        "high", "create + folder")
    add(r"\b(organis|organiz|tidy|sort out|clean up|declutter)\w*\b.{0,30}"
        r"(folder|directory|files)", "organize_files", "medium",
        "bulk tidy phrasing")
    add(r"\b(find|locate|search for|where is)\b.{0,40}"
        r"(file|\.txt|\.pdf|\.jpg|\.png|\.docx|\.xlsx|\.csv)",
        "search_files", "high", "find + a filename or extension")
    add(r"\b(list|show|what('s| is) in)\b.{0,30}\b(folder|directory|contents)\b",
        "list_directory", "medium", "list a directory")
    add(r"\b(how (big|large)|file size|last modified)\b", "get_file_metadata",
        "medium", "asks about a file's properties")
    add(r"\bopen\b.{0,25}\b(folder|directory|file explorer)\b", "open_folder",
        "medium", "open a folder for the user to look at")

    # ── research / browser ───────────────────────────────────────────────────
    add(r"\b(research|read up on|gather information|find out about)\b",
        "research_topic", "medium", "research phrasing")
    add(r"\b(search (the web|google|online)|google|look up)\b", "search_browser",
        "medium", "web query phrasing")
    add(r"\b(go to|navigate to|open|visit)\b.{0,30}(https?://|www\.|\.com|\.org)",
        "open_url", "high", "names a URL or domain")

    # ── application launching ────────────────────────────────────────────────
    add(r"^\s*(please\s+)?(open|launch|start|run)\s+\w+\s*$", "open_app", "high",
        "bare launch command")
    add(r"\b(open|launch|start)\b.{0,20}\b(notepad|calculator|paint|settings|"
        r"task manager|explorer|chrome|edge|firefox)\b", "open_app", "medium",
        "launch + a named local app")

    # ── interaction ──────────────────────────────────────────────────────────
    add(r"\b(screenshot|capture the screen)\b", "take_screenshot", "high",
        "screenshot request")
    add(r"\b(press|hit|tap)\b.{0,20}\b(ctrl|alt|shift|win)\b", "press_hotkey",
        "high", "names a modifier -- a combination")
    add(r"\b(press|hit|tap)\b.{0,15}\b(enter|escape|tab|space|delete|f\d\d?)\b",
        "press_key", "high", "names a single key")
    add(r"\b(type|enter|write)\b.{0,20}\b(text|into the|in the box)\b", "type_text",
        "medium", "typing into a field")
    add(r"\b(double[- ]click)\b", "double_click", "high", "explicit double click")
    add(r"\b(right[- ]click)\b", "right_click", "high", "explicit right click")
    add(r"\bclick\b", "click", "low",
        "bare 'click' usually refers to a GUI widget we cannot target by name")
    return R


RULES = _rules()


def norm(s):
    return " ".join(re.sub(r"\s+", " ", s or "").strip().lower().split())


def toks(s):
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", norm(s)).split() if len(w) > 2}


def jaccard(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / float(len(A | B)) if (A | B) else 0.0


#: Directory names holding a PARALLEL COPY of a corpus's tasks. WAA ships
#: examples_noctxt/ -- the same 154 tasks with context stripped -- so a loose
#: directory match reads every WAA instruction twice. Exact-dedupe hides the
#: damage, but the reported corpus size comes out wrong (308 instead of 154),
#: and a corpus size is a number that goes in the write-up.
SHADOW_DIRS = {"examples_noctxt"}


def find_roots(base):
    """Canonical task roots under `base`: outermost dirs named examples*."""
    roots = []
    for dirpath, dirnames, _f in os.walk(base):
        for d in sorted(dirnames):
            if d.startswith("examples") and d not in SHADOW_DIRS:
                roots.append(os.path.join(dirpath, d))
    return [r for r in roots
            if not any(r != o and r.startswith(o + os.sep) for o in roots)]


def collect(root, label):
    """Read every task JSON under the canonical example roots of `root`."""
    out = []
    for base in find_roots(root):
        for dirpath, _dirnames, filenames in os.walk(base):
            parts = dirpath.replace("\\", "/").split("/")
            if any(p in SHADOW_DIRS for p in parts):
                continue
            app = parts[-1]
            for fn in filenames:
                if not fn.endswith(".json"):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    with io.open(path, encoding="utf-8") as fh:
                        d = json.load(fh)
                except Exception:                               # noqa: BLE001
                    continue
                if not isinstance(d, dict):
                    continue
                instr = (d.get("instruction") or "").strip()
                if not instr or len(instr) < 8:
                    continue
                out.append({
                    "corpus": label,
                    "app": app,
                    "task_id": d.get("id") or fn[:-5],
                    "instruction": " ".join(instr.split()),
                    "provenance": (d.get("source") or "")[:160],
                })
    return out


def propose(rec):
    """-> (tool, confidence, why). Honest default is out_of_scope."""
    app = rec["app"].lower()
    if app in UNSUPPORTED_APPS:
        return (OUT_OF_SCOPE, "high",
                "app folder '%s' is %s -- no tool in the registry can express this"
                % (app, UNSUPPORTED_APPS[app]))
    text = rec["instruction"]
    for pat, tool, conf, why in RULES:
        if pat.search(text):
            return tool, conf, why
    if app in ("chrome", "msedge", "settings"):
        return (OUT_OF_SCOPE, "medium",
                "'%s' tasks are mostly browser/system *configuration* (flags, "
                "defaults, privacy toggles); we have open_url and search_browser "
                "but no settings tool" % app)
    return OUT_OF_SCOPE, "low", "no rule matched -- needs a human read"


CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(OUT, "review_desktop.csv"))
    ap.add_argument("--dup-threshold", type=float, default=0.70,
                    help="token-Jaccard above which two instructions are near-dups")
    args = ap.parse_args()

    from registry_map import TOOL_CATEGORY                      # noqa: E402

    waa = collect(os.path.join(RAW, "windowsagentarena"), "WAA")
    osw = collect(os.path.join(RAW, "osworld"), "OSWorld")
    print("collected: WAA %d, OSWorld %d" % (len(waa), len(osw)))

    # WAA wins ties: it is the Windows phrasing and ~2/3 of it was adapted FROM
    # OSWorld, so an OSWorld row matching a WAA row is the Linux original.
    kept, seen_exact = [], {}
    for rec in waa + osw:
        k = norm(rec["instruction"])
        if k in seen_exact:
            seen_exact[k]["dup_exact"] += 1
            continue
        rec["dup_exact"] = 0
        rec["near_dup_of"] = ""
        seen_exact[k] = rec
        kept.append(rec)
    print("after exact dedupe: %d (%d exact duplicates removed)"
          % (len(kept), len(waa) + len(osw) - len(kept)))

    # near-duplicates: flagged, not dropped -- a reviewer should see both
    by_app = defaultdict(list)
    for rec in kept:
        by_app[rec["app"]].append(rec)
    near = 0
    for recs in by_app.values():
        for i, a in enumerate(recs):
            if a["near_dup_of"]:
                continue
            for b in recs[i + 1:]:
                if not b["near_dup_of"] and jaccard(a["instruction"],
                                                    b["instruction"]) >= args.dup_threshold:
                    b["near_dup_of"] = a["task_id"]
                    near += 1
    print("near-duplicates flagged (kept, not dropped): %d" % near)

    for rec in kept:
        tool, conf, why = propose(rec)
        rec["suggested_tool"] = tool
        rec["suggested_category"] = (OUT_OF_SCOPE if tool == OUT_OF_SCOPE
                                     else TOOL_CATEGORY[tool])
        rec["confidence"] = conf
        rec["why"] = why

    # most-doubtful-first: low confidence and in-scope guesses need eyes most
    kept.sort(key=lambda r: (CONF_ORDER[r["confidence"]],
                             r["suggested_tool"] == OUT_OF_SCOPE,
                             r["suggested_category"], r["suggested_tool"]))

    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    cols = ["correct_tool", "suggested_tool", "suggested_category", "confidence",
            "instruction", "corpus", "app", "why", "near_dup_of", "dup_exact",
            "task_id", "provenance"]
    with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for rec in kept:
            rec["correct_tool"] = ""
            w.writerow(rec)

    print("\nwrote %s" % args.out)
    print("\nproposals by category:")
    for c, n in Counter(r["suggested_category"] for r in kept).most_common():
        print("   %-14s %4d  %5.1f%%" % (c, n, 100.0 * n / len(kept)))
    print("\nproposals by confidence:")
    for c in ("high", "medium", "low"):
        n = sum(1 for r in kept if r["confidence"] == c)
        print("   %-7s %4d" % (c, n))
    inscope = [r for r in kept if r["suggested_tool"] != OUT_OF_SCOPE]
    print("")
    print("per app (in-scope / total):")
    tot_app = Counter(r["app"] for r in kept)
    in_app = Counter(r["app"] for r in kept
                     if r["suggested_tool"] != OUT_OF_SCOPE)
    for app, n in tot_app.most_common():
        print("   %-22s %3d / %3d" % (app, in_app.get(app, 0), n))
    print("\nin scope: %d    out of scope: %d"
          % (len(inscope), len(kept) - len(inscope)))
    print("tools proposed: %d distinct" % len({r["suggested_tool"] for r in inscope}))
    print("\nREVIEW: %d rows need a human. Rows are most-doubtful-first, so "
          "reviewing\nthe top %d (all low+medium confidence) buys most of the value."
          % (len(kept), sum(1 for r in kept if r["confidence"] != "high")))
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.exit(main())
