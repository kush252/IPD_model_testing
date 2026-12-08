# -*- coding: utf-8 -*-
"""Add the tool x position slice to cell_tool_head.py.

Why this file exists rather than an edit: cell_tool_head.py reports openers vs
continuations, which is the slice that caught the v2 category defect and the
slice that MISSED the v3 one. It buckets every non-opener row as
"continuation", so a tool that is perfect as a final step and broken as a
middle step averages out to passing. That exact average -- 0.900 -- was
reported as a fix twice, and the same checkpoint scored 0/8 on the middle rows.

The tool head is the fast path's gate 1. Shipping it measured the same way
would reproduce the same blind spot one layer down, where the consequence is
not a mis-scored report but a wrong action on the user's desktop.

Usage
    ./venv/Scripts/python.exe research/kaggle/make_tool_eval_v2.py
"""
from __future__ import annotations

import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cell_tool_head.py")
DST = os.path.join(HERE, "cell_tool_head_v2.py")
NL = chr(10)

APPEND = '''

# ===========================================================================
#  TOOL x POSITION  --  do not ship this head on the opener/continuation split
# ===========================================================================
#  The category head scored open_url continuation 0.900 across two checkpoints
#  while scoring 0/8 on the subset where open_url sits MID-goal, because all
#  its continuation rows were final steps. "Continuation" is two populations.
#
#  Read the MIDDLE column. n=0 there means unmeasured, not passing.
# ===========================================================================
import re as _re2

_CON2 = [", then ", " and then ", ", and then ", " after that ",
         ", followed by ", " then ", ", once that is done", " and "]
_SPLIT2 = _re2.compile("|".join(_re2.escape(c) for c in
                                 sorted(_CON2, key=len, reverse=True)),
                       _re2.I)
NL2 = chr(10)


def _nclause2(goal):
    return max(1, len([p for p in _SPLIT2.split(goal) if p and p.strip()]))


def _pos2(d):
    goal = d["text"].split("GOAL:", 1)[-1].split(NL2)[0].strip()
    n = _nclause2(goal)
    if n < 2:
        return "single"
    if d["depth"] == 0:
        return "first"
    if d["depth"] >= n - 1:
        return "last"
    return "middle"


for _d in detail:
    _d["position"] = _pos2(_d)

print(NL2 + "=" * 74)
print(" tool head accuracy by POSITION IN THE GOAL")
print("=" * 74)
print("   %-10s %7s %10s %10s" % ("position", "n", "exact", "category"))
for _p in ("single", "first", "middle", "last"):
    _ds = [d for d in detail if d["position"] == _p]
    if _ds:
        print("   %-10s %7d %10.4f %10.4f"
              % (_p, len(_ds), _acc(_ds),
                 _acc(_ds, key=lambda d: TOOL_CATEGORY.get(d["gold"])
                      == TOOL_CATEGORY.get(d["pred"]))))
    else:
        print("   %-10s %7d        --         --" % (_p, 0))

print(NL2 + " per-tool. MIDDLE n=0 means UNMEASURED.")
print("   %-24s %11s %11s %11s %11s" % ("tool", "single", "first", "MIDDLE",
                                        "last"))
_unmeasured, _failing = [], []
for _t in sorted({d["gold"] for d in detail}):
    _rows = [d for d in detail if d["gold"] == _t]
    _cells = {}
    for _p in ("single", "first", "middle", "last"):
        _ds = [d for d in _rows if d["position"] == _p]
        _cells[_p] = ("%.2f (n=%2d)" % (_acc(_ds), len(_ds))) if _ds else "   --  "
    _mid = [d for d in _rows if d["position"] == "middle"]
    _flag = ""
    if not _mid and len(_rows) >= 6:
        _flag = "  <- UNMEASURED mid-goal"
        _unmeasured.append(_t)
    elif _mid and _acc(_mid) < 0.75:
        _flag = "  <- FAILS mid-goal"
        _failing.append((_t, round(_acc(_mid), 3), len(_mid)))
    print("   %-24s %11s %11s %11s %11s%s"
          % (_t, _cells["single"], _cells["first"], _cells["middle"],
             _cells["last"], _flag))

# A gate fitted on all rows is not a gate for the rows that actually fail.
_mid_all = [d for d in detail if d["position"] == "middle"]
if _mid_all:
    _mr = [d["conf"] for d in _mid_all if d["gold"] == d["pred"]]
    _mw = [d["conf"] for d in _mid_all if d["gold"] != d["pred"]]
    print(NL2 + " confidence on MIDDLE rows only (this is what FAST_PATH_"
          "CONFIDENCE must survive):")
    print("   correct mean %.4f (n=%d)"
          % (sum(_mr) / len(_mr), len(_mr)) if _mr else "   none correct")
    if _mw:
        print("   wrong   mean %.4f (n=%d)  max %.4f"
              % (sum(_mw) / len(_mw), len(_mw), max(_mw)))
        print("   -> a threshold below %.4f does NOT reject the worst mid-goal"
              % max(_mw))
        print("      error. The category head's equivalent errors sat at")
        print("      0.846-0.959, far above its 0.35 gate, so they were acted")
        print("      on rather than deferred. Do not raise the fast path's")
        print("      share of decisions until this line is acceptable.")
    else:
        print("   no mid-goal errors")

report["by_position"] = {
    p: ({"n": len([d for d in detail if d["position"] == p]),
         "exact": round(_acc([d for d in detail if d["position"] == p]), 4)}
        if [d for d in detail if d["position"] == p] else None)
    for p in ("single", "first", "middle", "last")}
report["tool_position"] = {}
for _t in sorted({d["gold"] for d in detail}):
    _rows = [d for d in detail if d["gold"] == _t]
    report["tool_position"][_t] = {
        p: ({"n": len([d for d in _rows if d["position"] == p]),
             "exact": round(_acc([d for d in _rows if d["position"] == p]), 4)}
            if [d for d in _rows if d["position"] == p] else None)
        for p in ("single", "first", "middle", "last")}
report["mid_goal_unmeasured_tools"] = _unmeasured
report["mid_goal_failing_tools"] = _failing
if _mid_all:
    _mw2 = [d["conf"] for d in _mid_all if d["gold"] != d["pred"]]
    report["mid_goal_worst_wrong_conf"] = round(max(_mw2), 4) if _mw2 else None

with io.open("/kaggle/working/tool_head_report.json", "w",
             encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print(NL2 + "tool_head_report.json rewritten with by_position + tool_position.")
'''


def main():
    s = io.open(SRC, encoding="utf-8").read()
    if "import re as _re" not in s:
        # the appended block uses _re2 only, so no dependency on the original
        pass
    s = s.rstrip() + NL + APPEND
    io.open(DST, "w", encoding="utf-8", newline="\n").write(s)
    print("wrote %s (%d lines)" % (DST, s.count(NL) + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
