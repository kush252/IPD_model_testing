# -*- coding: utf-8 -*-
"""Derive cell5_eval_v5.py from cell5_eval_v4.py by substitution.

Three changes, and nothing else:

 1. The anchors become v3's MEASURED numbers (the v4 file still anchors on v2).
 2. report_v4.json / preds_bench_v4.csv -> _v5, so a v4 report cannot be
    mistaken for a v5 one when both are sitting in /kaggle/working.
 3. A tool x POSITION section is appended.

(3) is the point of the file. opener-vs-continuation -- the slice that caught
the v2 defect -- lumps "middle" and "last" together as "continuation", and that
is precisely why the v3 defect got through: open_url scored 0.900 as a
continuation while being 1/5 mid-goal, because its continuation rows were all
final steps. A slice that cannot separate middle from last cannot see it.

Usage
    ./venv/Scripts/python.exe research/kaggle/make_eval_v5.py
"""
from __future__ import annotations

import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cell5_eval_v4.py")
DST = os.path.join(HERE, "cell5_eval_v5.py")

NL = chr(10)

APPEND = '''

# ===========================================================================
#  TOOL x POSITION  --  the slice that would have caught the v3 defect
# ===========================================================================
# NL is defined HERE, in the generated cell. The first version of this file used
# NL from the GENERATOR's scope, so the text below referenced a name that only
# existed while writing the file and not while running it. compile() cannot see
# that -- a NameError is a runtime event -- so build_notebook_v4.py passed it
# and the v4 kernel errored after training and eval had already succeeded.
# build_notebook_v4.py now runs pyflakes, which does catch it.
NL = chr(10)
#  opener-vs-continuation, the slice that caught v2, buckets every non-opener
#  row as "continuation". v3 scored open_url continuation at 0.900 and was
#  still 1/5 on mid-goal open_url, because all 10 of its continuation rows were
#  FINAL steps. Middle and last are different positions and the model learns
#  them separately; a metric that merges them hides exactly this.
#
#  The general claim, which is the real lesson of v2 and v3 together: the model
#  does not learn "what does this goal need next", it learns, per tool, "where
#  in a goal does this tool appear". Any tool whose training rows cluster at one
#  position is wrong at the others, and no aggregate on a bench built by the
#  same composer will show it, because the bench inherits the clustering.
#
#  So: read the MIDDLE column. A tool with rows at first/last and n=0 in the
#  middle is not passing, it is unmeasured.
# ===========================================================================
import re as _re

_CON = [", then ", " and then ", ", and then ", " after that ", ", followed by ",
        " then ", ", once that is done", " and "]
_SPLIT = _re.compile("|".join(_re.escape(c) for c in
                               sorted(_CON, key=len, reverse=True)), _re.I)


def _nclause(goal):
    """Approximate clause count. " and " also joins noun phrases, so this
    over-counts sometimes; it is applied identically to every row, and is used
    to compare positions within one bench, so the bias cancels."""
    return max(1, len([p for p in _SPLIT.split(goal) if p and p.strip()]))


def _position(d):
    goal = d["text"].split("GOAL:", 1)[-1].split(NL)[0].strip()
    n = _nclause(goal)
    if n < 2:
        return "single"
    if d["depth"] == 0:
        return "first"
    if d["depth"] >= n - 1:
        return "last"
    return "middle"


for _d in detail:                                        # noqa: F821
    _d["position"] = _position(_d)

print(NL + "=" * 74)
print(" accuracy by POSITION IN THE GOAL (middle is the v3 blind spot)")
print("=" * 74)
print("   %-10s %7s  %s" % ("position", "n", "accuracy"))
for _p in ("single", "first", "middle", "last"):
    _ds = [d for d in detail if d["position"] == _p]       # noqa: F821
    if _ds:
        print("   %-10s %7d  %.4f" % (_p, len(_ds), acc(_ds)))  # noqa: F821
    else:
        print("   %-10s %7d  --" % (_p, 0))

print(NL + " per-tool, by position. MIDDLE n=0 means UNMEASURED, not passing.")
print("   %-24s %12s %12s %12s %12s" % ("tool", "single", "first", "MIDDLE", "last"))
_starved, _weak = [], []
for _t in sorted({d["tool"] for d in detail if d["tool"]}):   # noqa: F821
    _rows = [d for d in detail if d["tool"] == _t]            # noqa: F821
    _cells = {}
    for _p in ("single", "first", "middle", "last"):
        _ds = [d for d in _rows if d["position"] == _p]
        _cells[_p] = ("%.2f (n=%2d)" % (acc(_ds), len(_ds))) if _ds else "   -- "  # noqa: F821
    _mid = [d for d in _rows if d["position"] == "middle"]
    _flag = ""
    if not _mid and len(_rows) >= 6:
        _flag = "  <- UNMEASURED mid-goal"
        _starved.append(_t)
    elif _mid and acc(_mid) < 0.75:                           # noqa: F821
        _flag = "  <- FAILS mid-goal"
        _weak.append((_t, round(acc(_mid), 3), len(_mid)))     # noqa: F821
    print("   %-24s %12s %12s %12s %12s%s"
          % (_t, _cells["single"], _cells["first"], _cells["middle"],
             _cells["last"], _flag))

print(NL + " the open_url cell specifically (v3: 2 train / 0 bench mid-goal rows,")
print(" and 1/5 on a live probe of that shape at 0.846-0.959 confidence):")
_ou_m = [d for d in detail if d["tool"] == "open_url"              # noqa: F821
         and d["position"] == "middle"]
if _ou_m:
    print("   mid-goal open_url: %d/%d = %.3f   mean conf %.3f"
          % (sum(x["correct"] for x in _ou_m), len(_ou_m), acc(_ou_m),      # noqa: F821
             sum(x["conf"] for x in _ou_m) / len(_ou_m)))
    for _d in [x for x in _ou_m if not x["correct"]]:
        print("      WRONG pred=%-13s conf=%.2f  %r"
              % (_d["pred"], _d["conf"], _d["text"].replace(NL, " | ")[:78]))
else:
    print("   NO mid-goal open_url rows in this bench -- the fix is unverified,")
    print("   exactly as it was in v3. Treat any headline as blind to it.")

report["by_position"] = {                                          # noqa: F821
    p: ({"n": len([d for d in detail if d["position"] == p]),       # noqa: F821
         "acc": round(acc([d for d in detail if d["position"] == p]), 4)}  # noqa: F821
        if [d for d in detail if d["position"] == p] else None)     # noqa: F821
    for p in ("single", "first", "middle", "last")}
report["tool_position"] = {}                                       # noqa: F821
for _t in sorted({d["tool"] for d in detail if d["tool"]}):         # noqa: F821
    _rows = [d for d in detail if d["tool"] == _t]                  # noqa: F821
    report["tool_position"][_t] = {                                 # noqa: F821
        p: ({"n": len([d for d in _rows if d["position"] == p]),
             "acc": round(acc([d for d in _rows if d["position"] == p]), 4)}  # noqa: F821
            if [d for d in _rows if d["position"] == p] else None)
        for p in ("single", "first", "middle", "last")}
report["mid_goal_unmeasured_tools"] = _starved                      # noqa: F821
report["mid_goal_failing_tools"] = _weak                            # noqa: F821

with io.open("/kaggle/working/report_v5.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))                          # noqa: F821
print(NL + "report_v5.json written (adds by_position + tool_position).")
print("The MIDDLE column is the one this build exists to move.")
'''

ANCHOR_OLD = '''#  THE ANCHORS (checkpoint v2, bench = 417 rows; see RESULTS.md and
#  research/gap_v2_baseline.json)
#
#    overall accuracy        0.976   (n=417)
#    overall macro-F1        0.974
#    empty-DONE slice        0.989   (n=265, majority 0.226)
#    STEP slice              0.939   (n=115, majority 0.513)
#    per-axis pooled         0.940   (6/7 axes fully correct)
#    GAP slice               0.963   (n=108, majority 0.407)
#    SAME slice              0.932   (n= 44, majority 0.386)'''

ANCHOR_NEW = '''#  THE ANCHORS (checkpoint v3, bench = 408 rows; see RESULTS.md and
#  research/report_v4.json)
#
#    overall accuracy        0.995   (n=408)
#    overall macro-F1        0.996
#    empty-DONE slice        0.996
#    STEP slice              0.992   (macro-F1 0.987)
#    per-axis pooled         1.000   (5/5 axes fully correct)
#    GAP slice               1.000   (n=127, all 11 pairs)
#    SAME slice              0.966
#    open_url continuation   0.900   (n= 10)  <- but all 10 are FINAL steps
#
#  v3 is saturated on everything this bench measures, so a v4/v3 delta on the
#  headline is not the point and will be noise. The point is the MIDDLE column
#  of the tool x position table at the bottom, which v3's bench could not
#  report at all (0 mid-goal open_url rows).'''


def main():
    s = io.open(SRC, encoding="utf-8").read()
    subs = [
        ("#  Cell 5 (v3) - replaces the old Cell 5 + Cell 7 eval blocks",
         "#  Cell 5 (v5) - adds the tool x position slice to the v4 cell"),
        (ANCHOR_OLD, ANCHOR_NEW),
        ('"/kaggle/working/report_v4.json"', '"/kaggle/working/report_v5.json"'),
        ("preds_bench_v4.csv", "preds_bench_v5.csv"),
        ('report_v4.json written (gap + continuation slices included).',
         'report_v5.json (interim) written -- position slice follows.'),
    ]
    for old, new in subs:
        if old not in s:
            print("FATAL: pattern not found:%s  %r" % (NL, old[:100]))
            return 1
        s = s.replace(old, new)          # all occurrences, deliberately

    s = s.rstrip() + NL + APPEND
    io.open(DST, "w", encoding="utf-8", newline="\n").write(s)
    print("wrote %s  (%d lines)" % (DST, s.count(NL) + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
