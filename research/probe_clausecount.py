# -*- coding: utf-8 -*-
"""Does the router track its position in a goal with THREE or more clauses?

The dry run surfaced one disagreement that turns out to be a real residual
defect, narrower than v2's but the same family:

    "search X then open youtube"                        after search -> browser 0.764  CORRECT
    "search X then open youtube and take a screenshot"  after search -> interaction 0.923  WRONG
    "search X then open youtube and take a screenshot"  after search, open_url
                                                                      -> interaction 0.945  correct

With two clauses it continues correctly. With three it jumps to the LAST
clause's category and ignores the middle one. That is not the v2 bug -- v2
stayed on the FIRST clause -- but it is the same underlying weakness: the
position in the goal is not being tracked, only the set of actions mentioned.

This probe asks whether the training and bench splits can even see that. If
3-clause middle positions are rare in train, the model has no reason to learn
them; if they are rare in BENCH, the 0.995 headline is not evidence about them
either way, which would make this a blind spot rather than a regression.

Counting is done on the goal text's connectors, since the chain length is not
stored per row.

Usage
    ./venv/Scripts/python.exe research/probe_clausecount.py
"""
from __future__ import annotations

import collections
import csv
import io
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

OUT = "research/dataset/out"

# compose_multistep.CONNECTORS, plus the authored variants seen in seeds.
CONNECTORS = [", then ", " and then ", ", and then ", " after that ",
              ", followed by ", " then ", ", once that is done", " and "]
_SPLIT = re.compile("|".join(re.escape(c) for c in sorted(
    CONNECTORS, key=len, reverse=True)), re.I)


def clauses(goal):
    """Clause count. Approximate by construction -- " and " also joins noun
    phrases ("notes and drafts"), so this OVER-counts occasionally. It is used
    only to compare the shape of train against bench, where the same bias
    applies to both, so the comparison survives the imprecision."""
    parts = [p for p in _SPLIT.split(goal) if p and p.strip()]
    return max(1, len(parts))


def main():
    for split in ("train", "bench"):
        p = os.path.join(OUT, "meta_%s.csv" % split)
        rows = [r for r in csv.DictReader(io.open(p, encoding="utf-8-sig"))
                if r.get("test_type") != "TERM" and r.get("tool")]
        print("=" * 72)
        print(" meta_%s.csv -- %d non-TERM rows" % (split, len(rows)))
        print("=" * 72)

        grid = collections.defaultdict(list)
        for r in rows:
            goal = r["text"].split("GOAL:", 1)[1].split("\n")[0].strip()
            done = r["text"].split("DONE:")[1].split("NEXT:")[0].strip() \
                if "DONE:" in r["text"] else ""
            depth = 0 if (not done or done == "(nothing yet)") else done.count("->")
            n = clauses(goal)
            grid[(n, depth)].append(r)

        print("   rows by (clause count, depth). The cells that matter are")
        print("   MIDDLE positions: clauses >= 3 with 0 < depth < clauses-1,")
        print("   because those are the only ones where jumping to the last")
        print("   clause is distinguishable from continuing correctly.\n")
        print("   %-8s %-7s %6s   %s" % ("clauses", "depth", "rows", "position"))
        middle = []
        for k in sorted(grid):
            n, d = k
            v = grid[k]
            if n < 2:
                pos = "single clause"
            elif d == 0:
                pos = "first"
            elif d >= n - 1:
                pos = "last"
            else:
                pos = "MIDDLE  <-- the untested case"
                middle.extend(v)
            print("   %-8d %-7d %6d   %s" % (n, d, len(v), pos))

        print("\n   middle-position rows: %d of %d (%.1f%%)"
              % (len(middle), len(rows), 100.0 * len(middle) / len(rows)))
        if middle:
            cats = collections.Counter(r["category"] for r in middle)
            print("   their gold categories: %s" % dict(cats.most_common()))
            tools = collections.Counter(r["tool"] for r in middle)
            print("   their gold tools: %s" % dict(tools.most_common(8)))
            print("\n   samples:")
            for r in middle[:5]:
                g = r["text"].split("GOAL:", 1)[1].split("\n")[0].strip()
                print("      [%s] %r" % (r["category"], g[:88]))
        print()

    print("=" * 72)
    print(" READ")
    print("=" * 72)
    print(" If middle-position rows are a small fraction of BENCH, then the")
    print(" 0.995 headline says nothing about them and the dry-run failure is a")
    print(" blind spot the bench cannot see -- not a regression it missed.")
    print(" The fix is composer-side (3+ clause chains whose middle step is a")
    print(" different class), and it needs another regenerate-and-retrain, which")
    print(" would invalidate the current v3 numbers and the 6-way head trained")
    print(" on the same split. Worth doing deliberately, not as a side effect.")


if __name__ == "__main__":
    main()
