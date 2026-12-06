# -*- coding: utf-8 -*-
"""Turn the human-reviewed desktop CSV into dataset entries.

Reads `out/review_desktop.csv` after a human has filled in `correct_tool`, and writes
`out/external_gold.json` in the same entry shape `build_dataset.py` consumes.

The `correct_tool` column is the only one that matters:

    (blank)         accept the proposal in `suggested_tool`
    <tool name>     the proposal was wrong; this is the right tool
    out_of_scope    no tool in the registry can serve this instruction
    unclear         genuinely ambiguous even to a human -- excluded from training,
                    kept in the output so the count is honest and the row is not
                    silently lost

TWO OUTPUT SETS, AND THE SECOND ONE MATTERS AS MUCH AS THE FIRST
----------------------------------------------------------------
in_scope      goal -> tool, externally authored. The held-out set that answers
              "your paraphrases are your own".
out_of_scope  instructions a real person wrote to a real Windows desktop that NONE
              of the 33 tools can serve. ~86% of the harvest. No public corpus
              provides Windows abstention data, so this is not waste -- it is the
              material for the "none of my tools apply" decision, which is a
              separate decision from termination (see METHODOLOGY.md §7).

WHY EVERY ROW IS HUMAN-CHECKED
------------------------------
No public dataset pairs natural-language instructions with semantic tool calls over
this tool surface; every OS-automation corpus labels at coordinate level. So these
labels cannot be cited from anywhere and must be authored. A rule-proposed label that
nobody read is not externally-authored data with a label, it is our own guess wearing
a borrowed sentence.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "dataset"))

OUT_OF_SCOPE = "out_of_scope"
UNCLEAR = "unclear"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=os.path.join(OUT, "review_desktop.csv"))
    ap.add_argument("--out", default=os.path.join(OUT, "external_gold.json"))
    ap.add_argument("--allow-unreviewed", action="store_true",
                    help="accept proposals for rows nobody touched (NOT recommended "
                         "-- those are our guesses, not external labels)")
    args = ap.parse_args()

    from registry_map import TOOL_CATEGORY, SCHEMA_TOOLS       # noqa: E402

    if not os.path.exists(args.review):
        print("no review file at %s -- run harvest_desktop.py first" % args.review)
        return 1
    rows = list(csv.DictReader(io.open(args.review, encoding="utf-8-sig")))

    in_scope, out_scope, unclear, bad = [], [], [], []
    reviewed = 0
    for i, r in enumerate(rows):
        chosen = (r.get("correct_tool") or "").strip()
        if chosen:
            reviewed += 1
            tool = chosen
        else:
            tool = (r.get("suggested_tool") or "").strip()

        entry = {
            "goal": r["instruction"],
            "origin": "external:%s:%s" % (r.get("corpus", "?"), r.get("app", "?")),
            "family": "ext:%s" % (r.get("task_id") or ("row%04d" % i)),
            "status": "seed",
            "note": "externally authored (%s). reviewed=%s"
                    % (r.get("corpus", "?"), "yes" if chosen else "NO"),
        }
        if tool == UNCLEAR:
            unclear.append(entry)
        elif tool == OUT_OF_SCOPE:
            out_scope.append(entry)
        elif tool in TOOL_CATEGORY and tool in SCHEMA_TOOLS:
            entry["gold"] = [tool]
            in_scope.append(entry)
        else:
            bad.append((i + 2, r["instruction"][:60], tool))

    if bad:
        print("UNKNOWN TOOL NAMES in correct_tool -- fix these rows "
              "(line numbers are 1-based as your editor shows them):")
        for ln, instr, tool in bad[:20]:
            print("   line %-5d %-62r -> %r" % (ln, instr, tool))
        print("\nvalid tool names: %s" % ", ".join(sorted(TOOL_CATEGORY)))
        print("   plus: %s, %s" % (OUT_OF_SCOPE, UNCLEAR))
        return 1

    unreviewed_in_scope = sum(1 for e in in_scope if "reviewed=NO" in e["note"])
    if unreviewed_in_scope and not args.allow_unreviewed:
        print("%d of %d in-scope rows were never reviewed by a human."
              % (unreviewed_in_scope, len(in_scope)))
        print("Those labels are this script's rule output, not external labels, and "
              "using\nthem would undercut the only reason to use an external corpus. "
              "Review them,\nor pass --allow-unreviewed if you accept that.")
        return 1

    payload = {
        "in_scope": in_scope,
        "out_of_scope": [dict(e, gold=[OUT_OF_SCOPE]) for e in out_scope],
        "unclear": unclear,
    }
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False, sort_keys=True)

    print("rows read        : %d   (human-reviewed: %d, %.0f%%)"
          % (len(rows), reviewed, 100.0 * reviewed / max(1, len(rows))))
    print("in scope         : %d" % len(in_scope))
    print("out of scope     : %d   <- Windows abstention set" % len(out_scope))
    print("unclear          : %d   (excluded from training)" % len(unclear))
    if in_scope:
        print("\nin-scope by category:")
        for c, n in Counter(TOOL_CATEGORY[e["gold"][0]]
                            for e in in_scope).most_common():
            print("   %-14s %3d" % (c, n))
        print("tools covered    : %d/%d"
              % (len({e["gold"][0] for e in in_scope}), len(TOOL_CATEGORY)))
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.exit(main())
