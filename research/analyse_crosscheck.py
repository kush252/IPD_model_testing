# -*- coding: utf-8 -*-
"""Aggregate router/planner disagreements across runs.

The cross-check node writes one JSON line per executed step into
`<run_folder>/router_crosscheck.jsonl`. This reads every such file and answers the
question the cross-check exists to answer:

    How often does a 2.6B autoregressive planner and a 0.976 single-pass router
    disagree about what category the next action belongs to, and does the
    disagreement rate depend on how much history there is?

WHAT THIS CAN AND CANNOT TELL YOU
---------------------------------
A disagreement is NOT an error by either side. Neither is labelled. All this
measures is divergence. To turn a disagreement into evidence, the step has to be
read -- which is why `--show-disagreements` prints them in full.

What it CAN do is size the opportunity. If the two agree 99% of the time, making
the router authoritative changes almost nothing and is not worth the risk. If they
diverge on a fifth of deep steps, that is where to look, and the direction of the
divergence says which component to trust.

    ./venv/Scripts/python.exe research/analyse_crosscheck.py [--show-disagreements]
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"),
                    help="directory holding run folders (default: ./runs)")
    ap.add_argument("--show-disagreements", action="store_true",
                    help="print every disagreeing step in full")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.runs, "*", "router_crosscheck.jsonl")))
    if not files:
        print("no router_crosscheck.jsonl under %s" % args.runs)
        print("Run the agent with ROUTER_CROSSCHECK=1 (the default) first.")
        return 1

    recs = []
    for f in files:
        run = os.path.basename(os.path.dirname(f))
        for line in io.open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            r["run"] = run
            recs.append(r)

    if not recs:
        print("found %d file(s) but no readable records" % len(files))
        return 1

    agree = sum(1 for r in recs if r["agree"])
    n = len(recs)
    print("runs            : %d" % len(files))
    print("steps compared  : %d" % n)
    print("agree           : %d (%.1f%%)" % (agree, 100.0 * agree / n))
    print("DISAGREE        : %d (%.1f%%)" % (n - agree, 100.0 * (n - agree) / n))

    print("\nby history depth   (does divergence grow as the run goes on?)")
    byd = collections.defaultdict(list)
    for r in recs:
        byd[r.get("history_depth", 0)].append(r["agree"])
    for d in sorted(byd):
        v = byd[d]
        flag = "   <- too few to read" if len(v) < 10 else ""
        print("   depth %-2d  %4d steps   agree %.3f%s"
              % (d, len(v), sum(v) / float(len(v)), flag))

    print("\nrouter confidence when they disagree")
    dis = [r for r in recs if not r["agree"]]
    if dis:
        cd = [r["router_confidence"] for r in dis]
        ca = [r["router_confidence"] for r in recs if r["agree"]]
        print("   mean conf, disagree : %.3f  (n=%d)" % (sum(cd) / len(cd), len(cd)))
        if ca:
            print("   mean conf, agree    : %.3f  (n=%d)" % (sum(ca) / len(ca), len(ca)))
        print("   A router that is confident exactly when it disagrees is worth")
        print("   promoting. One that is unsure when it disagrees is not.")
    else:
        print("   (none)")

    print("\ndisagreement pairs, commonest first")
    pairs = collections.Counter(
        (r["planner_category"], r["router_category"]) for r in dis)
    for (p, rt), c in pairs.most_common(12):
        print("   planner=%-14s router=%-14s %3d" % (p, rt, c))

    print("\nplanner tools most often disputed")
    for tool, c in collections.Counter(r["planner_tool"] for r in dis).most_common(10):
        tot = sum(1 for r in recs if r["planner_tool"] == tool)
        print("   %-22s %3d of %3d (%.0f%%)" % (tool, c, tot, 100.0 * c / tot))

    if args.show_disagreements:
        print("\n" + "=" * 72)
        print(" every disagreement (%d)" % len(dis))
        print("=" * 72)
        for r in dis:
            print("\n   run %s step %s  depth %d"
                  % (r["run"], r.get("step", "?"), r.get("history_depth", 0)))
            print("   goal    : %s" % r["goal"][:100])
            print("   planner : %-14s via %s" % (r["planner_category"], r["planner_tool"]))
            print("   router  : %-14s conf %.3f" % (r["router_category"],
                                                    r["router_confidence"]))

    print("\nRemember: a disagreement is divergence, not an error. Neither side is")
    print("labelled here. Read the steps before concluding which one is right.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
