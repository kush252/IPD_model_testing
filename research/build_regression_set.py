# -*- coding: utf-8 -*-
"""Freeze the rows a checkpoint got WRONG into a permanent regression set.

Why this exists, stated plainly, because it is the fourth instance of one bug:

  v2  "the model will not follow a goal's remaining clause"   -- wrong diagnosis
  v3  "open_url continuation 0.000 -> 0.900, fixed"           -- measured only
                                                                 final-step rows
  v4  added mid-goal rows in general                          -- 0/8, unchanged
  v5  bench regenerated; the 4 rows carrying the failing
      transition now classify as LAST, not MIDDLE             -- the slice kept
                                                                 its name and
                                                                 changed its
                                                                 contents

Every one of those was a regenerated bench quietly changing what a named slice
contained. A percentage computed over a set that moves is not a measurement of
the model, and comparing two such percentages across builds is meaningless even
when both are computed correctly.

So: the exact failing rows get written to a CSV that is committed and never
regenerated. New checkpoints are scored on THOSE rows. The number can then only
move if the model moved.

A frozen set has a real cost and it is not hidden: it can be overfitted, since
it is a fixed target that later training data could absorb. It is therefore a
REGRESSION check -- evidence that a specific known failure is gone -- and never
evidence of general ability. The generated bench stays the measure of that.

Usage
    ./venv/Scripts/python.exe research/build_regression_set.py \
        --preds research/local_eval/v3_on_new_bench/preds_bench_v5.csv \
        --tag v3_errors_504
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "regression")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True,
                    help="a preds_bench_*.csv with gold/pred/correct/text")
    ap.add_argument("--tag", required=True,
                    help="name for the frozen set, e.g. v3_errors_504")
    ap.add_argument("--note", default="",
                    help="one line recorded in the sidecar about provenance")
    args = ap.parse_args()

    rows = list(csv.DictReader(io.open(args.preds, encoding="utf-8-sig")))
    if not rows:
        print("no rows in %s" % args.preds)
        return 1
    wrong = [r for r in rows
             if str(r.get("correct", "")).strip().lower() in ("0", "false")]
    if not wrong:
        print("that checkpoint has no errors in %s -- nothing to freeze"
              % args.preds)
        return 1

    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    path = os.path.join(OUT_DIR, "%s.csv" % args.tag)

    # Only the fields needed to re-score: the state-conditioned text and the
    # gold label. Everything else is provenance and goes in the sidecar, so a
    # future eval cannot accidentally depend on a column that changed meaning.
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        for r in wrong:
            w.writerow([r["text"], r["gold"]])

    side = os.path.join(OUT_DIR, "%s.provenance.txt" % args.tag)
    with io.open(side, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("frozen regression set: %s\n" % args.tag)
        fh.write("source predictions   : %s\n" % args.preds)
        fh.write("rows                 : %d\n" % len(wrong))
        if args.note:
            fh.write("note                 : %s\n" % args.note)
        fh.write("\nthe failures, as the source checkpoint made them:\n")
        for r in wrong:
            fh.write("  gold=%-14s pred=%-14s conf=%-7s tool=%-20s depth=%s\n"
                     % (r.get("gold"), r.get("pred"), r.get("conf"),
                        r.get("tool"), r.get("depth")))
            fh.write("     %s\n" % (r["text"].replace(chr(10), " | "))[:150])
        fh.write("\nThis file is COMMITTED and must not be regenerated from a\n"
                 "new build. Its whole value is that it does not move. Score a\n"
                 "new checkpoint with research/score_regression.py.\n")

    print("wrote %s  (%d rows)" % (path, len(wrong)))
    print("wrote %s" % side)
    import collections
    print("\nby gold class: %s"
          % dict(collections.Counter(r["gold"] for r in wrong)))
    print("by tool      : %s"
          % dict(collections.Counter(r.get("tool") for r in wrong)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
