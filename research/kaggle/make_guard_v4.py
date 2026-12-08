# -*- coding: utf-8 -*-
"""Derive cell4_data_guard_v4.py from the v3 guard by substitution.

Hand-copying the guard is how a stale fingerprint gets shipped: the v3 file
already carries a comment about the v2 counts it replaced, and a guard with the
wrong counts halts a GPU run for the wrong reason, or worse, passes. So the
counts are READ from the freshly built CSVs rather than typed, and everything
else in the cell is carried over untouched.

Usage
    ./venv/Scripts/python.exe research/kaggle/make_guard_v4.py
"""
from __future__ import annotations

import csv
import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(REPO, "research", "dataset", "out")
SRC = os.path.join(HERE, "cell4_data_guard_v3.py")
DST = os.path.join(HERE, "cell4_data_guard_v4.py")


def rows_in(name):
    p = os.path.join(OUT_DIR, name)
    return sum(1 for _ in csv.DictReader(io.open(p, encoding="utf-8-sig")))


def step_rows():
    p = os.path.join(OUT_DIR, "meta_bench.csv")
    return sum(1 for m in csv.DictReader(io.open(p, encoding="utf-8-sig"))
               if m.get("test_type") == "STEP")


def label_order():
    p = os.path.join(OUT_DIR, "cat_train.csv")
    seen, labels = set(), []
    for r in csv.DictReader(io.open(p, encoding="utf-8-sig")):
        v = r["label"].strip()
        if v and v not in seen:
            seen.add(v)
            labels.append(v)
    return labels


def main():
    s = io.open(SRC, encoding="utf-8").read()
    n_tr, n_ev, n_bn = (rows_in("cat_train.csv"), rows_in("cat_eval.csv"),
                        rows_in("cat_bench.csv"))
    step = step_rows()
    labels = label_order()

    subs = [
        # the fingerprint
        ('EXPECT = {"cat_train.csv": 1959, "cat_eval.csv": 408, '
         '"cat_bench.csv": 408}',
         'EXPECT = {"cat_train.csv": %d, "cat_eval.csv": %d, '
         '"cat_bench.csv": %d}' % (n_tr, n_ev, n_bn)),
        ("EXPECT_STEP = 125          # STEP rows in meta_bench.csv",
         "EXPECT_STEP = %d          # STEP rows in meta_bench.csv" % step),
        # a NEW output dir, so v3 stays downloadable for the comparison -- the
        # same reason v3 did not overwrite v2
        ('OUT = "/kaggle/working/laya-router-cat-v3"   # new dir: v2 stays '
         'downloadable for\n                                             # the '
         'before/after comparison',
         'OUT = "/kaggle/working/laya-router-cat-v4"   # new dir: v3 stays '
         'downloadable for\n                                             # the '
         'before/after comparison'),
        # the header
        ("# \u2500\u2500 Cell 4 (v3): resolve DATA, verify it is the gap-filled "
         "build, then train \u2500\u2500",
         "# \u2500\u2500 Cell 4 (v4): resolve DATA, verify it is the "
         "mid-position build, then train \u2500\u2500"),
        ("# Replaces cell4_data_guard.py, which pinned the PREVIOUS build\n"
         "# (cat_train=1722, cat_eval=308, cat_bench=417) and would now halt.",
         "# Replaces cell4_data_guard_v3.py, which pinned the PREVIOUS build\n"
         "# (cat_train=1959, cat_eval=408, cat_bench=408) and would now halt.\n"
         "#\n"
         "# What changed in the data: compose_multistep.py gained out-edges AND\n"
         "# in-edges for the intents measured as starved mid-goal, plus a\n"
         "# --mid-share quota. v3 learned open_url as a goal-opener and as a\n"
         "# final step and never as a MIDDLE step (2 train rows, 0 bench rows),\n"
         "# and scored 1/5 on a probe of exactly that shape at 0.846-0.959\n"
         "# confidence -- above the gate, so answered wrong, not escalated.\n"
         "# open_url mid-goal is now 24 train / 8 bench rows."),
        # the build date in the provenance comment
        ("# research/dataset/out/manifest.json, build of 2026-12-08 (gap-filled, "
         "closed,\n# transition-stratified split). Produced by:",
         "# research/dataset/out/manifest.json, build of 2026-12-08 "
         "(mid-position\n# build: gap-filled, closed, transition-stratified, "
         "position-quota'd). Produced by:"),
    ]

    for old, new in subs:
        if old not in s:
            print("FATAL: pattern not found in %s:\n  %r"
                  % (os.path.basename(SRC), old[:90]))
            return 1
        s = s.replace(old, new, 1)

    if labels != ["application", "interaction", "browser", "research",
                  "file_explorer"]:
        print("FATAL: label order changed to %s. The question spec is a list in\n"
              "this order, so a v4 checkpoint would not be comparable to v3 and\n"
              "the eval cell's class indices would be wrong." % labels)
        return 1

    io.open(DST, "w", encoding="utf-8", newline="\n").write(s)
    print("wrote %s" % DST)
    print("   EXPECT      = train %d / eval %d / bench %d" % (n_tr, n_ev, n_bn))
    print("   EXPECT_STEP = %d" % step)
    print("   labels      = %s  (unchanged from v3)" % labels)
    print("   OUT         = /kaggle/working/laya-router-cat-v4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
