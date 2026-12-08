# -*- coding: utf-8 -*-
"""Derive cell4_data_guard_v5.py from the v4 guard, reading counts from disk.

Same contract as make_guard_v4.py: the fingerprint is MEASURED, never typed,
because a guard with stale counts either halts a GPU run for the wrong reason
or -- worse -- passes one it should have stopped.

Usage
    ./venv/Scripts/python.exe research/kaggle/make_guard_v5.py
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
SRC = os.path.join(HERE, "cell4_data_guard_v4.py")
DST = os.path.join(HERE, "cell4_data_guard_v5.py")
EXPECT_LABELS = ["application", "interaction", "browser", "research",
                 "file_explorer"]


def rows_in(name):
    return sum(1 for _ in csv.DictReader(
        io.open(os.path.join(OUT_DIR, name), encoding="utf-8-sig")))


def main():
    s = io.open(SRC, encoding="utf-8").read()
    n_tr = rows_in("cat_train.csv")
    n_ev = rows_in("cat_eval.csv")
    n_bn = rows_in("cat_bench.csv")
    step = sum(1 for m in csv.DictReader(io.open(
        os.path.join(OUT_DIR, "meta_bench.csv"), encoding="utf-8-sig"))
        if m.get("test_type") == "STEP")

    seen, labels = set(), []
    for r in csv.DictReader(io.open(os.path.join(OUT_DIR, "cat_train.csv"),
                                    encoding="utf-8-sig")):
        v = r["label"].strip()
        if v and v not in seen:
            seen.add(v)
            labels.append(v)
    if labels != EXPECT_LABELS:
        print("FATAL: train label order is %s, expected %s. The question spec "
              "is a list in this order, so v5 would not be comparable to v3/v4."
              % (labels, EXPECT_LABELS))
        return 1

    subs = [
        ('EXPECT = {"cat_train.csv": 2043, "cat_eval.csv": 442, '
         '"cat_bench.csv": 504}',
         'EXPECT = {"cat_train.csv": %d, "cat_eval.csv": %d, '
         '"cat_bench.csv": %d}' % (n_tr, n_ev, n_bn)),
        ("EXPECT_STEP = 178", "EXPECT_STEP = %d" % step),
        ('OUT = "/kaggle/working/laya-router-cat-v4"   # new dir: v3 stays',
         'OUT = "/kaggle/working/laya-router-cat-v5"   # new dir: v4 stays'),
        ("# \u2500\u2500 Cell 4 (v4):", "# \u2500\u2500 Cell 4 (v5):"),
        ("# Replaces cell4_data_guard_v3.py, which pinned the PREVIOUS build\n"
         "# (cat_train=1959, cat_eval=408, cat_bench=408) and would now halt.",
         "# Replaces cell4_data_guard_v4.py, which pinned the PREVIOUS build\n"
         "# (cat_train=2043, cat_eval=442, cat_bench=504) and would now halt."),
    ]
    for old, new in subs:
        if old not in s:
            print("FATAL: pattern not found:\n  %r" % old[:95])
            return 1
        s = s.replace(old, new, 1)

    # replace the v4 rationale paragraph with v5's
    i = s.find("# What changed in the data:")
    # Splice up to the IMPORT block, not up to EXPECT: `import csv/glob/
    # io/os` sits between the header comment and EXPECT, and an earlier
    # version of this script deleted all four. The assembled-notebook
    # lint caught it before it reached a GPU.
    j = s.find("import csv")
    if i == -1 or j == -1 or j < i:
        print("FATAL: could not locate the rationale block to replace")
        return 1
    rationale = (
        "# What changed in the data: v4 did NOT fix the defect it was built\n"
        "# for -- open_url mid-goal stayed at 0/8 and overall went 0.9802 ->\n"
        "# 0.9762. The 8 failing bench rows were all one transition,\n"
        "# `open_application_gui -> open_url`, and v4's TRAIN set had zero\n"
        "# rows of it while the sibling `open_app -> open_url` had 9 train and\n"
        "# 0 bench. The class-pair stratification could not see it: all three\n"
        "# launch methods are (application, browser), so they shared a stratum\n"
        "# and the draw inside it separated them completely.\n"
        "#\n"
        "# Two fixes, both structural rather than more data:\n"
        "#   build_dataset.py   after the draw, any TOOL transition in bench\n"
        "#                      with no train support moves whole bench\n"
        "#                      families to train until support exists\n"
        "#   compose_multistep  --min-per-gap-edge floors every gap edge at 3\n"
        "#                      kept chains. The enumeration had 15 chains for\n"
        "#                      launch_via_menu -> visit_site and the length\n"
        "#                      quotas kept 2, which is too few to put on both\n"
        "#                      sides of a 70/15/15 draw.\n"
        "#\n"
        "# Result: open_application_gui -> open_url is now train 12 / bench 4,\n"
        "# and open_url mid-goal is train 83 / bench 19 (v3 had 2 / 0).\n")
    s = s[:i] + rationale + s[j:]

    io.open(DST, "w", encoding="utf-8", newline="\n").write(s)
    print("wrote %s" % DST)
    print("   EXPECT      = train %d / eval %d / bench %d" % (n_tr, n_ev, n_bn))
    print("   EXPECT_STEP = %d" % step)
    print("   labels      = %s (unchanged)" % labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
