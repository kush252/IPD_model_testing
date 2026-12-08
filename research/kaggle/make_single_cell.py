# -*- coding: utf-8 -*-
"""Flatten laya-router-train-v5.ipynb into ONE paste-able cell.

Generated from the same cell sources as the notebook, so the two cannot drift.
Run this, not a hand-copy.

Usage
    ./venv/Scripts/python.exe research/kaggle/make_single_cell.py
"""
from __future__ import annotations

import io
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "laya-router-train-v5.ipynb")
DST = os.path.join(HERE, "train_v5_single_cell.py")
NL = chr(10)

HEADER = '''# =============================================================================
#  laya router v5 -- train + eval + publish, in one cell
# =============================================================================
#  GENERATED from laya-router-train-v5.ipynb. Do not edit by hand; re-run
#  research/kaggle/make_single_cell.py instead.
#
#  BEFORE RUNNING
#    1. Settings -> Accelerator -> GPU T4 x2 (or any GPU). The guard in this
#       cell asserts a GPU is present: the run is ~2 min on a T4 and ~3 h on
#       CPU, so failing loudly beats waiting it out.
#    2. Settings -> Internet -> On  (it pip-installs laya and pulls the base
#       checkpoint from HuggingFace).
#    3. Add data -> your dataset "new-version-laya-routing-data", LATEST
#       version. The guard below refuses to run unless it finds exactly one
#       attached directory with cat_train=3198 / cat_eval=785 / cat_bench=677
#       rows, so an older version halts instead of silently training on the
#       wrong data. That has happened in this project before.
#
#  WHAT TO SEND BACK
#    /kaggle/working/report_v5.json  -- the whole result.
#    The lines that matter most:
#        tool_position.open_url.middle
#        by_position.middle
#        overall_acc
#    v3 scored 0.9802 overall and 0/8 on mid-goal open_url; v4 scored 0.9762
#    and 0/8. If v5's open_url middle cell is still 0, the data fix did not
#    take and nothing else in the report matters much.
#
#  It also publishes the checkpoint to a PRIVATE dataset
#  kushhhhhh16/laya-router-cat-v5. Nothing here is made public.
# =============================================================================

'''


def main():
    nb = json.load(io.open(NB, encoding="utf-8"))
    parts = [HEADER]
    for i, c in enumerate(nb["cells"], 1):
        src = "".join(c["source"]).rstrip()
        parts.append("# " + "=" * 74)
        parts.append("# cell %d of %d" % (i, len(nb["cells"])))
        parts.append("# " + "=" * 74)
        parts.append(src)
        parts.append("")
    out = NL.join(parts) + NL
    io.open(DST, "w", encoding="utf-8", newline="\n").write(out)
    print("wrote %s  (%d chars, %d lines)"
          % (DST, len(out), out.count(NL) + 1))

    # the same undefined-name check the notebook builder runs
    blob = NL.join(
        ("#MAGIC " + ln) if ln.lstrip().startswith("!") else ln
        for ln in out.splitlines())
    try:
        from pyflakes.api import check
        from pyflakes.reporter import Reporter
    except ImportError:
        print("pyflakes not installed; skipped the undefined-name check")
        return 0
    o, e = io.StringIO(), io.StringIO()
    check(blob, "single_cell", Reporter(o, e))
    bad = [ln for ln in o.getvalue().splitlines() if "undefined name" in ln]
    if bad:
        print("FATAL: undefined names in the flattened cell:")
        for ln in bad:
            print("   " + ln)
        return 1
    print("undefined-name check: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
