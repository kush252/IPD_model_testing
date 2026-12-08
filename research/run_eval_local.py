# -*- coding: utf-8 -*-
"""Run a Kaggle eval cell locally, unmodified, against any checkpoint + bench.

Two uses, both of which need the cell to run BYTE FOR BYTE as it will on Kaggle:

  1. Smoke test. A 28 KB cell with a new section in it should not have its first
     execution be the one that costs GPU minutes and a dataset upload. The v2 run
     already lost a session to a cell that referenced a variable a replaced cell
     used to define.

  2. The control. Scoring checkpoint v2 on the NEW bench separates the two things
     a v3-vs-v2 comparison otherwise confounds: the bench changed and the model
     changed. v2-on-new-bench holds the model fixed, so the difference from
     v2-on-old-bench is purely the bench getting harder or easier.

Usage
-----
    ./venv/Scripts/python.exe research/run_eval_local.py \
        --cell kaggle/cell5_eval_v4.py \
        --ckpt fine_tune_output \
        --data dataset/out \
        --tag v2_on_new_bench

Paths are relative to research/ unless absolute. Outputs land in
research/local_eval/<tag>/ with the /kaggle/working writes redirected there.

CPU inference on ~400 rows of fp32 ModernBERT takes a while, and longer if
something else is using the cores. Run it in the background.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="kaggle/cell5_eval_v4.py")
    ap.add_argument("--ckpt", default="../fine_tune_output")
    ap.add_argument("--data", default="dataset/out")
    ap.add_argument("--tag", default="local")
    args = ap.parse_args()

    cell = resolve(args.cell)
    ckpt = os.path.abspath(resolve(args.ckpt))
    data = os.path.abspath(resolve(args.data))
    dest = os.path.join(HERE, "local_eval", args.tag)

    for p, what in ((cell, "eval cell"), (ckpt, "checkpoint"), (data, "data")):
        if not os.path.exists(p):
            raise SystemExit("no %s at %s" % (what, p))
    for f in ("model.safetensors", "questions.json"):
        if not os.path.exists(os.path.join(ckpt, f)):
            raise SystemExit("%s has no %s -- is this a laya checkpoint?"
                             % (ckpt, f))
    os.makedirs(dest, exist_ok=True)

    # Redirect the cell's /kaggle/working writes without editing the cell.
    _real_open = io.open
    written = {}

    def _redirected(path, *a, **kw):
        if isinstance(path, str) and \
                path.replace("\\", "/").startswith("/kaggle/working"):
            name = os.path.basename(path)
            path = os.path.join(dest, name)
            written[name] = path
        return _real_open(path, *a, **kw)

    io.open = _redirected

    print("cell       : %s   (executed unmodified)" % cell)
    print("checkpoint : %s" % ckpt)
    print("data       : %s" % data)
    print("outputs    : %s" % dest)
    print()
    sys.stdout.flush()

    src = _real_open(cell, encoding="utf-8").read()
    ns = {"DATA": data, "OUT": ckpt, "__name__": "__main__"}
    t0 = time.time()
    try:
        exec(compile(src, cell, "exec"), ns)
    finally:
        io.open = _real_open
    print("\nran in %.0fs" % (time.time() - t0))
    for k, v in sorted(written.items()):
        print("   wrote %s" % v)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
