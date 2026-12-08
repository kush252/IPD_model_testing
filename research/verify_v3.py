# -*- coding: utf-8 -*-
"""Re-score a downloaded checkpoint locally with the EXACT Kaggle eval code.

Why this and not verify_checkpoint.py
-------------------------------------
`verify_checkpoint.py` was written for the first checkpoint and the 257-row bench.
Its comparison figures are hardcoded to 0.946 / 0.943 / 242-of-257, and it joins
meta on `text` alone, which silently reassigns rows between the INV and DIR buckets
when a sentence appears twice with two gold labels.

More importantly, reimplementing the metric is the wrong way to verify a number.
If this file computed accuracy its own way and got 0.976, that would only show two
implementations agree. The claim being checked is "the Kaggle run's output is
reproducible", so the right thing is to execute `kaggle/cell5_eval_v3.py` --
byte for byte the code that produced those numbers -- against the downloaded
weights, and diff the result against the `report_v3.json` the run itself emitted.

Usage
-----
    ./venv/Scripts/python.exe research/verify_v3.py [checkpoint_dir]

Defaults to `fine_tune_output/`. Writes report_v3_local.json next to this file and
prints a field-by-field comparison with the bundled report_v3.json.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1
                      else os.path.join(ROOT, "fine_tune_output"))
DATA = os.path.join(HERE, "dataset", "out")
CELL = os.path.join(HERE, "kaggle", "cell5_eval_v3.py")

if not os.path.isdir(OUT):
    raise SystemExit("no checkpoint directory at %s" % OUT)
for f in ("model.safetensors", "questions.json"):
    if not os.path.exists(os.path.join(OUT, f)):
        raise SystemExit("%s has no %s -- is this a laya checkpoint?" % (OUT, f))

# The eval cell writes to /kaggle/working. Send those two writes here instead,
# without touching the cell: it must run unmodified for the check to mean anything.
_real_open = io.open
_LOCAL = {}


def _redirected(path, *a, **kw):
    if isinstance(path, str) and path.replace("\\", "/").startswith("/kaggle/working"):
        name = os.path.basename(path)
        path = os.path.join(HERE, name.replace(".json", "_local.json")
                                      .replace(".csv", "_local.csv"))
        _LOCAL[name] = path
    return _real_open(path, *a, **kw)


io.open = _redirected

print("checkpoint : %s" % OUT)
print("data       : %s" % DATA)
print("eval code  : %s  (executed unmodified)" % CELL)
print()

src = _real_open(CELL, encoding="utf-8").read()
ns = {"DATA": DATA, "OUT": OUT, "__name__": "__main__"}
t0 = time.time()
exec(compile(src, CELL, "exec"), ns)
io.open = _real_open
print("\nscored in %.0fs" % (time.time() - t0))

# --- compare against the report the Kaggle run emitted -----------------------
bundled = os.path.join(OUT, "report_v3.json")
local_path = _LOCAL.get("report_v3.json")
if not (os.path.exists(bundled) and local_path and os.path.exists(local_path)):
    print("\ncannot compare: bundled=%s local=%s" % (bundled, local_path))
    raise SystemExit(0)

kag = json.load(_real_open(bundled, encoding="utf-8"))
loc = json.load(_real_open(local_path, encoding="utf-8"))


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = "%s%s" % (prefix, k)
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


fk, fl = flatten(kag), flatten(loc)
keys = sorted(set(fk) | set(fl))

print("\n" + "=" * 70)
print(" local re-score vs the Kaggle run's own report_v3.json")
print("=" * 70)
print("   %-34s %12s %12s" % ("field", "kaggle", "local"))
diffs = []
for k in keys:
    a, b = fk.get(k), fl.get(k)
    same = a == b
    if isinstance(a, float) and isinstance(b, float):
        same = abs(a - b) < 5e-4
    if not same:
        diffs.append((k, a, b))
    print("   %-34s %12s %12s %s" % (k, a, b, "" if same else "  <-- DIFFERS"))

print()
if not diffs:
    print("IDENTICAL on all %d fields. The Kaggle figures are independently" % len(keys))
    print("reproduced locally on this machine, from the downloaded weights.")
else:
    print("%d field(s) differ:" % len(diffs))
    for k, a, b in diffs:
        print("   %-34s kaggle=%s local=%s" % (k, a, b))
    print("\nA difference here means the figures in RESULTS.md are not reproducible")
    print("as written. Do not paper over it -- find out which is right first.")
sys.exit(1 if diffs else 0)
