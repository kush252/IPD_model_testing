# ── Cell 4 (v2): resolve DATA, then train ────────────────────────────────────
# Replaces the hardcoded
#     DATA = "/kaggle/input/datasets/kushhhhhh16/laya-router-data"
#
# Two datasets are attached and both contain a file called cat_train.csv. A
# hardcoded slug that points at the stale one fails SILENTLY -- training
# succeeds, the numbers look plausible, and the whole run is wasted. So locate
# the data by what is in it, not by what it is called, and halt if it is wrong.
import os, csv, io, glob

EXPECT = {"cat_train.csv": 1722, "cat_eval.csv": 308, "cat_bench.csv": 417}


def rows_in(path):
    return sum(1 for _ in csv.DictReader(io.open(path, encoding="utf-8-sig")))


found = sorted({os.path.dirname(p)
                for p in glob.glob("/kaggle/input/**/cat_train.csv",
                                   recursive=True)})
print("directories containing cat_train.csv:")
for d in found:
    print("   %-62s %5d rows" % (d, rows_in(os.path.join(d, "cat_train.csv"))))

ok = [d for d in found
      if all(os.path.exists(os.path.join(d, f)) and rows_in(os.path.join(d, f)) == n
             for f, n in EXPECT.items())]

if len(ok) != 1:
    raise SystemExit(
        "\nExpected exactly one directory with cat_train=1722, cat_eval=308, "
        "cat_bench=417.\nFound %d. Attach the new dataset (and detach the old "
        "one if both match)." % len(ok))

DATA = ok[0]
OUT = "/kaggle/working/laya-router-cat-v2"     # new dir, so the old ckpt survives
print("\nDATA = %s" % DATA)

# The STEP slice has to exist in meta or the whole point of this run is unmeasurable.
step_n = sum(1 for m in csv.DictReader(
    io.open(os.path.join(DATA, "meta_bench.csv"), encoding="utf-8-sig"))
    if m.get("test_type") == "STEP")
assert step_n == 115, "meta_bench has %d STEP rows, expected 115" % step_n
print("meta_bench STEP rows: %d  OK" % step_n)

# ── train ────────────────────────────────────────────────────────────────────
import time
from laya.train import finetune, TrainConfig

cfg = TrainConfig(
    epochs=4,
    micro_batch=8,      # single-device equivalent of the published 2-GPU recipe
    grad_accum=8,
    loss="rlcd",
    target_error=0.10,
)

t0 = time.time()
summary = finetune(
    data=os.path.join(DATA, "cat_train.csv"),
    model_dir=BASE,
    output_dir=OUT,
    config=cfg,
    device="cuda",
)
print("\ntrained in %.0fs" % (time.time() - t0))
for k, v in summary.items():
    print("   %s: %s" % (k, v))
