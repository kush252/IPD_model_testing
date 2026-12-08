# ── Cell 4 (v4): resolve DATA, verify it is the mid-position build, then train ──
#
# Replaces cell4_data_guard_v3.py, which pinned the PREVIOUS build
# (cat_train=1959, cat_eval=408, cat_bench=408) and would now halt.
#
# What changed in the data: compose_multistep.py gained out-edges AND
# in-edges for the intents measured as starved mid-goal, plus a
# --mid-share quota. v3 learned open_url as a goal-opener and as a
# final step and never as a MIDDLE step (2 train rows, 0 bench rows),
# and scored 1/5 on a probe of exactly that shape at 0.846-0.959
# confidence -- above the gate, so answered wrong, not escalated.
# open_url mid-goal is now 24 train / 8 bench rows.
#
# Why locate the data by content instead of by slug: several versions of the
# dataset exist and more than one may be attached. A hardcoded slug pointing at
# a stale version fails SILENTLY -- training succeeds, the numbers look
# plausible, and the whole GPU run is wasted answering a question about the wrong
# data. That already happened once in this project.
#
# The counts below are not decoration. They are the fingerprint of the exact
# build the eval cell's anchors refer to. If they do not match, the eval's
# comparisons are meaningless, so halting is the correct response.
import csv
import glob
import io
import os

# research/dataset/out/manifest.json, build of 2026-12-08 (mid-position
# build: gap-filled, closed, transition-stratified, position-quota'd). Produced by:
#   research/dataset/compose_multistep.py && research/dataset/build_dataset.py
EXPECT = {"cat_train.csv": 2043, "cat_eval.csv": 442, "cat_bench.csv": 504}
EXPECT_STEP = 178          # STEP rows in meta_bench.csv
EXPECT_LABELS = ["application", "interaction", "browser", "research",
                 "file_explorer"]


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
        "\nExpected exactly one directory with %s.\nFound %d. Attach the "
        "gap-filled dataset version and detach any other that also matches."
        % (EXPECT, len(ok)))

DATA = ok[0]
OUT = "/kaggle/working/laya-router-cat-v4"   # new dir: v3 stays downloadable for
                                             # the before/after comparison
print("\nDATA = %s" % DATA)

# ── the three things that silently invalidate the run if they are wrong ──────

# (1) STEP rows must exist, or the slice the retrain exists to move is unmeasurable.
step_n = sum(1 for m in csv.DictReader(
    io.open(os.path.join(DATA, "meta_bench.csv"), encoding="utf-8-sig"))
    if m.get("test_type") == "STEP")
assert step_n == EXPECT_STEP, \
    "meta_bench has %d STEP rows, expected %d" % (step_n, EXPECT_STEP)
print("meta_bench STEP rows: %d  OK" % step_n)

# (2) The label ORDER. laya.train discovers labels by order of first appearance
# in the train CSV and the question spec is a list in that order. A different
# order means the checkpoint's class indices mean different things, and every
# score computed against it is garbage in a way nothing else here would catch.
seen, labels = set(), []
for r in csv.DictReader(io.open(os.path.join(DATA, "cat_train.csv"),
                                encoding="utf-8-sig")):
    v = r["label"].strip()
    if v and v not in seen:
        seen.add(v)
        labels.append(v)
assert labels == EXPECT_LABELS, \
    "label order is %s, expected %s -- the question spec would be wrong" \
    % (labels, EXPECT_LABELS)
print("label order: %s  OK" % labels)

# (3) The meta join. 14 bench texts appear twice under different gold categories
# (the minimal pairs), so the eval keys on (text, category). Verify every bench
# row joins BEFORE spending the GPU time, not after.
_meta = {}
for m in csv.DictReader(io.open(os.path.join(DATA, "meta_bench.csv"),
                                encoding="utf-8-sig")):
    _meta.setdefault((m["text"], m["category"]), m)
_unjoined = sum(1 for r in csv.DictReader(
    io.open(os.path.join(DATA, "cat_bench.csv"), encoding="utf-8-sig"))
    if (r["text"], r["label"]) not in _meta)
assert _unjoined == 0, "%d bench rows do not join to meta_bench" % _unjoined
print("meta join: 0 unjoined  OK")

# ── train ────────────────────────────────────────────────────────────────────
# Same recipe as the v2 run, deliberately: the only variable this run is meant
# to change is the DATA. Changing hyperparameters at the same time would make
# any difference in the result unattributable.
import time

from laya.train import TrainConfig, finetune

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
    model_dir=BASE,                                   # noqa: F821 -- from Cell 3
    output_dir=OUT,
    config=cfg,
    device="cuda",
)
print("\ntrained in %.0fs" % (time.time() - t0))
for k, v in summary.items():
    print("   %s: %s" % (k, v))
