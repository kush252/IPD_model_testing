# =============================================================================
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


# ==========================================================================
# cell 1 of 6
# ==========================================================================
# -- Cell 1: install -----------------------------------------------------------
# Pinned. laya's finetune() signature and TrainConfig fields changed across
# 0.4.x, and an unpinned install would silently retrain with different defaults.
!pip install -q laya==0.4.6

# ==========================================================================
# cell 2 of 6
# ==========================================================================
# -- Cell 2: confirm the GPU ---------------------------------------------------
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i))
assert torch.cuda.is_available(), (
    "no GPU. This run is ~2 min on a T4 and ~3 h on CPU -- stop and switch the "
    "accelerator rather than waiting it out.")

# ==========================================================================
# cell 3 of 6
# ==========================================================================
# -- Cell 3: base checkpoint ---------------------------------------------------
from huggingface_hub import snapshot_download
BASE = snapshot_download("convaiinnovations/laya")
print(BASE)

# ==========================================================================
# cell 4 of 6
# ==========================================================================
# ── Cell 4 (v5): resolve DATA, verify it is the mid-position build, then train ──
#
# Replaces cell4_data_guard_v4.py, which pinned the PREVIOUS build
# (cat_train=2043, cat_eval=442, cat_bench=504) and would now halt.
#
# What changed in the data: v4 did NOT fix the defect it was built
# for -- open_url mid-goal stayed at 0/8 and overall went 0.9802 ->
# 0.9762. The 8 failing bench rows were all one transition,
# `open_application_gui -> open_url`, and v4's TRAIN set had zero
# rows of it while the sibling `open_app -> open_url` had 9 train and
# 0 bench. The class-pair stratification could not see it: all three
# launch methods are (application, browser), so they shared a stratum
# and the draw inside it separated them completely.
#
# Two fixes, both structural rather than more data:
#   build_dataset.py   after the draw, any TOOL transition in bench
#                      with no train support moves whole bench
#                      families to train until support exists
#   compose_multistep  --min-per-gap-edge floors every gap edge at 3
#                      kept chains. The enumeration had 15 chains for
#                      launch_via_menu -> visit_site and the length
#                      quotas kept 2, which is too few to put on both
#                      sides of a 70/15/15 draw.
#
# Result: open_application_gui -> open_url is now train 12 / bench 4,
# and open_url mid-goal is train 83 / bench 19 (v3 had 2 / 0).
import csv
import glob
import io
import os

# research/dataset/out/manifest.json, build of 2026-12-08 (mid-position
# build: gap-filled, closed, transition-stratified, position-quota'd). Produced by:
#   research/dataset/compose_multistep.py && research/dataset/build_dataset.py
EXPECT = {"cat_train.csv": 3198, "cat_eval.csv": 785, "cat_bench.csv": 677}
EXPECT_STEP = 290          # STEP rows in meta_bench.csv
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
OUT = "/kaggle/working/laya-router-cat-v5"   # new dir: v4 stays downloadable for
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

# ==========================================================================
# cell 5 of 6
# ==========================================================================
# =============================================================================
#  Cell 5 (v5) - adds the tool x position slice to the v4 cell
# =============================================================================
#  WHY THIS REPLACES THEM
#
#  The old cells compare against the UNTRAINED baseline (0.506 acc, 0.609 per-axis,
#  "n=257"). Those anchors are spent: there is a trained checkpoint now, and bench
#  has grown 257 -> 417 rows. Comparing a new run to 0.506 flatters it by ~0.44.
#
#  They also report ONE headline number. That is exactly what hid the real problem:
#  0.943 macro-F1 pooled a 0.961 slice (no history in the prompt) with a slice that
#  scores at majority-class baseline once there IS history. This cell reports the
#  three numbers separately and refuses to average them.
#
#  THE ANCHORS (checkpoint v3, bench = 408 rows; see RESULTS.md and
#  research/report_v4.json)
#
#    overall accuracy        0.995   (n=408)
#    overall macro-F1        0.996
#    empty-DONE slice        0.996
#    STEP slice              0.992   (macro-F1 0.987)
#    per-axis pooled         1.000   (5/5 axes fully correct)
#    GAP slice               1.000   (n=127, all 11 pairs)
#    SAME slice              0.966
#    open_url continuation   0.900   (n= 10)  <- but all 10 are FINAL steps
#
#  v3 is saturated on everything this bench measures, so a v4/v3 delta on the
#  headline is not the point and will be noise. The point is the MIDDLE column
#  of the tool x position table at the bottom, which v3's bench could not
#  report at all (0 mid-goal open_url rows).
#
#  *** READ THIS BEFORE READING ANY DELTA ***
#
#  Different training data AND a different bench. Every split changed:
#
#      cat_train  1722 -> 1959      cat_bench  417 -> 408
#      cat_eval    308 ->  408      STEP rows  115 ->  125
#
#  So the deltas below are NOT apples-to-apples. A large drop still means
#  something; a +/-0.01 wobble does not.
#
#  WHAT THE DEFECT ACTUALLY IS -- a correction worth reading
#
#  It was first described as "the model will not follow a goal's remaining
#  clause once the first clause is done", i.e. a class-TRANSITION problem.
#  Scoring v2's own saved predictions on the transition metric shows that is
#  wrong: v2's GAP accuracy is 0.963 and it is 100% correct on 8 of its 9 gap
#  pairs. It switches class perfectly well.
#
#  All 10 of v2's errors are two things, neither of them a transition problem:
#
#    7 rows   gold=browser, pred=interaction, tool=open_url
#               4 after open_application_cmd  (application -> browser)
#               3 after search_browser        (browser -> browser, SAME class)
#             6 of the 7 at confidence 0.90-0.94, so no gate would catch them.
#    3 rows   "bring up file explorer" and two typo variants: gold=application,
#             pred=file_explorer, axis=url_vs_app. That is an unsettled
#             labelling convention, not a model error.
#
#  Because 3 of the 7 are SAME-class, a gap/transition metric puts them in the
#  wrong bucket and misses them. The real shape is: `open_url` was 19 of 158
#  browser continuations in v2's training data, so the model learned it as an
#  OPENER and never as a next action -- whatever preceded it.
#
#  What this build changed, measured by research/probe_continuation.py:
#      open_url as a continuation   19/158 (12%)  ->  34/70 (48.6%)
#      bench has 10 open_url continuation rows, enough to detect the failure
#
#  So read, in this order: the browser-as-continuation slice and the open_url
#  rows at the bottom of this cell; then GAP next to SAME, to check the fix was
#  not bought by making the model switch class indiscriminately.
#
#  Needs only `DATA` and `OUT` from Cell 4. It loads the router and rebuilds the
#  question spec itself, so it is safe to drop in place of BOTH old eval cells.
# =============================================================================
import csv, json, collections, io, os
import laya

STEP_BASELINE = 0.939          # ckpt v2, on the 417-row bench (n=115)
EMPTY_BASELINE = 0.989         # ckpt v2, empty-DONE slice (n=179)
AXIS_BASELINE = 0.940          # ckpt v2, pooled minimal pairs (6/7 axes)

# ---------------------------------------------------------------------------
# The question spec. laya.train.rows_from_csv discovers labels "preserving order
# of appearance" in the TRAIN csv and uses a LIST of bare label names with a fixed
# instruction string -- not prose descriptions. Bench has a different order of
# appearance, so the order MUST come from cat_train.csv or the score is garbage.
#
# Belt and braces: the checkpoint writes the spec it was actually trained with to
# questions.json. Prefer that, and fall back to deriving it. If the two disagree,
# say so loudly rather than picking one.
# ---------------------------------------------------------------------------
def label_order(path):
    seen, labels = set(), []
    for r in csv.DictReader(io.open(path, encoding="utf-8-sig")):
        v = r["label"].strip()
        if v and v not in seen:
            seen.add(v)
            labels.append(v)
    return labels


derived = label_order(os.path.join(DATA, "cat_train.csv"))
qpath = os.path.join(OUT, "questions.json")
if os.path.exists(qpath):
    QUESTIONS = json.load(io.open(qpath, encoding="utf-8"))
    shipped = QUESTIONS["label"]["criteria"]
    if shipped != derived:
        print("WARNING: checkpoint questions.json disagrees with cat_train.csv")
        print("   checkpoint: %s" % shipped)
        print("   derived   : %s" % derived)
        print("   Using the checkpoint's -- it is what the weights were fitted to.")
    else:
        print("question spec matches cat_train.csv order: %s" % shipped)
else:
    QUESTIONS = {"label": {"type": "choice",
                           "instructions": "Classify the input into the correct "
                                           "category.",
                           "criteria": derived}}
    print("no questions.json in the checkpoint; derived: %s" % derived)

# Auto-select so this same file can be re-run locally on CPU to verify the
# Kaggle numbers. The encoder is ModernBERT at fp32, ~842 MB -- 417 rows takes a
# few minutes on CPU, which is fine for a verification pass.
try:
    import torch
    _DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    _DEV = "cpu"
print("loading %s on %s" % (OUT, _DEV))
router = laya.load(OUT, device=_DEV)

rows = list(csv.DictReader(io.open(f"{DATA}/cat_bench.csv", encoding="utf-8-sig")))

# ---------------------------------------------------------------------------
# The join. 14 bench texts appear twice in meta_bench.csv (same sentence, two
# different gold categories -- that is intentional, they are the minimal pairs).
# Keying the lookup on text alone lets the second row overwrite the first and
# silently reassigns ~5 rows between the INV and DIR buckets. Key on
# (text, category) instead; verified locally to leave 0 rows unjoined.
# ---------------------------------------------------------------------------
meta = {}
for m in csv.DictReader(io.open(f"{DATA}/meta_bench.csv", encoding="utf-8-sig")):
    meta.setdefault((m["text"], m["category"]), m)

unjoined = [r for r in rows if (r["text"], r["label"]) not in meta]
if unjoined:
    raise SystemExit("%d bench rows did not join to meta -- fix before trusting "
                     "any slice number below" % len(unjoined))

detail = []
for r in rows:
    a = router.predict(r["text"], QUESTIONS)["answers"]["label"]
    m = meta[(r["text"], r["label"])]
    done = r["text"].split("DONE:")[1].split("NEXT:")[0].strip()
    detail.append({
        "text": r["text"], "gold": r["label"], "pred": a["choice"],
        "conf": float(a.get("confidence", 1.0)),
        "test_type": m.get("test_type", "?"), "axis": m.get("axis", ""),
        "tool": m.get("tool", ""), "kind": m.get("kind", ""),
        "depth": 0 if done == "(nothing yet)" else done.count("->"),
        "correct": r["label"] == a["choice"],
    })


def acc(ds):
    return (sum(d["correct"] for d in ds) / len(ds)) if ds else float("nan")


def macro_f1(ds):
    f1s = []
    for c in sorted({d["gold"] for d in ds}):
        tp = sum(1 for d in ds if d["gold"] == c and d["pred"] == c)
        fp = sum(1 for d in ds if d["gold"] != c and d["pred"] == c)
        fn = sum(1 for d in ds if d["gold"] == c and d["pred"] != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1s) / len(f1s) if f1s else float("nan")


def majority(ds):
    """Accuracy of always predicting this slice's most common gold label.
    A slice score only means something next to this."""
    if not ds:
        return float("nan")
    c = collections.Counter(d["gold"] for d in ds)
    return c.most_common(1)[0][1] / len(ds)


# ===========================================================================
#  THE THREE NUMBERS
# ===========================================================================
empty = [d for d in detail if d["depth"] == 0]
step = [d for d in detail if d["test_type"] == "STEP"]
stateful = [d for d in detail if d["depth"] > 0]

print("=" * 74)
print(" THE THREE NUMBERS -- report all three, never the first alone")
print("=" * 74)
print("                        n     acc     majority   prev ckpt   verdict")


def line(name, ds, prev):
    if not ds:
        print("   %-18s  --    (slice is empty -- check the build)" % name)
        return
    a, mj = acc(ds), majority(ds)
    skill = a - mj
    verdict = ("NO SKILL" if skill < 0.05 else
               "weak" if skill < 0.20 else "ok")
    delta = "" if prev is None else "%+.3f" % (a - prev)
    print("   %-18s %4d   %.3f    %.3f      %s %-7s %s"
          % (name, len(ds), a, mj, ("%.3f" % prev) if prev else "  --  ",
             delta, verdict))


line("overall", detail, None)
line("empty-DONE", empty, EMPTY_BASELINE)
line("STEP  <-- THIS", step, STEP_BASELINE)
line("all stateful", stateful, None)
print()
print("   overall macro-F1   %.3f   (ckpt v2 0.974, DIFFERENT bench)"
      % macro_f1(detail))
print("   STEP   macro-F1   %.3f" % macro_f1(step))
print()
print("   'majority' = always predict this slice's commonest label. An accuracy")
print("   that does not clear it by a wide margin is not a result.")

# ===========================================================================
#  Where it fails: by depth, and which way it leans
# ===========================================================================
print("\n" + "=" * 74)
print(" accuracy by history depth")
print("=" * 74)
by_depth = collections.defaultdict(list)
for d in detail:
    by_depth[d["depth"]].append(d)
for k in sorted(by_depth):
    v = by_depth[k]
    spread = collections.Counter(d["gold"] for d in v)
    notes = []
    if len(spread) == 1:
        notes.append("SINGLE-CLASS (all %s) -- acc here IS the majority rate "
                     "and measures nothing" % next(iter(spread)))
    if len(v) < 20:
        notes.append("too few rows")
    print("   DONE depth %d   %3d rows   acc %.3f   majority %.3f   %d classes%s"
          % (k, len(v), acc(v), majority(v), len(spread),
             ("   <- " + "; ".join(notes)) if notes else ""))
print("\n   ckpt v2 ran 0.989 / 0.929 / 1.000 at depths 0 / 1 / 2 -- the decay")
print("   the untrained model showed (0.556 -> 0.469 -> 0.488) was already gone.")
print("   Watch instead for depth 1-2 FALLING now: the gap rows make those")
print("   slices genuinely harder, because the next class no longer follows")
print("   from the last one. A small drop here bought with a big GAP rise is")
print("   the trade this run is making on purpose.")
print()
print("   KNOWN BENCH LIMITATION, stated so the trend is not over-read:")
print("   depths 3 and 4 are 100% `interaction` (21 and 2 rows). Authored chains")
print("   end in a keyboard or mouse action, so the deepest NEXT: step almost")
print("   always lands there. A model that predicts `interaction` at depth>=3")
print("   scores 1.000 on those slices with no understanding at all. Read the")
print("   depth trend across 0 -> 1 -> 2 only, where there are 3+ classes each.")

print("\n" + "=" * 74)
print(" predicted vs gold distribution (the previous failure mode)")
print("=" * 74)
pc = collections.Counter(d["pred"] for d in detail)
gc = collections.Counter(d["gold"] for d in detail)
print("   %-15s %6s %6s %8s" % ("class", "gold", "pred", "ratio"))
for c in sorted(gc, key=lambda x: -gc[x]):
    r = pc[c] / gc[c] if gc[c] else float("nan")
    flag = "  <- OVER-PREDICTED" if r > 1.4 else ("  <- under" if r < 0.7 else "")
    print("   %-15s %6d %6d %8.2f%s" % (c, gc[c], pc[c], r, flag))
print("\n   Untrained: application 2.03x over, interaction 0.40x under -- it")
print("   read the goal's FIRST action and ignored what was already done.")
print("   ckpt v2 fixed that: every ratio landed in 0.93-1.07. A ratio drifting")
print("   out again on THIS bench means the gap rows traded one prior for")
print("   another, which would be a regression dressed up as a fix.")

print("\nper-class recall:")
by = collections.defaultdict(list)
for d in detail:
    by[d["gold"]].append(d)
for c in sorted(by):
    print("   %-15s %3d/%3d = %.3f" % (c, sum(x["correct"] for x in by[c]),
                                       len(by[c]), acc(by[c])))

print("\nby CheckList type:")
bt = collections.defaultdict(list)
for d in detail:
    bt[d["test_type"]].append(d)
for t in sorted(bt):
    print("   %-9s %3d/%3d = %.3f" % (t, sum(x["correct"] for x in bt[t]),
                                      len(bt[t]), acc(bt[t])))

# ===========================================================================
#  Per-axis minimal pairs -- the metric that cannot be gamed by class priors
# ===========================================================================
print("\n" + "=" * 74)
print(" per-axis minimal-pair accuracy   (ckpt v2 %.3f pooled, 6/7 axes)"
      % AXIS_BASELINE)
print("=" * 74)
axis_hits = collections.defaultdict(list)
for d in detail:
    if d["axis"]:
        axis_hits[d["axis"]].append(d["correct"])
pooled = [ok for v in axis_hits.values() for ok in v]
full = 0
for ax in sorted(axis_hits):
    v = axis_hits[ax]
    ok = sum(v)
    if ok == len(v):
        full += 1
    print("   %-24s %2d/%2d = %.3f%s"
          % (ax, ok, len(v), ok / len(v), "  FULLY CORRECT" if ok == len(v) else ""))
print("\n   pooled                %3d/%3d = %.3f   (ckpt v2 %.3f)"
      % (sum(pooled), len(pooled), sum(pooled) / len(pooled), AXIS_BASELINE))
print("   axes fully correct    %d/%d            (ckpt v2 6/7)" % (full, len(axis_hits)))
print("\n   NOTE: search_vs_research scored 0.500 before and all three failures were")
print("   'find out the capital of peru' (gold search_browser, pred research). That")
print("   is a labelling-convention dispute, not model error. Settle the convention")
print("   before crediting or blaming this axis.")

# ===========================================================================
#  Confidence: is it usable as an abstention gate yet?
# ===========================================================================
print("\n" + "=" * 74)
print(" confidence as a gate   (Finding 1: it was useless on the last checkpoint)")
print("=" * 74)
cw = [d["conf"] for d in detail if not d["correct"]]
cr = [d["conf"] for d in detail if d["correct"]]
print("   mean conf when RIGHT %.3f  (n=%d)" % (sum(cr) / len(cr), len(cr)))
if cw:
    print("   mean conf when WRONG %.3f  (n=%d)" % (sum(cw) / len(cw), len(cw)))
    print("   separation           %.3f   <- untrained 0.059 = no signal"
          % (sum(cr) / len(cr) - sum(cw) / len(cw)))
print("\n   thresh  coverage        accepted-acc   err")
best = None
for t in [i / 100.0 for i in range(0, 100, 2)]:
    ar = [d for d in detail if d["conf"] >= t]
    if not ar:
        continue
    cov, a = len(ar) / len(detail), acc(ar)
    if (1 - a) <= 0.10 and best is None and cov >= 0.5:
        best = (t, cov, a)
    if abs(t * 100 % 10) < 1e-6:
        print("   %.2f    %.3f (%3d)    %.3f        %.3f" % (t, cov, len(ar), a, 1 - a))
if best:
    print("\n   lowest threshold with <=10%% err and >=50%% coverage: %.2f"
          "  (coverage %.3f, acc %.3f)" % best)
    print("   -> candidate for CONFIDENCE_THRESHOLD in brain.py")
else:
    print("\n   no threshold reaches <=10% error at >=50% coverage.")
    print("   Report that. Do not quietly relax the target -- and note that")
    print("   abstention then has to come from an out_of_scope CLASS, which the")
    print("   dataset does not contain yet. cat6's 6th class is goal_complete")
    print("   (termination), which is a DIFFERENT decision.")

# ===========================================================================
#  Errors, worst slice first
# ===========================================================================
errs = [d for d in detail if not d["correct"]]
print("\n" + "=" * 74)
print(" every error (%d of %d), STEP rows first" % (len(errs), len(detail)))
print("=" * 74)
for d in sorted(errs, key=lambda x: (x["test_type"] != "STEP", -x["depth"],
                                     x["gold"])):
    print("   [%-8s d%d] gold=%-13s pred=%-13s conf=%.2f  %r"
          % (d["test_type"], d["depth"], d["gold"], d["pred"], d["conf"],
             d["text"].replace("\n", " | ")[:95]))

# ===========================================================================
#  Save
# ===========================================================================
with io.open("/kaggle/working/preds_bench_v5.csv", "w", newline="",
             encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["gold", "pred", "correct", "conf", "test_type", "axis", "tool",
                "kind", "depth", "text"])
    for d in detail:
        w.writerow([d["gold"], d["pred"], int(d["correct"]), round(d["conf"], 4),
                    d["test_type"], d["axis"], d["tool"], d["kind"], d["depth"],
                    d["text"]])

report = {
    "n_bench": len(detail),
    "overall_acc": round(acc(detail), 4),
    "overall_macro_f1": round(macro_f1(detail), 4),
    "empty_done": {"n": len(empty), "acc": round(acc(empty), 4),
                   "majority": round(majority(empty), 4), "prev": EMPTY_BASELINE},
    "step": {"n": len(step), "acc": round(acc(step), 4),
             "macro_f1": round(macro_f1(step), 4),
             "majority": round(majority(step), 4), "prev": STEP_BASELINE},
    "by_depth": {str(k): {"n": len(v), "acc": round(acc(v), 4),
                          "majority": round(majority(v), 4)}
                 for k, v in sorted(by_depth.items())},
    "per_axis": {a: round(sum(v) / len(v), 4) for a, v in sorted(axis_hits.items())},
    "per_axis_pooled": round(sum(pooled) / len(pooled), 4),
    "axes_fully_correct": full,
    "axes_total": len(axis_hits),
    "pred_distribution": dict(pc),
    "gold_distribution": dict(gc),
    "threshold_candidate": best[0] if best else None,
    "conf_separation": round(sum(cr) / len(cr) - sum(cw) / len(cw), 4) if cw else None,
}
with io.open("/kaggle/working/report_v5.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print("\nwrote /kaggle/working/preds_bench_v5.csv and report_v4.json")
print("\nPaste report_v4.json back into the chat -- that is the whole result.")


# ===========================================================================
#  THE GAP-TRANSITION SLICE  --  the reason this retrain happened
# ===========================================================================
#  A "gap" row is a STEP row where the class of the NEXT: step differs from the
#  class of the last tool in DONE:. Those are the rows where predicting the
#  marginal is wrong, and they are the rows ckpt v2 got wrong. Before this
#  dataset version they barely existed, so 0.939 was measured almost entirely
#  on rows where staying put was the right answer.
#
#  The tool -> category map is inlined (the Kaggle session has no repo copy); it
#  is checked against src/tools/registry.py by research/kaggle/make_eval_v4.py.
#
#  Read the SAME-class row too. If GAP went up while SAME went down, the model
#  has learned to switch classes indiscriminately, which is the opposite error
#  and just as broken.
# ===========================================================================
TOOL_CATEGORY = {
    "click": "interaction",
    "copy_file": "file_explorer",
    "create_event": "browser",
    "create_folder": "file_explorer",
    "delete_item": "file_explorer",
    "double_click": "interaction",
    "get_all_file_names": "file_explorer",
    "get_file_metadata": "file_explorer",
    "get_mouse_position": "interaction",
    "get_unread_emails": "browser",
    "get_upcoming_events": "browser",
    "list_directory": "file_explorer",
    "list_research": "research",
    "move_file": "file_explorer",
    "move_mouse": "interaction",
    "open_app": "application",
    "open_application_cmd": "application",
    "open_application_gui": "application",
    "open_folder": "file_explorer",
    "open_url": "browser",
    "organize_files": "file_explorer",
    "press_hotkey": "interaction",
    "press_key": "interaction",
    "read_research": "research",
    "rename_file": "file_explorer",
    "research_topic": "research",
    "right_click": "interaction",
    "search_browser": "browser",
    "search_files": "file_explorer",
    "send_email": "browser",
    "take_screenshot": "interaction",
    "type_text": "interaction",
    "wait_for_new_email": "browser"
}

import re as _re

_DONE_LINE = _re.compile(r"^\s*\d+\.\s*(\S+)\s*->")


def _last_done_tool(text):
    body = text.split("DONE:", 1)[1].split("NEXT:", 1)[0] if "DONE:" in text else ""
    tools = [m.group(1) for m in (_DONE_LINE.match(ln) for ln in body.split(chr(10)))
             if m]
    return tools[-1] if tools else None


_unmapped = set()
for d in detail:
    t = _last_done_tool(d["text"])
    d["prev_tool"] = t
    if t is None:
        d["transition"] = "none"          # empty DONE:, nothing to continue from
        continue
    prev_cat = TOOL_CATEGORY.get(t)
    if prev_cat is None:
        _unmapped.add(t)
        d["transition"] = "unmapped"
        continue
    d["prev_cat"] = prev_cat
    d["transition"] = "gap" if prev_cat != d["gold"] else "same"

print(chr(10) + "=" * 74)
print(" GAP vs SAME transitions   *** THE NUMBER THIS RUN EXISTS TO MOVE ***")
print("=" * 74)
if _unmapped:
    print("   WARNING: %d tool name(s) not in TOOL_CATEGORY: %s"
          % (len(_unmapped), sorted(_unmapped)))
    print("   Those rows are excluded below. Fix the map before trusting this.")

gap = [d for d in detail if d.get("transition") == "gap"]
same = [d for d in detail if d.get("transition") == "same"]

# built unconditionally so the report can serialise it either way
_bp = collections.defaultdict(list)
for d in gap:
    _bp[(d.get("prev_cat", "?"), d["gold"])].append(d)

print("                        n     acc     majority   skill")
for nm, ds in (("GAP (class switch)", gap), ("SAME (class stays)", same)):
    if not ds:
        print("   %-20s  --    SLICE IS EMPTY -- the build did not produce these"
              % nm)
        continue
    a, mj = acc(ds), majority(ds)
    print("   %-20s %4d   %.3f    %.3f      %+.3f %s"
          % (nm, len(ds), a, mj, a - mj,
             "NO SKILL" if a - mj < 0.05 else "weak" if a - mj < 0.20 else "ok"))

if gap:
    print(chr(10) + "   gap accuracy by (from -> to) class pair:")
    for k in sorted(_bp, key=lambda k: (-len(_bp[k]), k)):
        v = _bp[k]
        print("      %-14s -> %-14s %2d/%2d = %.3f"
              % (k[0], k[1], sum(x["correct"] for x in v), len(v), acc(v)))

    _ge = [d for d in gap if not d["correct"]]
    print(chr(10) + "   gap errors (%d of %d):" % (len(_ge), len(gap)))
    for d in _ge:
        print("      from=%-13s gold=%-13s pred=%-13s conf=%.2f  %r"
              % (d.get("prev_cat", "?"), d["gold"], d["pred"], d["conf"],
                 d["text"].replace(chr(10), " | ")[:85]))

    print(chr(10) + "   ckpt v2 context: 7 of its 10 errors were exactly this, six of")
    print("   them at confidence 0.90-0.94 -- confidently wrong, so a gate would")
    print("   not have caught them. If gap accuracy is high now, check that the")
    print("   SAME slice did not pay for it.")

report["gap"] = ({"n": len(gap), "acc": round(acc(gap), 4),
                  "majority": round(majority(gap), 4)} if gap else None)
report["same"] = ({"n": len(same), "acc": round(acc(same), 4),
                   "majority": round(majority(same), 4)} if same else None)
report["gap_pairs"] = {"%s->%s" % k: [sum(x["correct"] for x in v), len(v)]
                       for k, v in sorted(_bp.items())}
report["transition_counts"] = dict(
    collections.Counter(d.get("transition", "?") for d in detail))
report["unmapped_tools"] = sorted(_unmapped)


# ===========================================================================
#  CONTINUATION vs OPENER  --  the slice that matches what actually broke
# ===========================================================================
#  v2's 7 real errors were all "predict this class as a NEXT action", and 3 of
#  them did not cross a class boundary, so the GAP slice above cannot see them.
#  This is the same question asked the right way: for each gold class, is the
#  model as good at choosing it mid-chain as it is at choosing it first?
#
#  A class with high opener accuracy and low continuation accuracy is the v2
#  failure, whether or not a class boundary was crossed.
# ===========================================================================
print(chr(10) + "=" * 74)
print(" accuracy as OPENER vs as CONTINUATION, by gold class")
print("=" * 74)
print("   v2 context: it answered `interaction` for 7 open_url continuations at")
print("   conf 0.90-0.94. Watch the `browser` continuation cell specifically.")
print()
print("   %-15s %18s %18s" % ("gold class", "opener (depth 0)", "continuation"))
for c in sorted({d["gold"] for d in detail}):
    o = [d for d in detail if d["gold"] == c and d["depth"] == 0]
    k = [d for d in detail if d["gold"] == c and d["depth"] > 0]
    def _f(ds):
        return "   --   (n=0)" if not ds else "%.3f (n=%3d)" % (acc(ds), len(ds))
    note = ""
    if o and k and acc(o) - acc(k) > 0.10:
        note = "  <- WORSE AS A CONTINUATION"
    print("   %-15s %18s %18s%s" % (c, _f(o), _f(k), note))

# The specific rows v2 got wrong, by tool. tool comes from meta_bench.
print(chr(10) + "   open_url rows (the exact v2 failure), by position:")
_ou = [d for d in detail if d["tool"] == "open_url"]
_ou_o = [d for d in _ou if d["depth"] == 0]
_ou_c = [d for d in _ou if d["depth"] > 0]
for nm, ds in (("as opener", _ou_o), ("as continuation", _ou_c)):
    if ds:
        print("      %-18s %2d/%2d = %.3f   mean conf %.3f"
              % (nm, sum(x["correct"] for x in ds), len(ds), acc(ds),
                 sum(x["conf"] for x in ds) / len(ds)))
    else:
        print("      %-18s no rows -- this bench cannot detect the v2 failure" % nm)
if _ou_c:
    _bad = [d for d in _ou_c if not d["correct"]]
    print("      v2 got 7 of these wrong. This checkpoint gets %d wrong." % len(_bad))
    for d in _bad:
        print("         pred=%-13s conf=%.2f  %r"
              % (d["pred"], d["conf"], d["text"].replace(chr(10), " | ")[:80]))

report["opener_vs_continuation"] = {}
for c in sorted({d["gold"] for d in detail}):
    o = [d for d in detail if d["gold"] == c and d["depth"] == 0]
    k = [d for d in detail if d["gold"] == c and d["depth"] > 0]
    report["opener_vs_continuation"][c] = {
        "opener": {"n": len(o), "acc": round(acc(o), 4)} if o else None,
        "continuation": {"n": len(k), "acc": round(acc(k), 4)} if k else None,
    }
report["open_url"] = {
    "opener": {"n": len(_ou_o), "acc": round(acc(_ou_o), 4)} if _ou_o else None,
    "continuation": ({"n": len(_ou_c), "acc": round(acc(_ou_c), 4),
                      "errors": len([d for d in _ou_c if not d["correct"]])}
                     if _ou_c else None),
    "v2_continuation_errors": 7,
}

with io.open("/kaggle/working/report_v5.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print(chr(10) + "report_v5.json (interim) written -- position slice follows.")
print("Paste it back into the chat -- that is the whole result.")


# ===========================================================================
#  TOOL x POSITION  --  the slice that would have caught the v3 defect
# ===========================================================================
# NL is defined HERE, in the generated cell. The first version of this file used
# NL from the GENERATOR's scope, so the text below referenced a name that only
# existed while writing the file and not while running it. compile() cannot see
# that -- a NameError is a runtime event -- so build_notebook_v4.py passed it
# and the v4 kernel errored after training and eval had already succeeded.
# build_notebook_v4.py now runs pyflakes, which does catch it.
NL = chr(10)
#  opener-vs-continuation, the slice that caught v2, buckets every non-opener
#  row as "continuation". v3 scored open_url continuation at 0.900 and was
#  still 1/5 on mid-goal open_url, because all 10 of its continuation rows were
#  FINAL steps. Middle and last are different positions and the model learns
#  them separately; a metric that merges them hides exactly this.
#
#  The general claim, which is the real lesson of v2 and v3 together: the model
#  does not learn "what does this goal need next", it learns, per tool, "where
#  in a goal does this tool appear". Any tool whose training rows cluster at one
#  position is wrong at the others, and no aggregate on a bench built by the
#  same composer will show it, because the bench inherits the clustering.
#
#  So: read the MIDDLE column. A tool with rows at first/last and n=0 in the
#  middle is not passing, it is unmeasured.
# ===========================================================================
import re as _re

_CON = [", then ", " and then ", ", and then ", " after that ", ", followed by ",
        " then ", ", once that is done", " and "]
_SPLIT = _re.compile("|".join(_re.escape(c) for c in
                               sorted(_CON, key=len, reverse=True)), _re.I)


def _nclause(goal):
    """Approximate clause count. " and " also joins noun phrases, so this
    over-counts sometimes; it is applied identically to every row, and is used
    to compare positions within one bench, so the bias cancels."""
    return max(1, len([p for p in _SPLIT.split(goal) if p and p.strip()]))


def _position(d):
    goal = d["text"].split("GOAL:", 1)[-1].split(NL)[0].strip()
    n = _nclause(goal)
    if n < 2:
        return "single"
    if d["depth"] == 0:
        return "first"
    if d["depth"] >= n - 1:
        return "last"
    return "middle"


for _d in detail:                                        # noqa: F821
    _d["position"] = _position(_d)

print(NL + "=" * 74)
print(" accuracy by POSITION IN THE GOAL (middle is the v3 blind spot)")
print("=" * 74)
print("   %-10s %7s  %s" % ("position", "n", "accuracy"))
for _p in ("single", "first", "middle", "last"):
    _ds = [d for d in detail if d["position"] == _p]       # noqa: F821
    if _ds:
        print("   %-10s %7d  %.4f" % (_p, len(_ds), acc(_ds)))  # noqa: F821
    else:
        print("   %-10s %7d  --" % (_p, 0))

print(NL + " per-tool, by position. MIDDLE n=0 means UNMEASURED, not passing.")
print("   %-24s %12s %12s %12s %12s" % ("tool", "single", "first", "MIDDLE", "last"))
_starved, _weak = [], []
for _t in sorted({d["tool"] for d in detail if d["tool"]}):   # noqa: F821
    _rows = [d for d in detail if d["tool"] == _t]            # noqa: F821
    _cells = {}
    for _p in ("single", "first", "middle", "last"):
        _ds = [d for d in _rows if d["position"] == _p]
        _cells[_p] = ("%.2f (n=%2d)" % (acc(_ds), len(_ds))) if _ds else "   -- "  # noqa: F821
    _mid = [d for d in _rows if d["position"] == "middle"]
    _flag = ""
    if not _mid and len(_rows) >= 6:
        _flag = "  <- UNMEASURED mid-goal"
        _starved.append(_t)
    elif _mid and acc(_mid) < 0.75:                           # noqa: F821
        _flag = "  <- FAILS mid-goal"
        _weak.append((_t, round(acc(_mid), 3), len(_mid)))     # noqa: F821
    print("   %-24s %12s %12s %12s %12s%s"
          % (_t, _cells["single"], _cells["first"], _cells["middle"],
             _cells["last"], _flag))

print(NL + " the open_url cell specifically (v3: 2 train / 0 bench mid-goal rows,")
print(" and 1/5 on a live probe of that shape at 0.846-0.959 confidence):")
_ou_m = [d for d in detail if d["tool"] == "open_url"              # noqa: F821
         and d["position"] == "middle"]
if _ou_m:
    print("   mid-goal open_url: %d/%d = %.3f   mean conf %.3f"
          % (sum(x["correct"] for x in _ou_m), len(_ou_m), acc(_ou_m),      # noqa: F821
             sum(x["conf"] for x in _ou_m) / len(_ou_m)))
    for _d in [x for x in _ou_m if not x["correct"]]:
        print("      WRONG pred=%-13s conf=%.2f  %r"
              % (_d["pred"], _d["conf"], _d["text"].replace(NL, " | ")[:78]))
else:
    print("   NO mid-goal open_url rows in this bench -- the fix is unverified,")
    print("   exactly as it was in v3. Treat any headline as blind to it.")

report["by_position"] = {                                          # noqa: F821
    p: ({"n": len([d for d in detail if d["position"] == p]),       # noqa: F821
         "acc": round(acc([d for d in detail if d["position"] == p]), 4)}  # noqa: F821
        if [d for d in detail if d["position"] == p] else None)     # noqa: F821
    for p in ("single", "first", "middle", "last")}
report["tool_position"] = {}                                       # noqa: F821
for _t in sorted({d["tool"] for d in detail if d["tool"]}):         # noqa: F821
    _rows = [d for d in detail if d["tool"] == _t]                  # noqa: F821
    report["tool_position"][_t] = {                                 # noqa: F821
        p: ({"n": len([d for d in _rows if d["position"] == p]),
             "acc": round(acc([d for d in _rows if d["position"] == p]), 4)}  # noqa: F821
            if [d for d in _rows if d["position"] == p] else None)
        for p in ("single", "first", "middle", "last")}
report["mid_goal_unmeasured_tools"] = _starved                      # noqa: F821
report["mid_goal_failing_tools"] = _weak                            # noqa: F821

with io.open("/kaggle/working/report_v5.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))                          # noqa: F821
print(NL + "report_v5.json written (adds by_position + tool_position).")
print("The MIDDLE column is the one this build exists to move.")

# ==========================================================================
# cell 6 of 6
# ==========================================================================
# ── Cell 6 (v5): get the checkpoint out of the session ───────────────────────
#
# WHY A DATASET AND NOT THE OUTPUT TAB
#   The browser download of a ~1.5 GB blob kept failing. A Dataset downloads
#   over the CLI, which is resumable and involves no browser.
#
#   kagglehub is already authenticated inside a Kaggle session. No token, no
#   secret, nothing pasted anywhere.
#
# KEEP IT PRIVATE.
#   The base checkpoint is Apache-2.0, but the training data is the owner's and
#   nothing here has been reviewed for release. dataset_upload creates private
#   by default -- do not change that.
#
# New handle (…-v5), not a new version of …-v4: the before/after comparison
# needs both checkpoints downloadable at once, and a version bump would make
# the old weights awkward to fetch.
import io
import json
import os
import shutil

import kagglehub

HANDLE = "kushhhhhh16/laya-router-cat-v5"

need = ["model.safetensors", "questions.json"]
missing = [f for f in need if not os.path.exists(os.path.join(OUT, f))]
if missing:
    raise SystemExit("%s is missing %s -- did training finish?" % (OUT, missing))

# The question spec is the one thing that makes the weights usable later. Without
# it in the directory, inference has to guess the label order and will be
# silently wrong rather than loudly broken.
spec = json.load(io.open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
print("questions.json criteria:", spec["label"]["criteria"])
assert spec["label"]["criteria"] == ["application", "interaction", "browser",
                                     "research", "file_explorer"], \
    "the checkpoint's label order is not the one the repo expects"

# The eval artifacts travel inside the checkpoint dir: they are the evidence for
# what it scores, and a checkpoint without them is hard to trust months later.
for f in ("preds_bench_v5.csv", "report_v5.json"):
    src = os.path.join("/kaggle/working", f)
    if os.path.exists(src):
        shutil.copy(src, OUT)
        print("bundled", f)
    else:
        print("WARNING: %s not found -- run the eval cell first" % f)

for junk in ("laya-router-cat.zip", "laya-router-cat-v2.zip",
             "laya-router-cat-v5.zip"):
    p = os.path.join("/kaggle/working", junk)
    if os.path.exists(p):
        os.remove(p)
        print("removed stale", junk)

size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(OUT) for f in fs)
print("\nuploading %.2f GB from %s" % (size / 1e9, OUT))

# Read the headline numbers out of the report rather than hardcoding them, so the
# version notes cannot drift from what was actually measured.
_r = {}
_rp = os.path.join(OUT, "report_v5.json")
if os.path.exists(_rp):
    _r = json.load(io.open(_rp, encoding="utf-8"))
_gap = (_r.get("gap") or {})
notes = (
    "5-class state-conditioned router, trained on the gap-filled build "
    "(cat_train 3198, bench 677, gap transitions closed, per-gap-edge chain "
    "floor of 3, and a split repair that guarantees every bench tool "
    "transition has train support). laya 0.4.6, 4 "
    "epochs, rlcd -- same recipe as v2/v3/v4, only the data differs. "
    "overall %s | STEP %s | GAP %s (majority %s, n=%s). "
    "Comparable to v3 0.9802 and v4 0.9762 only via the local controls in research/control/; this bench is 677 rows. "
    "The number that matters is tool_position.open_url.middle, which was "
    "0/8 on both v3 and v4."
    % (_r.get("overall_acc"), (_r.get("step") or {}).get("acc"),
       _gap.get("acc"), _gap.get("majority"), _gap.get("n"))
)
print("version notes:", notes)

kagglehub.dataset_upload(HANDLE, OUT, version_notes=notes)

print("\nuploaded. On the laptop, no browser involved:\n")
print("  ./venv/Scripts/kaggle.exe datasets download %s \\" % HANDLE)
print("      -p models/laya-router-cat-v5 --unzip")
print("\nthen re-score it locally against the same bench:\n")
print("  ./venv/Scripts/python.exe research/verify_v3.py   # retarget to v4 first")

