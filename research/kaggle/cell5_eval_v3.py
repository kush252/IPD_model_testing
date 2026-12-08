# =============================================================================
#  Cell 5 (v3) - replaces the old Cell 5 + Cell 7 eval blocks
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
#  THE ANCHORS TO BEAT (all measured on the PREVIOUS checkpoint, see RESULTS.md)
#
#    overall accuracy        0.946   <- on the OLD 417-row-ago bench. NOT comparable.
#    overall macro-F1        0.943   <- same caveat
#    empty-DONE slice        0.961   (n=228)   expect roughly flat
#    STEP slice              ~0.530  (n=300 composed)  *** THE NUMBER ***
#    per-axis pooled         0.912   (5/7 axes fully correct)
#    mean confidence         0.842   (242/257 cleared 0.72)
#
#  Overall accuracy may well DROP a little. Bench is now stratified by chain depth,
#  so it is a harder distribution than the one 0.946 was measured on. A drop there
#  with a rise in STEP is a win, not a regression. Do not read the first row alone.
#
#  Needs only `DATA` and `OUT` from Cell 4. It loads the router and rebuilds the
#  question spec itself, so it is safe to drop in place of BOTH old eval cells.
# =============================================================================
import csv, json, collections, io, os
import laya

STEP_BASELINE = 0.530          # previous checkpoint, composed STEP rows
EMPTY_BASELINE = 0.961         # previous checkpoint, empty-DONE slice
AXIS_BASELINE = 0.912          # previous checkpoint, pooled minimal pairs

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
print("   overall macro-F1   %.3f   (prev 0.943, on an easier bench -- see header)"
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
print("\n   Previous checkpoint fell 0.556 -> 0.469 -> 0.488 as depth rose.")
print("   If accuracy still falls with depth, the history is still being ignored.")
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
print("\n   Previously: application 68 gold / 138 pred (2.03x),")
print("               interaction 153 gold / 61 pred (0.40x).")
print("   It was reading the goal's FIRST action and ignoring what was already done.")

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
print(" per-axis minimal-pair accuracy   (prev %.3f pooled, 5/7 axes)"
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
print("\n   pooled                %3d/%3d = %.3f   (prev %.3f)"
      % (sum(pooled), len(pooled), sum(pooled) / len(pooled), AXIS_BASELINE))
print("   axes fully correct    %d/%d            (prev 5/7)" % (full, len(axis_hits)))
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
    print("   separation           %.3f   <- previously 0.059, i.e. no signal"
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
with io.open("/kaggle/working/preds_bench_v3.csv", "w", newline="",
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
with io.open("/kaggle/working/report_v3.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print("\nwrote /kaggle/working/preds_bench_v3.csv and report_v3.json")
print("\nPaste report_v3.json back into the chat -- that is the whole result.")
