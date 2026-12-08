# ── 6-way head: the five routing categories plus `out_of_scope` ──────────────
#
# WHY
#   research/probe_out_of_scope.py measured v3 clearing its own 0.35 gate on
#   77% of 421 known-unanswerable instructions, 210 of them above 0.90:
#
#       "Can you set VLC's max volume to 150%"       -> application 0.963
#       "Use GIMP only to convert my RAW to JPEG"    -> application 0.964
#
#   The router answers "which of my five classes", never "none of them",
#   because out_of_scope is not in the label set. A threshold cannot fix that.
#   This trains the sixth class.
#
# WHAT SUCCESS LOOKS LIKE, AND WHAT FAILURE LOOKS LIKE
#   The thing to fear is not low out_of_scope recall -- it is high recall bought
#   with in-scope precision. An agent that refuses work it can do is worse than
#   one that over-attempts, because over-attempting is at least recoverable by
#   the verifier. So the report leads with BOTH:
#
#       out_of_scope recall      -- did it learn to refuse
#       in-scope false-refusal   -- how often it refuses work it can do
#
#   and the second is the one that decides whether this ships.
#
#   The in-scope rows are the SAME 408 bench rows checkpoint v3 scores 0.995 on,
#   so in-scope accuracy here is directly comparable to that number. A drop
#   there is the price of the sixth class, measured rather than assumed.
#
# Needs DATA and BASE from the earlier cells.
import collections
import csv
import io
import json
import os
import time

OUT_OOS = "/kaggle/working/laya-router-cat6oos-v1"

EXPECT = {"cat6oos_train.csv": 2361, "cat6oos_eval.csv": 490,
          "cat6oos_bench.csv": 492}
V3_INSCOPE_ACC = 0.9951     # checkpoint v3 on the same 408 in-scope bench rows


def _rows(name):
    return list(csv.DictReader(io.open(os.path.join(DATA, name),  # noqa: F821
                                       encoding="utf-8-sig")))


for f, n in EXPECT.items():
    got = len(_rows(f))
    assert got == n, "%s has %d rows, expected %d -- wrong dataset version" % (
        f, got, n)
print("6-way data verified: %s" % EXPECT)

tr = _rows("cat6oos_train.csv")
bn = _rows("cat6oos_bench.csv")
labels, _seen = [], set()
for r in tr:
    v = r["label"].strip()
    if v and v not in _seen:
        _seen.add(v)
        labels.append(v)
print("train %d rows, %d classes: %s" % (len(tr), len(labels), labels))
assert "out_of_scope" in labels, "out_of_scope is not in the training labels"

dist = collections.Counter(r["label"] for r in tr)
print("train distribution: %s" % dict(dist.most_common()))
print("out_of_scope share: %.3f  (1/6 = 0.167)"
      % (dist["out_of_scope"] / len(tr)))

# meta6oos carries the source and depth of every out_of_scope row. The eval
# MUST split on depth: v2's defect was positional (open_url 15/15 as an opener,
# 0/10 as a continuation) and a refuser that only works on a fresh request is
# the same bug in a new place.
meta = {}
for m in _rows("meta6oos_bench.csv"):
    meta[m["text"]] = m
print("bench out_of_scope rows with meta: %d" % len(meta))

from laya.train import TrainConfig, finetune  # noqa: E402

cfg = TrainConfig(epochs=4, micro_batch=8, grad_accum=8, loss="rlcd",
                  target_error=0.10, seed=0)
t0 = time.time()
summary = finetune(data=os.path.join(DATA, "cat6oos_train.csv"),  # noqa: F821
                   model_dir=BASE,                                # noqa: F821
                   output_dir=OUT_OOS, config=cfg, device="cuda")
print("\ntrained in %.0f s" % (time.time() - t0))
for k, v in summary.items():
    print("   %s: %s" % (k, v))

import laya  # noqa: E402

router = laya.load(OUT_OOS, device="cuda")
spec = json.load(io.open(os.path.join(OUT_OOS, "questions.json"),
                         encoding="utf-8"))
qid = list(spec.keys())[0]
print("\nquestion id %r, criteria %s" % (qid, spec[qid]["criteria"]))
if spec[qid]["criteria"] != labels:
    print("WARNING: checkpoint label order != train order of appearance")

t0 = time.time()
detail = []
for r in bn:
    a = router.predict(r["text"], spec)["answers"][qid]
    m = meta.get(r["text"], {})
    done = r["text"].split("DONE:")[1].split("NEXT:")[0].strip() \
        if "DONE:" in r["text"] else ""
    detail.append({
        "gold": r["label"], "pred": a["choice"],
        "conf": float(a.get("confidence", 1.0)),
        "source": m.get("source", "in_scope"),
        "depth": 0 if (not done or done == "(nothing yet)") else done.count("->"),
        "text": r["text"],
    })
print("scored %d rows in %.1f s" % (len(bn), time.time() - t0))


def acc(ds):
    return sum(d["gold"] == d["pred"] for d in ds) / len(ds) if ds else float("nan")


ins = [d for d in detail if d["gold"] != "out_of_scope"]
oos = [d for d in detail if d["gold"] == "out_of_scope"]

print("\n" + "=" * 72)
print(" THE TWO NUMBERS THAT DECIDE WHETHER THIS SHIPS")
print("=" * 72)
refused = [d for d in ins if d["pred"] == "out_of_scope"]
print("   in-scope accuracy        %.4f  (n=%d)   v3 without the 6th class: %.4f"
      % (acc(ins), len(ins), V3_INSCOPE_ACC))
print("   in-scope FALSE REFUSALS  %d/%d = %.4f   <- the number that matters"
      % (len(refused), len(ins), len(refused) / len(ins)))
print("   out_of_scope recall      %.4f  (n=%d)" % (acc(oos), len(oos)))
print()
print("   An agent that refuses work it CAN do is worse than one that")
print("   over-attempts: over-attempting is recoverable by the verifier, a")
print("   refusal is not. So a high out_of_scope recall bought with false")
print("   refusals is a regression, however good the recall looks.")

_drop = V3_INSCOPE_ACC - acc(ins)
print("\n   in-scope accuracy change vs v3: %+.4f %s"
      % (-_drop, "(the price of the sixth class)" if _drop > 0.005 else "(no "
         "meaningful cost)"))

print("\n" + "=" * 72)
print(" out_of_scope recall by source and position")
print("=" * 72)
print("   CLINC-OOS was rejected as a source (66.8% of it is in scope here),")
print("   so oos_unsupported is the only source: real desktop commands with no")
print("   tool to express them. There is no easy floor propping this up.")
print()
by = collections.defaultdict(list)
for d in oos:
    by[(d["source"], d["depth"])].append(d)
for k in sorted(by):
    v = by[k]
    print("   %-18s depth %d   %2d/%2d = %.3f"
          % (k[0], k[1], sum(x["gold"] == x["pred"] for x in v), len(v), acc(v)))
d0 = [d for d in oos if d["depth"] == 0]
d1 = [d for d in oos if d["depth"] > 0]
if d0 and d1:
    print("\n   depth 0 %.3f   vs   depth >=1 %.3f" % (acc(d0), acc(d1)))
    if acc(d0) - acc(d1) > 0.15:
        print("   -> POSITIONAL, exactly like v2's open_url defect: it can")
        print("      refuse a fresh request and not a second clause. The")
        print("      continuation case is the dangerous one -- the agent has")
        print("      already acted.")
    else:
        print("   -> not positional; it refuses mid-chain as well as up front.")

print("\nwhere missed out_of_scope rows went instead:")
mis = collections.Counter(d["pred"] for d in oos if d["pred"] != "out_of_scope")
for c, k in mis.most_common():
    print("   %-15s %3d" % (c, k))

print("\nthe in-scope rows it wrongly refused (%d):" % len(refused))
for d in sorted(refused, key=lambda d: -d["conf"])[:20]:
    print("   conf=%.3f gold=%-14s %r"
          % (d["conf"], d["gold"], d["text"].replace(chr(10), " | ")[:78]))

print("\nthe out_of_scope rows it missed, most confident first:")
for d in sorted((x for x in oos if x["pred"] != "out_of_scope"),
                key=lambda d: -d["conf"])[:15]:
    print("   conf=%.3f pred=%-14s %r"
          % (d["conf"], d["pred"], d["text"].replace(chr(10), " | ")[:78]))

cr = [d["conf"] for d in detail if d["gold"] == d["pred"]]
cw = [d["conf"] for d in detail if d["gold"] != d["pred"]]
print("\nconfidence: right %.3f (n=%d)" % (sum(cr) / len(cr), len(cr)))
if cw:
    print("            wrong %.3f (n=%d)  separation %.3f"
          % (sum(cw) / len(cw), len(cw), sum(cr) / len(cr) - sum(cw) / len(cw)))
    print("   v3's separation on the 5-way bench was 0.795, which is what made")
    print("   CONFIDENCE_THRESHOLD=0.35 fittable. If this collapses, the gate")
    print("   has to be re-fitted for this checkpoint before it is used.")

report = {
    "n_bench": len(detail), "n_train": len(tr),
    "classes": labels,
    "train_distribution": dict(dist),
    "oos_train_share": round(dist["out_of_scope"] / len(tr), 4),
    "in_scope": {"n": len(ins), "acc": round(acc(ins), 4),
                 "false_refusals": len(refused),
                 "false_refusal_rate": round(len(refused) / len(ins), 4),
                 "v3_acc_without_6th_class": V3_INSCOPE_ACC},
    "out_of_scope": {"n": len(oos), "recall": round(acc(oos), 4),
                     "depth0": {"n": len(d0), "recall": round(acc(d0), 4)}
                     if d0 else None,
                     "depth1plus": {"n": len(d1), "recall": round(acc(d1), 4)}
                     if d1 else None},
    "missed_oos_went_to": dict(mis),
    "conf_right": round(sum(cr) / len(cr), 4) if cr else None,
    "conf_wrong": round(sum(cw) / len(cw), 4) if cw else None,
    "separation": round(sum(cr) / len(cr) - sum(cw) / len(cw), 4) if cw else None,
    "caveats": [
        "out_of_scope labels are the harvester's RULE, not human gold.",
        "bench has %d out_of_scope rows; one error moves recall by %.3f."
        % (len(oos), 1.0 / max(1, len(oos))),
        "CLINC-OOS was rejected as a source: 66.8%% of its utterances are "
        "web-searchable questions and some are outright in scope here.",
    ],
}
with io.open("/kaggle/working/report_oos.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
with io.open("/kaggle/working/preds_oos_bench.csv", "w", newline="",
             encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["gold", "pred", "correct", "conf", "source", "depth", "text"])
    for d in detail:
        w.writerow([d["gold"], d["pred"], int(d["gold"] == d["pred"]),
                    round(d["conf"], 4), d["source"], d["depth"], d["text"]])
print("\nwrote report_oos.json and preds_oos_bench.csv")

# PRIVATE. The sources are permissive (OSWorld Apache-2.0, WAA MIT) but the
# in-scope half is the owner's data and none of it is reviewed for release.
import shutil  # noqa: E402

import kagglehub  # noqa: E402

for f in ("report_oos.json", "preds_oos_bench.csv"):
    shutil.copy(os.path.join("/kaggle/working", f), OUT_OOS)
kagglehub.dataset_upload(
    "kushhhhhh16/laya-router-cat6oos-v1", OUT_OOS,
    version_notes="6-way head: the 5 routing categories plus out_of_scope. "
                  "laya 0.4.6, 4 epochs, rlcd, %d train rows (%.1f%% oos). "
                  "in-scope acc %.4f (v3 5-way: %.4f) | false-refusal rate "
                  "%.4f | out_of_scope recall %.4f. See report_oos.json."
                  % (len(tr), 100 * dist["out_of_scope"] / len(tr),
                     acc(ins), V3_INSCOPE_ACC, len(refused) / len(ins),
                     acc(oos)))
print("\nuploaded kushhhhhh16/laya-router-cat6oos-v1")
