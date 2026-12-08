# -*- coding: utf-8 -*-
"""Reproduce the Kaggle run's held-out scores locally, from the downloaded weights.

Why this exists: the 0.946 / 0.943 figures in RESULTS.md were read out of the Kaggle
notebook's own stored cell outputs. That is the run's self-report. This script is the
independent check -- it loads the checkpoint that was actually downloaded and scores
it on the same 257 held-out rows, on CPU.

It also computes the two things the Kaggle eval cell skipped:
  * per-axis minimal-pair accuracy -- the ungameable metric (baseline 0.609, 3/7 axes)
  * a confidence threshold swept on HELD-OUT data, with the coverage cost at each
    point, to replace the 0.72 that was never fitted to anything

The question spec is READ FROM THE CHECKPOINT (questions.json), not retyped here.
Retyping it is how train/inference drift starts -- and the shipped brain.py sends a
completely different question, which is the bug this whole exercise is about.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Which checkpoint to re-score. Pass a directory as argv[1] to check a different
# one -- there is more than one now, and silently verifying the wrong checkpoint
# would be worse than not verifying at all.
MODEL = (sys.argv[1] if len(sys.argv) > 1
         else os.path.join(ROOT, "models", "laya-router-cat-v2"))
DATA = os.path.join(HERE, "dataset", "out")

if not os.path.isdir(MODEL):
    raise SystemExit(
        "no checkpoint at %s\n"
        "download it first:\n"
        "  ./venv/Scripts/kaggle.exe datasets download "
        "kushhhhhh16/laya-router-cat-v2 -p models/laya-router-cat-v2 --unzip"
        % MODEL)
print("verifying checkpoint: %s" % MODEL)


def macro_f1(gold, preds):
    f1s = []
    for c in sorted(set(gold)):
        tp = sum(1 for g, p in zip(gold, preds) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, preds) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, preds) if g == c and p != c)
        pr = tp / float(tp + fp) if tp + fp else 0.0
        rc = tp / float(tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1s) / len(f1s)


def main():
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    if not os.path.isdir(MODEL):
        say("no checkpoint at %s" % MODEL)
        return 1

    questions = json.load(io.open(os.path.join(MODEL, "questions.json"),
                                  encoding="utf-8"))
    say("question spec read from the checkpoint:")
    say("   instructions: %r" % questions["label"]["instructions"])
    say("   criteria    : %s" % questions["label"]["criteria"])
    say("")

    report = json.load(io.open(os.path.join(MODEL, "train_report.json"),
                               encoding="utf-8"))
    say("checkpoint's own train_report: eval_source=%s is_held_out=%s"
        % (report.get("eval_source"), report.get("is_held_out")))
    say("   (is_held_out=False is why an independent check was needed)")
    say("")

    import laya
    t0 = time.time()
    router = laya.load(MODEL, device="cpu")
    say("loaded in %.0fs on cpu" % (time.time() - t0))

    rows = list(csv.DictReader(io.open(os.path.join(DATA, "cat_bench.csv"),
                                       encoding="utf-8-sig")))
    meta = {m["text"]: m for m in csv.DictReader(
        io.open(os.path.join(DATA, "meta_bench.csv"), encoding="utf-8-sig"))}
    say("scoring %d held-out rows..." % len(rows))

    detail = []
    t0 = time.time()
    for n, r in enumerate(rows, 1):
        a = router.predict(r["text"], questions)["answers"]["label"]
        m = meta.get(r["text"], {})
        detail.append({
            "gold": r["label"], "pred": a["choice"],
            "conf": float(a.get("confidence", 1.0)),
            "test_type": m.get("test_type", "?"), "axis": m.get("axis", ""),
            "tool": m.get("tool", ""), "text": r["text"],
            "correct": r["label"] == a["choice"],
        })
        if n % 50 == 0:
            print("   %d/%d  (%.1fs elapsed)" % (n, len(rows), time.time() - t0))
    say("   scored in %.0fs" % (time.time() - t0))
    say("")

    gold = [d["gold"] for d in detail]
    preds = [d["pred"] for d in detail]
    acc = sum(d["correct"] for d in detail) / float(len(detail))
    mf1 = macro_f1(gold, preds)

    say("=" * 66)
    say("                     local        kaggle self-report    baseline")
    say("accuracy             %.3f        0.946                 0.506" % acc)
    say("macro-F1             %.3f        0.943                 0.380" % mf1)
    gate = sum(1 for d in detail if d["conf"] >= 0.72)
    say("cleared 0.72         %d/%d      242/257               0/257"
        % (gate, len(detail)))
    say("mean confidence      %.3f        0.842                 -"
        % (sum(d["conf"] for d in detail) / len(detail)))
    say("=" * 66)
    say("")

    say("per-class recall:")
    by = collections.defaultdict(list)
    for d in detail:
        by[d["gold"]].append(d["correct"])
    for c in sorted(by):
        say("   %-14s %2d/%2d = %.2f"
            % (c, sum(by[c]), len(by[c]), sum(by[c]) / float(len(by[c]))))
    say("")

    say("by CheckList type:")
    bt = collections.defaultdict(list)
    for d in detail:
        bt[d["test_type"]].append(d["correct"])
    for t in sorted(bt):
        say("   %-9s %3d/%3d = %.2f"
            % (t, sum(bt[t]), len(bt[t]), sum(bt[t]) / float(len(bt[t]))))
    say("")

    # Per-axis minimal pairs. Grouping replicated from eval_baseline.py:159-166.
    say("per-axis minimal-pair accuracy   (baseline 0.609 pooled, 3/7 axes full):")
    axis_hits = collections.defaultdict(list)
    for d in detail:
        if d["axis"]:
            axis_hits[d["axis"]].append(d["correct"])
    full = 0
    for ax in sorted(axis_hits):
        v = axis_hits[ax]
        tag = "   FULLY CORRECT" if sum(v) == len(v) else ""
        full += 1 if sum(v) == len(v) else 0
        say("   %-24s %2d/%2d = %.3f%s" % (ax, sum(v), len(v),
                                           sum(v) / float(len(v)), tag))
    pooled = [ok for v in axis_hits.values() for ok in v]
    say("   %-24s %2d/%2d = %.3f   <- baseline 0.609"
        % ("POOLED", sum(pooled), len(pooled), sum(pooled) / float(len(pooled))))
    say("   axes fully correct: %d/%d        <- baseline 3/7"
        % (full, len(axis_hits)))
    say("")

    say("threshold sweep on these 257 held-out rows:")
    say("   thresh  coverage       accepted-acc  err")
    cand = None
    for i in range(0, 100, 5):
        t = i / 100.0
        acc_rows = [d for d in detail if d["conf"] >= t]
        if not acc_rows:
            continue
        cov = len(acc_rows) / float(len(detail))
        a = sum(d["correct"] for d in acc_rows) / float(len(acc_rows))
        say("   %.2f    %.3f (%3d)   %.3f        %.3f"
            % (t, cov, len(acc_rows), a, 1 - a))
    for i in range(0, 100):
        t = i / 100.0
        acc_rows = [d for d in detail if d["conf"] >= t]
        if not acc_rows:
            continue
        cov = len(acc_rows) / float(len(detail))
        a = sum(d["correct"] for d in acc_rows) / float(len(acc_rows))
        if 1 - a <= 0.10 and cov >= 0.5 and cand is None:
            cand = (t, cov, a)
    if cand:
        say("   lowest threshold with <=10%% error at >=50%% coverage: %.2f"
            % cand[0])
        say("      coverage %.3f, accepted accuracy %.3f" % (cand[1], cand[2]))
    else:
        say("   nothing reaches <=10%% error at >=50%% coverage")
    say("   laya's own in-sample fit: 0.313   |   shipped brain.py value: 0.72")
    say("")

    errs = [d for d in detail if not d["correct"]]
    say("every error (%d of %d):" % (len(errs), len(detail)))
    for d in sorted(errs, key=lambda x: (x["test_type"], x["gold"])):
        say("   [%-8s] gold=%-13s pred=%-13s conf=%.2f tool=%-20s %r"
            % (d["test_type"], d["gold"], d["pred"], d["conf"], d["tool"],
               d["text"][:66]))

    with io.open(os.path.join(HERE, "verify_local.txt"), "w",
                 encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    with io.open(os.path.join(HERE, "verify_local.json"), "w",
                 encoding="utf-8") as fh:
        json.dump({
            "accuracy": round(acc, 4), "macro_f1": round(mf1, 4),
            "cleared_072": gate, "n": len(detail),
            "per_class_recall": {c: round(sum(v) / float(len(v)), 4)
                                 for c, v in sorted(by.items())},
            "by_test_type": {t: round(sum(v) / float(len(v)), 4)
                             for t, v in sorted(bt.items())},
            "per_axis": {a: round(sum(v) / float(len(v)), 4)
                         for a, v in sorted(axis_hits.items())},
            "per_axis_pooled": round(sum(pooled) / float(len(pooled)), 4),
            "axes_fully_correct": full, "axes_total": len(axis_hits),
            "threshold_candidate": cand[0] if cand else None,
            "errors": [{k: d[k] for k in
                        ("gold", "pred", "conf", "test_type", "tool", "text")}
                       for d in errs],
        }, fh, indent=1, ensure_ascii=False)
    say("")
    say("wrote research/verify_local.txt and research/verify_local.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
