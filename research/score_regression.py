# -*- coding: utf-8 -*-
"""Score a checkpoint on a FROZEN regression set, and on nothing else.

The set does not move, so a change in the number is a change in the model. That
is the entire point, and it is the one claim the generated bench cannot make
across builds -- see research/build_regression_set.py for the four times a
regenerated bench changed what a named slice contained.

What this does NOT show: general ability. A frozen set is a fixed target and
later training data can absorb it. Read a pass here as "the specific known
failure is gone" and nothing more. The generated bench remains the measure of
whether the model is good; this is the measure of whether it still has a
particular bug.

Usage
    ./venv/Scripts/python.exe research/score_regression.py \
        --ckpt models/laya-router-cat-v3 \
        --set research/regression/v3_errors_504.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", dest="rset",
                    default=os.path.join(HERE, "regression",
                                         "v3_errors_504.csv"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train", default="research/dataset/out/cat_train.csv",
                    help="checked for leakage; pass empty to skip")
    args = ap.parse_args()

    ckpt = args.ckpt if os.path.isabs(args.ckpt) \
        else os.path.join(REPO, args.ckpt)
    rows = list(csv.DictReader(io.open(args.rset, encoding="utf-8-sig")))
    if not rows:
        print("empty regression set: %s" % args.rset)
        return 1

    import json

    import laya

    qpath = os.path.join(ckpt, "questions.json")
    if not os.path.exists(qpath):
        print("no questions.json in %s -- that file IS the label order, and\n"
              "without it the class indices are a guess" % ckpt)
        return 1
    spec = json.load(io.open(qpath, encoding="utf-8"))
    qid = sorted(spec)[0]
    labels = spec[qid]["criteria"]
    print("checkpoint : %s" % ckpt)
    print("labels     : %s" % labels)
    print("set        : %s  (%d rows)" % (args.rset, len(rows)))

    # ── leakage check ───────────────────────────────────────────────────────
    # A frozen set is a fixed target. If later training data contains these
    # rows verbatim, a pass measures memorisation and nothing else, and the
    # whole instrument is void. So this is checked every time rather than once.
    tp = args.train if os.path.isabs(args.train)         else os.path.join(REPO, args.train)
    if args.train and os.path.exists(tp):
        import difflib
        tr = [r["text"] for r in csv.DictReader(
            io.open(tp, encoding="utf-8-sig"))]
        trs = set(tr)
        exact = sum(1 for r in rows if r["text"] in trs)
        worst, worst_pair = 0.0, None
        for r in rows:
            for t in tr:
                ratio = difflib.SequenceMatcher(None, r["text"], t).ratio()
                if ratio > worst:
                    worst, worst_pair = ratio, (r["text"], t)
        print("leakage    : %d exact match(es) in train, max similarity %.3f"
              % (exact, worst))
        if exact:
            print("  VOID: these rows are IN the training data.")
            print("  A score here measures memorisation. Rebuild the "
                  "frozen set from a checkpoint's errors on data it did "
                  "not train on.")
            return 1
        if worst > 0.97:
            print("  WARNING: a train row is %.3f similar to a frozen "
                  "row." % worst)
            print("  That is close enough that a pass may be recall "
                  "rather than generalisation. Inspect it before "
                  "believing the number.")
    else:
        print("leakage    : NOT CHECKED (no %s)" % args.train)

    router = laya.load(ckpt, device=args.device)

    ok = 0
    per_tool = collections.defaultdict(lambda: [0, 0])
    print()
    print(" %-14s %-14s %7s  %s" % ("gold", "pred", "conf", "result"))
    print(" " + "-" * 68)
    detail = []
    for r in rows:
        a = router.predict(r["text"], spec)["answers"][qid]
        pred = a["choice"]
        conf = float(a.get("confidence", 1.0))
        good = pred == r["label"]
        ok += good
        goal = r["text"].split("GOAL:", 1)[-1].split(chr(10))[0].strip()
        detail.append({"gold": r["label"], "pred": pred, "conf": conf,
                       "correct": good, "goal": goal})
        print(" %-14s %-14s %7.3f  %s" % (r["label"], pred, conf,
                                          "FIXED" if good else "still wrong"))
        if not good:
            print("      %s" % goal[:76])

    print()
    print("=" * 70)
    print(" %d/%d of the frozen failures are now correct (%.1f%%)"
          % (ok, len(rows), 100.0 * ok / len(rows)))
    print("=" * 70)

    bad = [d for d in detail if not d["correct"]]
    if bad:
        cw = [d["conf"] for d in bad]
        print(" remaining errors: %d, confidence %.3f-%.3f"
              % (len(bad), min(cw), max(cw)))
        print(" A gate can only help where the model is UNSURE. At %.3f the"
              % max(cw))
        print(" worst of these clears the 0.35 category gate, so it is acted")
        print(" on rather than deferred to the planner.")
    else:
        print(" every frozen failure is fixed. This says the specific bug is")
        print(" gone; it does not say the model generalised -- check the")
        print(" generated bench's tool_position slice for that.")

    out = os.path.join(HERE, "regression",
                       "scored_%s.json" % os.path.basename(ckpt))
    with io.open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({
            "checkpoint": os.path.basename(ckpt),
            "set": os.path.basename(args.rset),
            "n": len(rows), "fixed": ok,
            "rate": round(ok / float(len(rows)), 4),
            "remaining": [{"gold": d["gold"], "pred": d["pred"],
                           "conf": round(d["conf"], 4), "goal": d["goal"]}
                          for d in bad],
        }, indent=1))
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
