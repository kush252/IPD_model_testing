# -*- coding: utf-8 -*-
"""Measure what the SHIPPED router actually does on the held-out bench split.

Why this script exists
----------------------
Every claim about improving Laya needs a number it is improving ON, and the figure
quoted so far (2 of 9) was indicative, not measured. This measures it on
out/cat_bench.csv -- 257 rows the fine-tune will never see -- and slices the result
by CheckList test type so the numbers are interpretable rather than one average.

Three arms, because the comparison that matters is not just zero-shot vs fine-tuned:

  as_shipped   zero-shot Laya, request only, with brain.py's own CATEGORY_CRITERIA.
               That dict has FOUR keys -- research, browser, application,
               interaction. `file_explorer` is absent, and src/agent/graph.py's
               `categorize` edge likewise has no file_explorer_node. So every
               file_explorer row in bench is unroutable by construction, not by
               mistake of the model. This arm measures the system as it stands.

  request      zero-shot Laya, request only, with the label space REPAIRED to all
               five registry categories. This is the fair zero-shot baseline: the
               model is at least able to name the right answer.

  state        zero-shot Laya, full rendered state (GOAL + DONE + NEXT), same five
               categories. Isolates what the state-conditioned formulation is worth
               BEFORE any fine-tuning, so the fine-tune's contribution can be
               separated from the task reformulation's.

It also records how often Laya's own confidence clears CONFIDENCE_THRESHOLD (0.72),
because a fast path that never fires contributes nothing however good its weights:
below that gate brain.py discards Laya's answer and asks the SLM instead.

Usage
-----
    python research/dataset/eval_baseline.py --arms as_shipped request state
    python research/dataset/eval_baseline.py --limit 40      # quick smoke run
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")

#: brain.py omits this one; supplied here so the fair arms have a reachable label.
#: Wording follows the style of the existing criteria (explicit + examples).
FILE_EXPLORER_CRITERIA = (
    "Requests to inspect or change files and folders on this computer's disk - "
    "listing what is inside a directory, finding a file, reading a file's size or "
    "date, creating a folder, moving, copying, renaming or deleting a file, "
    "organising a messy folder into subfolders, or opening a folder in File "
    "Explorer. Examples: 'what is inside D:\\\\Kush\\\\notes', 'find report.pdf on "
    "the d drive', 'tidy up my downloads', 'move budget.xlsx into the archive "
    "folder', 'how big is slides.pptx', 'open the folder D:\\\\Kush\\\\notes'. "
    "This is about the local filesystem, NOT about email, NOT about the calendar, "
    "and NOT about searching the web."
)


def load_shipped_criteria():
    """Read CATEGORY_CRITERIA out of brain.py without importing it.

    Importing brain.py constructs a Router(preload=True) as a side effect and pulls
    in the Ollama fallback; parsing the literal keeps this function cheap and makes
    the 'four keys' claim verifiable rather than asserted.
    """
    path = os.path.join(REPO, "src", "agent", "router", "brain.py")
    tree = ast.parse(io.open(path, encoding="utf-8").read())
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "CATEGORY_CRITERIA"):
            return ast.literal_eval(node.value), path
    raise SystemExit("CATEGORY_CRITERIA not found in %s" % path)


def goal_only(state_text):
    """The GOAL line alone -- what categorize_with_laya receives today."""
    for line in state_text.splitlines():
        if line.startswith("GOAL:"):
            return line[len("GOAL:"):].strip()
    return state_text.strip()


def read_split(split, limit=None):
    cat = os.path.join(OUT, "cat_%s.csv" % split)
    meta = os.path.join(OUT, "meta_%s.csv" % split)
    if not os.path.exists(cat):
        raise SystemExit("%s missing -- run build_dataset.py first" % cat)
    by_text = {}
    if os.path.exists(meta):
        for m in csv.DictReader(io.open(meta, encoding="utf-8-sig")):
            by_text[m["text"]] = m
    rows = []
    for r in csv.DictReader(io.open(cat, encoding="utf-8-sig")):
        m = by_text.get(r["text"], {})
        rows.append({"text": r["text"], "gold": r["label"],
                     "test_type": m.get("test_type", "?"),
                     "axis": m.get("axis", ""), "tool": m.get("tool", "")})
        if limit and len(rows) >= limit:
            break
    return rows


def macro_f1(pairs, labels):
    """Unweighted mean per-class F1. Required here, not optional: the majority
    class is ~28% of bench, so accuracy alone rewards ignoring small classes."""
    f1s = []
    for c in labels:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        prec = tp / float(tp + fp) if tp + fp else 0.0
        rec = tp / float(tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / float(len(f1s)) if f1s else 0.0


def run_arm(router, rows, criteria, use_state, threshold, log_every=25):
    questions = {"category": {
        "type": "choice",
        "instructions": ("You are routing a user request to the correct system. "
                         "Choose the single best category for this request."),
        "criteria": criteria,
    }}
    preds, confs, errors = [], [], 0
    t0 = time.time()
    for i, r in enumerate(rows):
        text = r["text"] if use_state else goal_only(r["text"])
        try:
            res = router.predict(text, questions)
            ans = res["answers"]["category"]
            preds.append(ans["choice"])
            confs.append(float(ans.get("confidence", 1.0)))
        except Exception as ex:                       # noqa: BLE001
            errors += 1
            preds.append("<error>")
            confs.append(0.0)
            if errors <= 3:
                print("   predict failed on row %d: %s" % (i, ex))
        if log_every and (i + 1) % log_every == 0:
            el = time.time() - t0
            print("   %d/%d  %.1fs  (%.2f s/row)"
                  % (i + 1, len(rows), el, el / (i + 1)))
    # Pair accuracy on the minimal pairs -- BOTH sides of a pair must be right.
    # This is the metric that cannot be gamed by collapsing onto one class, and it
    # is needed here: the raw DIR slice looked strong (0.72) only because 67% of
    # bench DIR rows are file_explorer or application, the two classes this model
    # over-predicts. Compare BFCL, where never calling anything tops the
    # irrelevance column at 100% while ranking 105th overall.
    pair_of = {}
    for r, p_ in zip(rows, preds):
        if r.get("axis"):
            pair_of.setdefault((r["axis"], r["gold"]), []).append(r["gold"] == p_)
    axis_hits = {}
    for (axis, _), oks in pair_of.items():
        axis_hits.setdefault(axis, []).extend(oks)
    pair_acc = {a: round(sum(v) / float(len(v)), 4) for a, v in sorted(axis_hits.items())}
    both_sides = {}
    for a, v in sorted(axis_hits.items()):
        both_sides[a] = {"rows": len(v), "all_correct": all(v)}

    reachable = set(criteria)
    pairs = list(zip([r["gold"] for r in rows], preds))
    acc = sum(1 for g, p in pairs if g == p) / float(len(pairs)) if pairs else 0.0
    fired = sum(1 for c in confs if c >= threshold)

    by_type = defaultdict(list)
    for r, p in zip(rows, preds):
        by_type[r["test_type"]].append((r["gold"], p))
    by_cat = defaultdict(list)
    for r, p in zip(rows, preds):
        by_cat[r["gold"]].append((r["gold"], p))

    return {
        "rows": len(rows),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1(pairs, sorted({g for g, _ in pairs})), 4),
        "unreachable_gold_rows": sum(1 for r in rows if r["gold"] not in reachable),
        "labels_offered": sorted(reachable),
        "confidence": {
            "mean": round(sum(confs) / len(confs), 4) if confs else 0.0,
            "min": round(min(confs), 4) if confs else 0.0,
            "max": round(max(confs), 4) if confs else 0.0,
            "threshold": threshold,
            "rows_clearing_threshold": fired,
            "fast_path_firing_rate": round(fired / float(len(confs)), 4) if confs else 0.0,
        },
        "accuracy_by_test_type": {
            k: {"n": len(v),
                "acc": round(sum(1 for g, p in v if g == p) / float(len(v)), 4)}
            for k, v in sorted(by_type.items())},
        "precision_by_predicted_category": {
            k: {"predicted_n": sum(1 for p_ in preds if p_ == k),
                "precision": round(
                    sum(1 for g, p_ in pairs if p_ == k and g == k)
                    / float(max(1, sum(1 for p_ in preds if p_ == k))), 4)}
            for k in sorted(set(preds))},
        "recall_by_gold_category": {
            k: {"n": len(v),
                "recall": round(sum(1 for g, p in v if g == p) / float(len(v)), 4)}
            for k, v in sorted(by_cat.items())},
        "prediction_distribution": dict(Counter(preds).most_common()),
        "errors": errors,
        "seconds": round(time.time() - t0, 1),
        "minimal_pair_accuracy_by_axis": pair_acc,
        "minimal_pair_axes_fully_correct": both_sides,
        "predictions": [
            {"gold": r["gold"], "pred": p_, "conf": round(c, 4),
             "test_type": r["test_type"], "axis": r["axis"], "tool": r["tool"],
             "text": r["text"]}
            for r, p_, c in zip(rows, preds, confs)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="bench", choices=("bench", "eval", "train"))
    ap.add_argument("--arms", nargs="+", default=["as_shipped", "request", "state"],
                    choices=("as_shipped", "request", "state"))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N rows (smoke test)")
    ap.add_argument("--out", default=os.path.join(OUT, "baseline.json"))
    args = ap.parse_args()

    shipped, brain_path = load_shipped_criteria()
    repaired = dict(shipped)
    repaired["file_explorer"] = FILE_EXPLORER_CRITERIA

    rows = read_split(args.split, args.limit)
    print("bench rows: %d   test types: %s"
          % (len(rows), dict(Counter(r["test_type"] for r in rows).most_common())))
    print("shipped CATEGORY_CRITERIA (%s): %d keys -> %s"
          % (os.path.relpath(brain_path, REPO), len(shipped), sorted(shipped)))
    missing = sorted(set(r["gold"] for r in rows) - set(shipped))
    print("gold categories the shipped criteria cannot name: %s" % missing)
    print("")

    sys.path.insert(0, REPO)
    from laya import Router                                        # noqa: E402
    try:
        from src.agent import config                               # noqa: E402
        device = getattr(config, "LAYA_DEVICE", None)
    except Exception:                                              # noqa: BLE001
        device = None
    print("loading Laya (device=%s) ..." % device)
    router = Router(preload=True, device=device)
    print("loaded.\n")

    THRESHOLD = 0.72
    report = {"split": args.split, "rows": len(rows),
              "confidence_threshold": THRESHOLD, "arms": {}}
    specs = {
        "as_shipped": (shipped, False,
                       "request only, brain.py's 4-key criteria (file_explorer "
                       "unreachable)"),
        "request":    (repaired, False, "request only, all 5 categories offered"),
        "state":      (repaired, True, "full rendered state, all 5 categories"),
    }
    for arm in args.arms:
        criteria, use_state, desc = specs[arm]
        print("=" * 72)
        print("ARM %s -- %s" % (arm, desc))
        res = run_arm(router, rows, criteria, use_state, THRESHOLD)
        res["description"] = desc
        report["arms"][arm] = res
        print("   accuracy %.3f   macro-F1 %.3f   fast path fires %.1f%% of the time"
              % (res["accuracy"], res["macro_f1"],
                 100 * res["confidence"]["fast_path_firing_rate"]))
        print("")

    # per-row predictions go to CSV, not the JSON summary, so the summary stays
    # readable and a later question ("was that slice real?") needs no re-run
    for arm, a in report["arms"].items():
        pr = a.pop("predictions", [])
        if not pr:
            continue
        with open(os.path.join(OUT, "preds_%s_%s.csv" % (args.split, arm)), "w",
                  encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gold", "pred", "correct", "conf", "test_type", "axis",
                        "tool", "text"])
            for d in pr:
                w.writerow([d["gold"], d["pred"], int(d["gold"] == d["pred"]),
                            d["conf"], d["test_type"], d["axis"], d["tool"],
                            d["text"]])

    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False, sort_keys=True)
    print("wrote %s" % args.out)

    print("\n" + "=" * 72)
    print("%-12s %8s %9s %10s  %s" % ("arm", "acc", "macro-F1", "gate>=.72", "note"))
    for arm in args.arms:
        a = report["arms"][arm]
        print("%-12s %8.3f %9.3f %9.1f%%  %s"
              % (arm, a["accuracy"], a["macro_f1"],
                 100 * a["confidence"]["fast_path_firing_rate"],
                 "%d rows had an unnameable gold label"
                 % a["unreachable_gold_rows"] if a["unreachable_gold_rows"] else ""))
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.exit(main())
