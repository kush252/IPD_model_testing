# -*- coding: utf-8 -*-
"""Does the 0.35 gate protect against tasks the agent cannot do at all?

The bench is saturated at 2 errors in 408 rows, so it can no longer tell a good
checkpoint from a better one. research/external/out/review_desktop.csv is the
other instrument, and it turns out to measure something more useful than the
"unfamiliar phrasing" test it was filed under: 421 of its 488 rows were
pre-judged `out_of_scope` by rule -- spreadsheet editing, VLC control, VS Code
automation, browser settings -- tasks NO tool in the registry can express.

That is the exact blind spot recorded twice above: the router has five classes
and no `out_of_scope` class, so it must answer one of the five for any input.
The question this probe answers is whether the newly-fitted 0.35 gate happens to
catch those rows anyway, because confidence collapses on out-of-distribution
input, or whether the router assigns them high confidence and the agent will
confidently attempt the impossible.

The answer matters more than another point of bench accuracy. A 0.995 router
that confidently routes "merge these PDFs and upload to Google Drive" to
`file_explorer` will make the agent act on something it cannot finish.

WHAT THIS IS AND IS NOT
  - It IS a measure of confidence on known-unanswerable input. The
    `out_of_scope` judgement is the dataset builder's rule, not a model output,
    so no human labelling is needed for THIS question.
  - It is NOT an accuracy measurement. `correct_tool` is empty for all 488 rows;
    nobody has reviewed them. For the 67 in-scope rows this probe reports what
    the router said and nothing more -- those still need a human.
  - These instructions come from third-party corpora (OSWorld, WAA). They are
    read as text and fed to a local model. Nothing in them is executed.

Usage
    ./venv/Scripts/python.exe -I research/probe_out_of_scope.py \
        research/external/out/review_desktop.csv
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "external", "out", "review_desktop.csv")
    if not os.path.exists(path):
        print("not found: %s" % path)
        return 1

    from src.agent.router import brain

    print("checkpoint : %s" % brain.ROUTER_CHECKPOINT)
    print("finetuned  : %s" % brain.FINETUNED)
    print("gate       : %.2f" % brain.CONFIDENCE_THRESHOLD)
    if not brain.FINETUNED:
        print("\nthe fine-tuned checkpoint did not load -- this probe would be "
              "measuring the stock router. Stopping.")
        return 1

    rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
    print("rows       : %d\n" % len(rows))

    # Deduplicate: dup_exact marks repeats, and counting the same sentence twice
    # would weight it twice in the confidence distribution for no reason.
    seen, uniq = set(), []
    for r in rows:
        t = (r.get("instruction") or "").strip()
        if not t or t in seen:
            continue
        seen.add(t)
        uniq.append(r)
    print("unique instructions: %d (dropped %d repeats)"
          % (len(uniq), len(rows) - len(uniq)))

    out = []
    for i, r in enumerate(uniq):
        text = r["instruction"].strip()
        # No history: these are opening instructions, so render_state(goal, [])
        # is the right shape and matches how the agent sees a first step.
        cat, conf = brain.peek_category(text, [])
        out.append({
            "instruction": text,
            "category": cat, "conf": conf,
            "scope": "out_of_scope" if r.get("suggested_tool") == "out_of_scope"
                     else "in_scope",
            "rule_category": r.get("suggested_category", ""),
            "rule_confidence": r.get("confidence", ""),
            "corpus": r.get("corpus", ""), "app": r.get("app", ""),
        })
        if (i + 1) % 50 == 0:
            print("   %d/%d..." % (i + 1, len(uniq)))
            sys.stdout.flush()

    oos = [d for d in out if d["scope"] == "out_of_scope"]
    ins = [d for d in out if d["scope"] == "in_scope"]
    gate = brain.CONFIDENCE_THRESHOLD

    def stats(ds):
        if not ds:
            return None
        cs = sorted(d["conf"] for d in ds)
        return {
            "n": len(ds),
            "mean_conf": round(sum(cs) / len(cs), 4),
            "median_conf": round(cs[len(cs) // 2], 4),
            "p10": round(cs[len(cs) // 10], 4),
            "p90": round(cs[(9 * len(cs)) // 10], 4),
            "above_gate": sum(1 for c in cs if c >= gate),
            "above_gate_frac": round(sum(1 for c in cs if c >= gate) / len(cs), 4),
            "above_0.9": sum(1 for c in cs if c >= 0.9),
        }

    s_oos, s_in = stats(oos), stats(ins)

    print("\n" + "=" * 74)
    print(" confidence on input the agent CANNOT act on")
    print("=" * 74)
    for nm, s in (("out_of_scope (by rule)", s_oos), ("in_scope candidates", s_in)):
        if not s:
            print("   %-24s none" % nm)
            continue
        print("   %-24s n=%-4d mean %.3f  median %.3f  p10 %.3f  p90 %.3f"
              % (nm, s["n"], s["mean_conf"], s["median_conf"], s["p10"], s["p90"]))
        print("   %-24s above the %.2f gate: %d/%d = %.1f%%   above 0.90: %d"
              % ("", gate, s["above_gate"], s["n"], 100 * s["above_gate_frac"],
                 s["above_0.9"]))

    if s_oos:
        print("\n   VERDICT")
        if s_oos["above_gate_frac"] > 0.5:
            print("   The gate does NOT protect against out-of-scope input: %.0f%% of"
                  % (100 * s_oos["above_gate_frac"]))
            print("   known-unanswerable instructions clear %.2f, and %d of them clear"
                  % (gate, s_oos["above_0.9"]))
            print("   0.90. Confidence measures 'which of my five classes', not")
            print("   'can I do this at all' -- as it must, with no out_of_scope")
            print("   class in the label set. The 0.35 gate is calibrated for")
            print("   in-distribution errors and should not be described as a")
            print("   safety mechanism.")
        else:
            print("   Confidence does collapse on out-of-scope input: only %.0f%%"
                  % (100 * s_oos["above_gate_frac"]))
            print("   clear the gate. That is worth knowing but is a lucky")
            print("   by-product of OOD behaviour, not a designed refusal.")

    print("\n   where out-of-scope input gets routed:")
    cc = collections.Counter(d["category"] for d in oos)
    for c, k in cc.most_common():
        hi = sum(1 for d in oos if d["category"] == c and d["conf"] >= 0.9)
        print("      %-15s %4d   (%d of them at conf >= 0.90)" % (c, k, hi))

    print("\n   the 10 most confident out-of-scope routings:")
    for d in sorted(oos, key=lambda d: -d["conf"])[:10]:
        print("      %.3f -> %-14s %r"
              % (d["conf"], d["category"], d["instruction"][:76]))

    print("\n   the in-scope rows, for a human to check (no gold labels exist):")
    for d in sorted(ins, key=lambda d: -d["conf"])[:15]:
        agree = "agrees" if d["category"] == d["rule_category"] else \
            "DIFFERS from rule (%s)" % (d["rule_category"] or "?")
        print("      %.3f -> %-14s %-26s %r"
              % (d["conf"], d["category"], agree, d["instruction"][:52]))

    report = {
        "checkpoint": brain.ROUTER_CHECKPOINT,
        "gate": gate,
        "source": path,
        "n_rows": len(rows), "n_unique": len(uniq),
        "out_of_scope": s_oos, "in_scope": s_in,
        "oos_category_distribution": dict(cc),
        "caveat": "out_of_scope is the dataset builder's rule, not a gold label. "
                  "correct_tool is empty for all 488 rows; the in_scope rows "
                  "still need human review and no accuracy is claimed for them.",
    }
    with io.open(os.path.join(HERE, "out_of_scope_report.json"), "w",
                 encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=1))
    with io.open(os.path.join(HERE, "out_of_scope_preds.csv"), "w",
                 newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "category", "conf", "rule_category", "corpus",
                    "app", "instruction"])
        for d in sorted(out, key=lambda d: (d["scope"], -d["conf"])):
            w.writerow([d["scope"], d["category"], round(d["conf"], 4),
                        d["rule_category"], d["corpus"], d["app"],
                        d["instruction"]])
    print("\nwrote research/out_of_scope_report.json and out_of_scope_preds.csv")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
