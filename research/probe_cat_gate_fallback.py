"""Is the category head's 0.95 gate net-positive, or does it defer to something
worse -- the same mistake the fast path's gates made?

brain.py line ~349: below CONFIDENCE_THRESHOLD, categorisation falls back to
qwen2.5:1.5b via Ollama (slm_categorize), NOT to the planner. So the fast-path
finding does not transfer directly. But the structure of the question is
identical, and it reduces to arithmetic.

At 0.95 the gate was measured catching 7 of the frozen set's 10 errors at 11
deferrals, so 4 of the deferred rows were ones the head got RIGHT:

    net correct actions = 7*q - 4*(1-q) = 11q - 4

where q is qwen2.5:1.5b's accuracy on deferred rows. The gate pays off iff
q > 4/11 = 0.364. Random guessing over 5 categories is 0.20, so this is a real
question and not a foregone one.

This measures q directly on the rows the gate actually defers.

    ./venv/Scripts/python.exe research/probe_cat_gate_fallback.py
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BENCH = "research/dataset/out/cat_bench.csv"
THRESHOLD = 0.95


def main():
    from src.agent.router.brain import peek_category, CATEGORY_CRITERIA
    from src.agent.router.slm_fallback import slm_categorize

    rows = list(csv.DictReader(io.open(BENCH, encoding="utf-8")))
    print("category bench rows: %d" % len(rows))
    print("gate threshold: %.2f" % THRESHOLD)
    print()
    print("Pass 1: find the rows the gate actually defers.")

    deferred, head_right_overall = [], 0
    t0 = time.time()
    for i, r in enumerate(rows):
        pred, conf = peek_category(r["text"], None)
        ok = pred == r["label"]
        head_right_overall += ok
        if conf < THRESHOLD:
            deferred.append({"text": r["text"], "gold": r["label"],
                             "head": pred, "head_ok": ok,
                             "conf": round(float(conf), 4)})
        if (i + 1) % 150 == 0:
            print("   %d/%d  (%.0fs)" % (i + 1, len(rows), time.time() - t0))

    n = len(rows)
    print()
    print("head accuracy (ungated) : %.4f" % (head_right_overall / n))
    print("rows the gate defers    : %d (%.1f%%)"
          % (len(deferred), 100.0 * len(deferred) / n))
    if not deferred:
        print("Nothing is deferred at this threshold; the gate is inert.")
        return

    hr = sum(d["head_ok"] for d in deferred)
    print("  of those, head was RIGHT on %d and WRONG on %d"
          % (hr, len(deferred) - hr))
    print()
    print("  break-even q = %.4f" % (hr / float(len(deferred))))
    print("  (the gate pays off only if the fallback beats that on these rows)")
    print()
    print("Pass 2: ask qwen2.5:1.5b the same rows.")

    q_ok = 0
    t0 = time.time()
    for i, d in enumerate(deferred):
        try:
            got = slm_categorize(d["text"], CATEGORY_CRITERIA)
        except Exception as exc:
            got = "ERROR: %s" % exc
        d["slm"] = got
        d["slm_ok"] = (got == d["gold"])
        q_ok += d["slm_ok"]
        print("   %-13s gold %-14s head %-14s slm %-14s %s"
              % ("%.3f" % d["conf"], d["gold"], d["head"], str(got)[:14],
                 "slm ok" if d["slm_ok"] else ""))

    m = len(deferred)
    q = q_ok / float(m)
    print()
    print("qwen2.5:1.5b accuracy on deferred rows : %.4f (%d/%d)" % (q, q_ok, m))
    print("head accuracy on the same rows         : %.4f (%d/%d)"
          % (hr / float(m), hr, m))
    print("  %.1f s for %d calls (%.1f s each)"
          % (time.time() - t0, m, (time.time() - t0) / m))
    print()
    net = q_ok - hr
    print("NET CHANGE in correct categorisations from the gate: %+d" % net)
    if net > 0:
        print("  -> the gate PAYS OFF: the fallback is better on the rows the")
        print("     head is unsure about, which is what a gate is supposed to do.")
    elif net == 0:
        print("  -> the gate is a WASH on accuracy and costs an Ollama call.")
    else:
        print("  -> the gate is NET NEGATIVE, the same defect the fast path's")
        print("     confidence gate had: it defers to a worse decider. The")
        print("     threshold should come down.")

    rep = {"bench": BENCH, "threshold": THRESHOLD, "n": n,
           "head_accuracy_ungated": round(head_right_overall / n, 4),
           "n_deferred": m,
           "head_acc_on_deferred": round(hr / float(m), 4),
           "slm_acc_on_deferred": round(q, 4),
           "net_correct_change": net, "rows": deferred}
    io.open("research/cat_gate_fallback.json", "w", encoding="utf-8",
            newline=chr(10)).write(json.dumps(rep, indent=1))
    print()
    print("wrote research/cat_gate_fallback.json")


if __name__ == "__main__":
    main()
