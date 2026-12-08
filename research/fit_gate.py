# -*- coding: utf-8 -*-
"""Fit the router's abstention threshold, and say when it is not worth fitting.

Both earlier attempts at this produced a degenerate answer and for opposite
reasons, which is worth stating because it is the whole reason this file asks
the question differently.

  v1 (untrained)  confidence carried no signal at all: mean 0.842 when right
                  against 0.783 when wrong, separation 0.059. Nothing to gate on.
  v2              0.976 accuracy, 10 errors, six of them at confidence
                  0.90-0.94. A gate cannot catch confidently-wrong rows, and the
                  sweep returned 0.00 because 0.00 already met the <=10% error
                  target. Degenerate: the target was too loose to bind.

v3 is different. Its two errors are at 0.087 and 0.212 against a mean of 0.945
when right -- separation 0.795. So the question is no longer "is there signal"
but "where to put the line", and the <=10% error target is useless because the
unguarded error rate is already 0.5%.

So this fits the gate the deployment actually wants: the LOWEST threshold that
rejects every error, and what that costs in coverage. It also reports the
leave-one-out form, because a threshold fitted on 2 errors is fitted on 2
points and will not generalise on the strength of this bench alone.

Usage
    ./venv/Scripts/python.exe research/fit_gate.py research/v3report/preds_bench_v4.csv
"""
from __future__ import annotations

import csv
import io
import json
import sys


def load(path):
    rows = []
    for r in csv.DictReader(io.open(path, encoding="utf-8-sig")):
        rows.append({"conf": float(r["conf"]), "ok": r["correct"] == "1",
                     "gold": r["gold"], "pred": r["pred"],
                     "text": r["text"], "test_type": r.get("test_type", "")})
    return rows


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "research/v3report/preds_bench_v4.csv"
    rows = load(path)
    errs = [r for r in rows if not r["ok"]]
    n = len(rows)

    print("source : %s" % path)
    print("rows   : %d, errors %d (unguarded error rate %.4f)"
          % (n, len(errs), len(errs) / n))
    if errs:
        ec = sorted(r["conf"] for r in errs)
        print("error confidences : %s" % [round(c, 4) for c in ec])
    rc = sorted(r["conf"] for r in rows if r["ok"])
    print("correct confidences: min %.4f  p1 %.4f  p5 %.4f  median %.4f"
          % (rc[0], rc[max(0, len(rc) // 100)], rc[max(0, len(rc) // 20)],
             rc[len(rc) // 2]))

    if not errs:
        print("\nno errors on this bench -- there is nothing to fit a gate against.")
        return 0

    # The lowest threshold that rejects every error.
    t_safe = max(r["conf"] for r in errs)
    acc_rows = [r for r in rows if r["conf"] > t_safe]
    print("\n=== gate that rejects every error on this bench ===")
    print("   threshold  > %.4f" % t_safe)
    print("   coverage     %d/%d = %.4f" % (len(acc_rows), n, len(acc_rows) / n))
    print("   accepted acc %.4f" % (sum(r["ok"] for r in acc_rows) / len(acc_rows)))
    print("   rejected     %d rows, of which %d were actually correct"
          % (n - len(acc_rows), sum(1 for r in rows
                                    if r["conf"] <= t_safe and r["ok"])))

    print("\n   the correct rows this gate would needlessly reject:")
    for r in sorted((x for x in rows if x["conf"] <= t_safe and x["ok"]),
                    key=lambda x: x["conf"]):
        print("      conf=%.4f gold=%-13s %r"
              % (r["conf"], r["gold"], r["text"].replace("\n", " | ")[:72]))

    # Leave-one-out: fit on all errors but one, then see whether the held-out
    # error would have been caught. With 2 errors this is 2 trials, which is why
    # the number below is a sanity check and not a generalisation estimate.
    print("\n=== leave-one-error-out ===")
    caught = 0
    for i, held in enumerate(errs):
        rest = [e for j, e in enumerate(errs) if j != i]
        t = max(r["conf"] for r in rest) if rest else 0.0
        hit = held["conf"] <= t
        caught += hit
        print("   held out conf=%.4f, gate fitted at %.4f -> %s"
              % (held["conf"], t, "CAUGHT" if hit else "MISSED"))
    print("   %d/%d held-out errors caught" % (caught, len(errs)))
    print("\n   %d errors is %d fitting points. A threshold chosen here is a"
          % (len(errs), len(errs)))
    print("   reasonable default, NOT a calibrated value. It needs the external")
    print("   review set (research/external/out/review_desktop.csv) to mean more.")

    # A sweep, for the record, in the range that actually matters.
    print("\n=== sweep (fine, in the range the errors live) ===")
    print("   thresh   coverage        accepted-acc   errors accepted")
    best = None
    for t in [i / 100.0 for i in range(0, 101, 5)]:
        a = [r for r in rows if r["conf"] >= t]
        if not a:
            continue
        ea = sum(1 for r in a if not r["ok"])
        acc = sum(r["ok"] for r in a) / len(a)
        if ea == 0 and best is None:
            best = t
        print("   %.2f     %.4f (%3d)   %.4f         %d"
              % (t, len(a) / n, len(a), acc, ea))

    out = {
        "source": path, "n": n, "errors": len(errs),
        "unguarded_error_rate": round(len(errs) / n, 6),
        "error_confidences": sorted(round(r["conf"], 4) for r in errs),
        "gate_rejecting_all_errors": round(t_safe, 4),
        "coverage_at_gate": round(len(acc_rows) / n, 4),
        "correct_rows_rejected": sum(1 for r in rows
                                     if r["conf"] <= t_safe and r["ok"]),
        "loo_caught": caught,
        "caveat": "fitted on %d errors; a default, not a calibrated value"
                  % len(errs),
    }
    with io.open("research/gate_fit.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, indent=1))
    print("\nwrote research/gate_fit.json")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
