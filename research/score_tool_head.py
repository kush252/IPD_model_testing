"""Score a Laya tool head over the full tool bench and fit the fast-path gate.

WHY THIS EXISTS
---------------
FAST_PATH_CONFIDENCE was 0.90, a number with no data behind it. The only
fitted gate in the repo (research/gate_fit.json) is the CATEGORY head's, on
408 rows with 2 errors, and it says so itself: "fitted on 2 errors; a default,
not a calibrated value".

research/probe_head_vs_planner.py then showed the gate is answering the wrong
question. A gate does not choose between "act" and "be safe"; it chooses
between the head and the PLANNER, and on 70 paired rows the planner scored
0.543 against the head's 0.957. So deferring costs accuracy as well as ~28 s.

This script supplies the head side of that trade at full bench resolution --
every row's confidence and whether it was right -- so the threshold can be
fitted against a measured planner rate instead of a guess.

Usage:
  python research/score_tool_head.py models/laya-router-tool-v1 \
      research/dataset/out/tool_bench.csv
"""
import csv, io, json, os, sys, time
from collections import defaultdict

# Reversibility classes. This is the axis the gate SHOULD use: a wrong
# open_url costs a tab, a wrong delete_item costs a file, and a wrong
# press_hotkey costs whatever the focused window does with it.
IRREVERSIBLE = {"send_email", "delete_item", "move_file", "rename_file",
                "organize_files", "create_event"}
INJECTION = {"type_text", "press_key", "press_hotkey", "click",
             "double_click", "right_click", "move_mouse"}


def consequence(tool):
    if tool in IRREVERSIBLE:
        return "irreversible"
    if tool in INJECTION:
        return "injection"
    return "reversible"


def main():
    ckpt, bench = sys.argv[1], sys.argv[2]
    planner_acc = float(os.environ.get("PLANNER_ACC", "0.543"))
    planner_secs = float(os.environ.get("PLANNER_SECS", "28.85"))
    head_secs = float(os.environ.get("HEAD_SECS", "0.4"))

    rows = list(csv.DictReader(io.open(bench, encoding="utf-8")))
    print("bench rows: %d" % len(rows))

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import laya

    # The question spec must be rebuilt in TRAINING-CSV ORDER of first
    # appearance. The order is part of the model: shuffle it and every
    # prediction shifts.
    train = bench.replace("_bench.csv", "_train.csv")
    seen, criteria = set(), []
    for r in csv.DictReader(io.open(train, encoding="utf-8")):
        lab = r["label"]
        if lab not in seen:
            seen.add(lab)
            criteria.append(lab)
    print("label order from %s: %d classes" % (os.path.basename(train),
                                               len(criteria)))
    spec = {"label": {"type": "choice",
                      "instructions": "Classify the input into the correct "
                                      "category.",
                      "criteria": criteria}}

    router = laya.load(ckpt, device="cpu")
    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        ans = router.predict(r["text"], spec)["answers"]["label"]
        out.append({"gold": r["label"], "pred": ans["choice"],
                    "ok": ans["choice"] == r["label"],
                    "conf": round(float(ans.get("confidence", 0.0)), 4)})
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print("  %d/%d  %.1fs  %.3f s/row" % (i + 1, len(rows), el,
                                                  el / (i + 1)))
    el = time.time() - t0
    n = len(out)
    acc = sum(o["ok"] for o in out) / float(n)
    print()
    print("head accuracy %.4f over %d rows   %.3f s/row measured"
          % (acc, n, el / n))
    print()

    print("COMPOSITE: conf >= T -> head, else planner (acc %.3f, %.1f s)"
          % (planner_acc, planner_secs))
    print("Accuracy is not monotone in T: deferring can lose a right answer.")
    print()
    print("    T      acc    defer%%   s/step")
    print("  " + "-" * 38)
    best = None
    for T in [0.0, .3, .5, .6, .7, .8, .85, .9, .95, .97, .98, .99, 1.01]:
        ok = s = d = 0.0
        for o in out:
            if o["conf"] >= T:
                ok += o["ok"]; s += head_secs
            else:
                ok += planner_acc; s += planner_secs; d += 1
        a = ok / n
        if best is None or a > best[1] + 1e-12:
            best = (T, a, d / n, s / n)
        print("  %5.3f  %.4f  %5.1f%%  %7.2f" % (T, a, 100.0 * d / n, s / n))
    print()
    print("ACCURACY-OPTIMAL T = %.3f (acc %.4f, defer %.1f%%, %.2f s/step)"
          % (best[0], best[1], 100.0 * best[2], best[3]))
    print()

    # Can a confidence gate pay off at all? It must sit above every row the
    # head gets wrong that the planner would get right, and below every row
    # the head gets right that the planner would get wrong. Those two sets
    # have to separate.
    wrong = [o for o in out if not o["ok"]]
    print("head errors: %d" % len(wrong))
    if wrong:
        cs = sorted(o["conf"] for o in wrong)
        print("  error confidences: min %.4f  median %.4f  max %.4f"
              % (cs[0], cs[len(cs) // 2], cs[-1]))
        print("  a gate catching ALL of them sits at %.4f, which also rejects"
              % cs[-1])
        rej = sum(1 for o in out if o["ok"] and o["conf"] <= cs[-1])
        print("  %d CORRECT rows (%.1f%%) -- those go to a %.3f-accurate"
              % (rej, 100.0 * rej / n, planner_acc))
        print("  planner, so the gate hands back about %.1f of the %d errors"
              % (rej * (1.0 - planner_acc), len(wrong)))
        print("  it prevented. It is not a safety mechanism.")
    print()

    print("BY CONSEQUENCE CLASS -- the axis that is defensible:")
    agg = defaultdict(lambda: [0, 0])
    for o in out:
        a = agg[consequence(o["gold"])]
        a[0] += 1
        a[1] += o["ok"]
    for k in ("irreversible", "injection", "reversible"):
        tot, ok = agg[k]
        if tot:
            print("  %-13s %4d rows  acc %.4f  (%d wrong)"
                  % (k, tot, ok / float(tot), tot - ok))
        else:
            print("  %-13s    0 rows" % k)
    print()
    print("  A wrong action in 'reversible' costs a tab or a stray window.")
    print("  In 'irreversible' it costs a file or sends mail. In 'injection'")
    print("  the cost is unbounded -- it depends on the focused window, not")
    print("  on the tool. Gating those two classes bounds the damage in a way")
    print("  no confidence number can, and it costs the planner's latency")
    print("  only on the %.1f%% of steps that are in them."
          % (100.0 * (agg["irreversible"][0] + agg["injection"][0]) / n))

    rep = {"checkpoint": ckpt, "bench": bench, "n": n,
           "head_accuracy": round(acc, 4), "head_s_per_row": round(el / n, 4),
           "planner_acc_assumed": planner_acc,
           "planner_secs_assumed": planner_secs,
           "accuracy_optimal_T": best[0],
           "by_consequence": {k: {"n": v[0], "acc": round(v[1] / float(v[0]), 4)}
                              for k, v in agg.items() if v[0]},
           "rows": out}
    dest = "research/tool_head_bench_scored.json"
    io.open(dest, "w", encoding="utf-8", newline=chr(10)).write(
        json.dumps(rep, indent=1))
    print()
    print("wrote %s" % dest)


if __name__ == "__main__":
    main()
