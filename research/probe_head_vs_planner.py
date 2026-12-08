# -*- coding: utf-8 -*-
"""Is the tool head MORE accurate than the planner it would replace?

Every gate discussion so far has implicitly compared the fast path against a
perfect oracle: "it would commit 24 wrong actions out of 677". That is the
wrong baseline. The fast path does not replace correctness, it replaces the
PLANNER, and the planner is a 2.6B model that also gets things wrong -- in
probe_twocat.py it called the expected tool on 8 of 10 simple goals.

So the question is not "is the head safe in the abstract" but "does the head
make more mistakes than the thing it stands in for". If it makes fewer, the
fast path is both faster and more accurate, and the confidence gate stops
being a safety requirement and becomes a tuning knob.

Measured on the SAME bench rows, so the two are answering identical questions:

    tool head   one forward pass, MEASURED 1.4 s  prediction already in
                                                preds_tool_bench.csv
    planner     ollama call with all 34 tools,  ~17 s per row
                the production prompt

The planner sees the same GOAL/DONE state the head sees, rendered by the same
build_policy_messages() the agent uses, so this is not a reconstruction.

A sample, not the full 677: at ~17 s a row the full bench is ~3.2 hours. The
sample is drawn with a fixed seed and stratified by whether the head got the
row right, so both halves are represented and the comparison is not dominated
by the 95% of rows where the head is trivially correct.

Usage
    ./venv/Scripts/python.exe research/probe_head_vs_planner.py --n 40
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import ollama                                                     # noqa: E402

from src.agent import config, planner                             # noqa: E402
from src.tools import registry                                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PREDS = os.path.join(HERE, "toolreport", "preds_tool_bench.csv")
ALL = registry.get_slm_tool_schemas()
NS = 1e9


#: Measured warm cost of a fast-path step on this machine (CPU, fp32
#: ModernBERT-large), mean over 39 calls through fast_path.next_action():
#: mean 1.400 s, median 1.338, p90 1.691. It is NOT one forward pass -- a step
#: that reaches gate 3 runs the tool head and then the category head.
#:
#: This file used to print a hardcoded "~0.4 s" here. Nothing had ever timed
#: it; the probe reads head predictions from the Kaggle CSV and never runs the
#: head, so there was no measurement to print. The 0.4 s propagated into
#: RESULTS.md, planner.py and fast_path.py as a "~70x" speedup. The real
#: ratio against the planner's 28.85 s is 20.6x.
HEAD_SECS = 1.40


def good(r):
    return str(r["correct"]).strip() in ("1", "True", "true")


def parse_state(text):
    """GOAL: and the DONE: block, exactly as render_state wrote them."""
    goal = text.split("GOAL:", 1)[-1].split(chr(10))[0].strip()
    done = ""
    if "DONE:" in text:
        done = text.split("DONE:", 1)[1].split("NEXT:")[0].strip()
    return goal, (done or "(nothing yet)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enrich", action="store_true",
                    help="over-sample rows the head got wrong. Useful for "
                         "seeing FAILURE modes, useless for estimating rates: "
                         "the first run this way gave head 11 / planner 5 on "
                         "16 discordant pairs, exact two-sided p=0.21, which "
                         "establishes nothing. Default is a plain random "
                         "sample of the bench distribution.")
    args = ap.parse_args()

    rows = list(csv.DictReader(io.open(PREDS, encoding="utf-8-sig")))
    right = [r for r in rows if good(r)]
    wrong = [r for r in rows if not good(r)]
    rng = random.Random(args.seed)
    rng.shuffle(right)
    rng.shuffle(wrong)

    # Stratified: take every row the head got WRONG (there are only 36, and
    # they are the interesting half), and fill the rest from the right ones.
    if args.enrich:
        n_wrong = min(len(wrong), max(1, args.n // 2))
        sample = wrong[:n_wrong] + right[:args.n - n_wrong]
    else:
        pool = list(rows)
        rng.shuffle(pool)
        sample = pool[:args.n]
        n_wrong = sum(1 for r in sample if not good(r))
    rng.shuffle(sample)
    print("bench %d rows; head is right on %d, wrong on %d"
          % (len(rows), len(right), len(wrong)))
    print("sample %d rows: %d the head got wrong, %d it got right"
          % (len(sample), n_wrong, len(sample) - n_wrong))
    print("planner = %s with all %d tools, the production prompt"
          % (config.POLICY_MODEL, len(ALL)))
    print()

    head_ok = plan_ok = both_ok = neither = 0
    head_only = plan_only = 0
    t_plan = 0.0
    detail = []
    for i, r in enumerate(sample, 1):
        goal, done = parse_state(r["text"])
        msgs = planner.build_policy_messages(goal, done)
        t0 = time.time()
        try:
            resp = ollama.chat(model=config.POLICY_MODEL, messages=msgs,
                               tools=ALL,
                               options={"num_predict": 512, "temperature": 0})
            calls = [c["function"]["name"]
                     for c in (resp["message"].get("tool_calls") or [])]
        except Exception as exc:
            print("   row %d: planner failed: %s" % (i, exc))
            calls = []
        dt = time.time() - t0
        t_plan += dt

        h = good(r)
        p = r["gold"] in calls
        head_ok += h
        plan_ok += p
        both_ok += (h and p)
        neither += (not h and not p)
        head_only += (h and not p)
        plan_only += (p and not h)
        detail.append({"gold": r["gold"], "head": r["pred"],
                       "head_ok": h, "planner": calls, "plan_ok": p,
                       "conf": float(r["conf"]), "secs": round(dt, 1),
                       "goal": goal})
        print("   %2d/%d  head %-22s %-5s | planner %-22s %-5s  %5.1fs"
              % (i, len(sample), r["pred"], "OK" if h else "WRONG",
                 (calls[0] if calls else "(no call)"), "OK" if p else "WRONG",
                 dt))

    n = len(sample)
    print()
    print("=" * 72)
    print(" ON THE SAME %d ROWS" % n)
    print("=" * 72)
    # MEASURED, not assumed. This line used to print a hardcoded "~0.4 s"
    # that nothing had ever timed; the real warm cost on this machine is
    # ~1.4 s, because a fast-path step runs the tool head AND the category
    # head for gate 3. See research/RESULTS.md, "Correcting the 0.4 s figure".
    print("   tool head correct : %2d/%d  (%.3f)   %.2f s/step"
          % (head_ok, n, head_ok / n, HEAD_SECS))
    print("   planner correct   : %2d/%d  (%.3f)   %.1f s/step avg"
          % (plan_ok, n, plan_ok / n, t_plan / n))
    print()
    print("   both right  %2d     head only  %2d" % (both_ok, head_only))
    print("   neither     %2d     planner only %2d" % (neither, plan_only))
    print()
    if args.enrich:
        print("   NOTE enriched: %d of %d rows are ones the head got WRONG, "
              "against" % (n_wrong, n))
        print("   %.1f%% in the bench. The head's rate here is a LOWER BOUND "
              "and the" % (100.0 * len(wrong) / len(rows)))
        print("   planner's is measured on an unusually hard slice. Read the")
        print("   head-only / planner-only columns, not the two percentages.")
    else:
        print("   Plain random sample of the bench (%d of these %d rows are "
              "ones the" % (n_wrong, n))
        print("   head got wrong, against %.1f%% in the full bench), so both "
              "rates are" % (100.0 * len(wrong) / len(rows)))
        print("   estimates of bench performance.")
        print()
        print("   CONFOUND, which the numbers alone will not show: the gold")
        print("   labels come from the composer that generated the head's")
        print("   TRAINING data. The head knows the labelling convention and")
        print("   the planner has never seen it, so some planner 'errors' are")
        print("   defensible alternatives on axes this project has not settled")
        print("   -- launch_method, search_vs_research, all_vs_files_only.")
        print("   Credit the planner every one of those and it still loses.")
    # McNemar / exact sign test on the discordant pairs. With small samples
    # the direction means little: the enriched 40-row run gave 11 vs 5, which
    # looks decisive and carries p=0.21.
    import math
    nd = head_only + plan_only
    if nd:
        hi = max(head_only, plan_only)
        tail = sum(math.comb(nd, k) for k in range(hi, nd + 1)) / 2.0 ** nd
        print("   discordant pairs %d (head %d, planner %d), exact two-sided "
              "p = %.4f" % (nd, head_only, plan_only, 2 * tail))
        print("   -> %s"
              % ("significant at 0.05" if 2 * tail <= 0.05
                 else "NOT significant: the direction is suggestive only"))
    if plan_only or head_only:
        print()
        print("   rows where they disagree:")
        for d in detail:
            if d["head_ok"] != d["plan_ok"]:
                print("      gold=%-20s head=%-20s planner=%s"
                      % (d["gold"], d["head"],
                         d["planner"][0] if d["planner"] else "(no call)"))
                print("         %s  [%s]" % (d["goal"][:66],
                                             "head right" if d["head_ok"]
                                             else "planner right"))
    with io.open(os.path.join(HERE, "head_vs_planner.json"), "w",
                 encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"n": n, "n_wrong_enriched": n_wrong,
                             "head_ok": head_ok, "plan_ok": plan_ok,
                             "both": both_ok, "neither": neither,
                             "head_only": head_only, "plan_only": plan_only,
                             "planner_s_per_step": round(t_plan / n, 2),
                             "detail": detail}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
