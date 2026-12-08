# -*- coding: utf-8 -*-
"""Where does the planner's 24 s actually go: prompt processing or decode?

This re-opens a question RESULTS.md records as settled. The recorded finding is
    correlation(latency, OUTPUT tokens) = +1.000
    correlation(latency, INPUT  tokens) = -0.818
read as "decode dominates, the prompt is nearly free".

research/probe_decode.py produced a result that does not fit it. With the tool
list held constant at all 34 tools, the case whose prompt was IDENTICAL to the
warm-up call ran in 7.9 s while five cases with the same input size and similar
output size ran 23-34 s. An identical prompt is the one thing a KV cache can
reuse, so the cheap case looks like a cache hit, which would mean prompt
processing is a large share of the 24 s rather than a negligible one.

Both readings cannot be right, and they imply opposite optimisations:
  - decode-bound  -> cut generated tokens (suppress the thinking block)
  - prompt-bound  -> keep the prefix STABLE so it caches, which argues for
                     sending all 34 tools every time instead of a per-step
                     category subset, since a changing subset changes the
                     prefix and throws the cache away every step

Nothing here needs to be inferred from a correlation. Ollama returns
prompt_eval_duration and eval_duration per request, so the split is measured
directly. The probe reports those, plus what happens across three conditions:

  repeat      the same prompt 3x            -- isolates cache reuse
  same_tools  same 34 tools, different user -- isolates PREFIX reuse, the case
                                               production could actually get
  vary_tools  a different tool subset each call, as production does today

Usage
    ./venv/Scripts/python.exe research/probe_prefix.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama  # noqa: E402

from src.agent import config, planner  # noqa: E402

NS = 1e9       # ollama reports durations in nanoseconds

GOALS = [
    ("open notepad", "(no steps executed yet)"),
    ("open notepad and type hello world", "(no steps executed yet)"),
    ("list the files in D:\\Kush", "(no steps executed yet)"),
    ("take a screenshot", "(no steps executed yet)"),
]


def call(messages, tools, label):
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=messages, tools=tools,
                    keep_alive=config.KEEP_ALIVE,
                    options={"temperature": config.POLICY_TEMPERATURE,
                             "num_predict": config.NUM_PREDICT})
    wall = time.time() - t0
    g = (lambda k: r.get(k)) if hasattr(r, "get") else (lambda k: getattr(r, k, None))
    msg = r.get("message", {}) if hasattr(r, "get") else r.message
    pe = (g("prompt_eval_duration") or 0) / NS
    ev = (g("eval_duration") or 0) / NS
    pc = g("prompt_eval_count") or 0
    ec = g("eval_count") or 0
    calls = [c[0] for c in planner._extract_tool_calls(msg)]
    out = {"label": label, "wall": round(wall, 2),
           "prompt_s": round(pe, 2), "decode_s": round(ev, 2),
           "other_s": round(wall - pe - ev, 2),
           "in_tok": pc, "out_tok": ec,
           "prompt_tok_s": round(pc / pe, 1) if pe else None,
           "decode_tok_s": round(ec / ev, 1) if ev else None,
           "n_tools": len(tools), "calls": calls}
    print("   %-26s wall %6.2fs = prompt %6.2fs + decode %6.2fs + %5.2fs   "
          "in %4d (%s tok/s)  out %4d (%s tok/s)  %s"
          % (label, wall, pe, ev, wall - pe - ev, pc,
             out["prompt_tok_s"], ec, out["decode_tok_s"], calls or "NONE"))
    return out


def main():
    print("model       : %s" % config.POLICY_MODEL)
    print("num_predict : %d" % config.NUM_PREDICT)
    print("all tools   : %d\n" % len(planner.HAMMER_TOOLS))

    ALL = planner.HAMMER_TOOLS
    rows = []

    print("warming up (this call's prompt is NOT reused below)...")
    call(planner.build_policy_messages("take a screenshot of the screen",
                                       "(no steps executed yet)"), ALL, "warmup")
    print()

    # ---------------------------------------------------------------- repeat
    # The same prompt three times. If prompt processing is free, all three cost
    # the same. If the first is much dearer, prompt processing is NOT free and
    # the cache is doing the work.
    print("[repeat] identical prompt x3 -- isolates full-prompt cache reuse")
    msgs = planner.build_policy_messages(*GOALS[0])
    for i in range(3):
        rows.append(call(msgs, ALL, "repeat #%d" % (i + 1)))
    print()

    # ------------------------------------------------------------ same_tools
    # Tools constant, user message different. This is the condition production
    # could actually achieve, by always sending the full set. The shared prefix
    # is the system message plus all 34 tool schemas -- the large majority of
    # the ~2850 input tokens -- so if prefix caching works at all, prompt_s
    # should collapse here after the first call.
    print("[same_tools] all 34 tools, different user message each call")
    print("             -- isolates PREFIX reuse, which is the one production")
    print("                can get by not varying the tool subset per step")
    for goal, hist in GOALS:
        rows.append(call(planner.build_policy_messages(goal, hist), ALL,
                         "same_tools: %s" % goal[:22]))
    print()

    # ------------------------------------------------------------ vary_tools
    # What production does now: a category-selected subset, so the tool schemas
    # -- and therefore the prefix -- differ every step.
    print("[vary_tools] a different tool subset each call, as production does")
    subsets = []
    try:
        from src.tools.registry import get_category_tools, get_top_level_categories
        for cat in list(get_top_level_categories())[:4]:
            names = set(get_category_tools(cat) or [])
            sub = [t for t in ALL
                   if (t.get("function", {}).get("name") in names)]
            if sub:
                subsets.append((cat, sub))
    except Exception as exc:
        print("   could not build subsets (%s) -- using size-truncated ones" % exc)
    if not subsets:
        subsets = [("first%d" % n, ALL[:n]) for n in (8, 12, 16, 20)]
    for (cat, sub), (goal, hist) in zip(subsets, GOALS):
        rows.append(call(planner.build_policy_messages(goal, hist), sub,
                         "vary_tools: %s (%d)" % (cat[:14], len(sub))))
    print()

    # ------------------------------------------------------------------ verdict
    def avg(sel, key):
        v = [r[key] for r in rows if sel(r["label"])]
        return sum(v) / len(v) if v else float("nan")

    rep = [r for r in rows if r["label"].startswith("repeat")]
    same = [r for r in rows if r["label"].startswith("same_tools")]
    vary = [r for r in rows if r["label"].startswith("vary_tools")]

    print("=" * 78)
    print(" WHERE THE TIME GOES")
    print("=" * 78)
    tot_p = avg(lambda l: True, "prompt_s")
    tot_d = avg(lambda l: True, "decode_s")
    print("   over every call:   prompt %.2fs   decode %.2fs   -> prompt is "
          "%.0f%% of the two" % (tot_p, tot_d, 100.0 * tot_p / (tot_p + tot_d)))
    if len(rep) >= 2:
        print("\n   [repeat] prompt_s: %s" % [r["prompt_s"] for r in rep])
        if rep[0]["prompt_s"] > 2 * max(r["prompt_s"] for r in rep[1:]):
            print("      -> the full-prompt cache IS reused; prompt processing")
            print("         is a real cost that caching can remove.")
        else:
            print("      -> no cache effect on an identical prompt. Prompt")
            print("         processing is either genuinely cheap or never cached.")
    if same and vary:
        sp = sum(r["prompt_s"] for r in same) / len(same)
        vp = sum(r["prompt_s"] for r in vary) / len(vary)
        print("\n   mean prompt_s   same_tools %.2fs   vary_tools %.2fs" % (sp, vp))
        print("   mean wall       same_tools %.2fs   vary_tools %.2fs"
              % (sum(r["wall"] for r in same) / len(same),
                 sum(r["wall"] for r in vary) / len(vary)))
        if sp < 0.6 * vp:
            print("      -> holding the tool list CONSTANT caches the prefix and")
            print("         is cheaper than selecting a subset per step. The")
            print("         per-step category subset is costing time, not saving")
            print("         it -- which also explains why `flat` (34 tools) was")
            print("         the fastest arm in the earlier tool-count probe.")
        else:
            print("      -> prefix caching does not pay here. A constant tool")
            print("         list is not the lever; report that rather than")
            print("         shipping it on the strength of the repeat case.")
    print("\n   NOTE: 'other_s' is wall minus ollama's own two durations -- load,")
    print("   queueing and HTTP. If it is large the model is being reloaded and")
    print("   KEEP_ALIVE (%s) is not holding." % config.KEEP_ALIVE)

    with open("research/probe_prefix.json", "w", encoding="utf-8") as fh:
        json.dump({"model": config.POLICY_MODEL, "rows": rows}, fh, indent=1)
    print("\nwrote research/probe_prefix.json")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
