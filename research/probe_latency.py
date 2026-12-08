# -*- coding: utf-8 -*-
"""What actually drives planner latency: prompt tokens, or generated tokens?

The first probe produced a counter-intuitive result -- shrinking the tool list
from 22 schemas to 4 cut prompt tokens by two thirds and made the step 37%
SLOWER, while returning no tool call at all. If that holds up, the whole
"send fewer tools" idea is backwards and the lever is elsewhere.

The mechanism to test: prefill (reading the prompt) is parallel and cheap;
decode (generating) is sequential and expensive. A model that cannot find a
good tool reasons for longer before answering, so a smaller tool list can cost
more despite a smaller prompt.

This measures both token counts per call, over several goals, so the conclusion
does not rest on one sentence.

    ./venv/Scripts/python.exe research/probe_latency.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import config                                       # noqa: E402
from src.agent.planner import build_policy_messages, HAMMER_TOOLS  # noqa: E402
from src.tools.registry import (get_tool_schemas_by_names,         # noqa: E402
                                get_tool_schemas_for_categories)

REPEATS = 2

CASES = [
    ("fresh app",  "open notepad and type meeting notes", ""),
    ("mid task",   "open notepad and type meeting notes",
     "Step 1: open notepad\n  status: ok\n  result: OK: True"),
    ("file task",  r"list the files in D:\scratch_live", ""),
]

SETTINGS = [
    ("flat 34", HAMMER_TOOLS),
    ("core 22", get_tool_schemas_by_names(config.POLICY_CORE_TOOLS)),
    ("cat 10 (interaction)", get_tool_schemas_for_categories(["interaction"])),
]


def ask(goal, history, tools, num_predict=512):
    import ollama
    msgs = build_policy_messages(goal, history)
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=msgs, tools=tools,
                    options={"temperature": 0.0, "num_predict": num_predict})
    dt = time.time() - t0
    calls = (r.get("message", {}) or {}).get("tool_calls") or []
    return {
        "s": dt,
        "in": r.get("prompt_eval_count", 0),
        "out": r.get("eval_count", 0),
        "tool": calls[0]["function"]["name"] if calls else "(none)",
    }


def main():
    print("model %s | repeats %d\n" % (config.POLICY_MODEL, REPEATS))
    print("   %-22s %-10s %7s %7s %8s  %s"
          % ("tools", "case", "sec", "in tok", "out tok", "picked"))
    recs = []
    for label, tools in SETTINGS:
        for case, goal, hist in CASES:
            runs = [ask(goal, hist, tools) for _ in range(REPEATS)]
            med = statistics.median(r["s"] for r in runs)
            out = statistics.median(r["out"] for r in runs)
            rec = {"tools": label, "n_tools": len(tools), "case": case,
                   "sec": round(med, 1), "in": runs[0]["in"], "out": int(out),
                   "tool": runs[-1]["tool"]}
            recs.append(rec)
            print("   %-22s %-10s %7.1f %7d %8d  %s"
                  % (label, case, med, rec["in"], rec["out"], rec["tool"]))

    print("\n" + "=" * 70)
    print(" is latency explained by input tokens or output tokens?")
    print("=" * 70)

    def corr(xs, ys):
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        dx = sum((x - mx) ** 2 for x in xs) ** 0.5
        dy = sum((y - my) ** 2 for y in ys) ** 0.5
        return num / (dx * dy) if dx and dy else float("nan")

    sec = [r["sec"] for r in recs]
    print("   correlation(latency, INPUT tokens)  = %+.3f"
          % corr([r["in"] for r in recs], sec))
    print("   correlation(latency, OUTPUT tokens) = %+.3f"
          % corr([r["out"] for r in recs], sec))
    print("\n   Near +1 for output and near 0 or negative for input means decode")
    print("   dominates: cutting the prompt is wasted effort and the lever is")
    print("   getting the model to stop generating sooner.")

    nocall = [r for r in recs if r["tool"] == "(none)"]
    if nocall:
        print("\n   %d/%d settings returned NO tool call:" % (len(nocall), len(recs)))
        for r in nocall:
            print("      %-22s %-10s out=%d tok" % (r["tools"], r["case"], r["out"]))
        print("   A no-call forces the planner's escalation retry at num_predict="
              "%d," % config.NUM_PREDICT_RETRY)
        print("   so it costs roughly double. This is the thing to eliminate.")

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "probe_latency.json"), "w", encoding="utf-8") as fh:
        json.dump(recs, fh, indent=1)


if __name__ == "__main__":
    main()
