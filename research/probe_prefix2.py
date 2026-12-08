# -*- coding: utf-8 -*-
"""Does Ollama reuse a shared PREFIX, or only an exact prompt match?

Two of my own measurements disagree and one of them must be wrong.

  probe_prefix.py concluded: exact match only. Four calls sharing an identical
  34-tool prefix each paid the full ~11.6 s of prompt processing.

  probe_twocat.py measured, over 10 goals: the all-34 arm's prompt eval is
  nearly CONSTANT (8.48, 9.70, 9.49, 9.63 s) while the top-2 arm -- a strict
  SUBSET of those tools, so strictly fewer tokens -- runs higher and varies
  (10.10 .. 17.08 s). More tokens cannot cost less time unless token count is
  not what dominates.

The difference between the two arms is that all-34 sends a byte-identical
system+tools prefix every time and top-2 sends a prefix that changes with the
router's category pick. If a shared prefix is reused, that explains it and it
INVERTS the design: the constant 34-tool payload would be what keeps the prompt
cheap, and any router that varies the tool list per step would make the system
slower, which is the opposite of the premise behind the fast path's tool
narrowing.

Three arms, and the per-call numbers are printed individually rather than
averaged, because the whole question is whether call 2 is cheaper than call 1.

  A exact      the identical prompt, 5x            -> exact-match reuse
  B prefix     same 34 tools, different user text  -> prefix reuse
  C varying    different tool subset each call     -> no reuse possible

Usage
    ./venv/Scripts/python.exe research/probe_prefix2.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import ollama                                                     # noqa: E402

from src.agent import config, planner                             # noqa: E402
from src.tools import registry                                    # noqa: E402

NS = 1e9
ALL = registry.get_slm_tool_schemas()
CATS = ["interaction", "application", "browser", "research", "file_explorer"]

GOALS = ["open notepad and type hello world",
         "take a screenshot of the screen",
         "list the files in C:/temp",
         "go to https://github.com",
         "press ctrl s to save"]


def call(goal, tools):
    msgs = planner.build_policy_messages(goal, "(nothing yet)")
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=msgs,
                    tools=tools or None,
                    options={"num_predict": 64, "temperature": 0})
    return {
        "wall": time.time() - t0,
        "prompt_s": r.get("prompt_eval_duration", 0) / NS,
        "prompt_tok": r.get("prompt_eval_count", 0),
        "decode_s": r.get("eval_duration", 0) / NS,
    }


def run(name, pairs, why):
    print("=" * 76)
    print(" arm %s -- %s" % (name, why))
    print("=" * 76)
    print("   %-5s %-34s %8s %10s %12s" % ("call", "varies", "tokens",
                                           "prompt s", "ms/token"))
    rows = []
    for i, (goal, tools, label) in enumerate(pairs, 1):
        r = call(goal, tools)
        rows.append(r)
        per = 1000.0 * r["prompt_s"] / r["prompt_tok"] if r["prompt_tok"] else 0
        print("   %-5d %-34s %8d %9.2fs %11.2f"
              % (i, label, r["prompt_tok"], r["prompt_s"], per))
    first = rows[0]["prompt_s"]
    rest = [r["prompt_s"] for r in rows[1:]]
    avg_rest = sum(rest) / len(rest) if rest else 0
    print()
    print("   call 1 %.2fs, calls 2+ mean %.2fs  -> %s"
          % (first, avg_rest,
             "REUSED (%.0f%% cheaper)" % (100 * (1 - avg_rest / first))
             if first and avg_rest < 0.6 * first else "NOT reused"))
    print()
    return rows


def main():
    print("model: %s   num_predict capped at 64 (decode is not the question)"
          % config.POLICY_MODEL)
    print()

    a = run("A exact", [(GOALS[0], ALL, "nothing -- identical prompt")] * 5,
            "the same prompt five times")

    b = run("B prefix", [(g, ALL, "user text only") for g in GOALS],
            "same 34-tool prefix, different user text")

    c = run("C varying",
            [(g, registry.get_tool_schemas_for_categories([CATS[i % 5]]),
              "tools AND user text (%s)" % CATS[i % 5])
             for i, g in enumerate(GOALS)],
            "a different tool subset every call")

    print("=" * 76)
    print(" VERDICT")
    print("=" * 76)
    mb = sum(r["prompt_s"] for r in b[1:]) / max(1, len(b) - 1)
    mc = sum(r["prompt_s"] for r in c[1:]) / max(1, len(c) - 1)
    tb = sum(r["prompt_tok"] for r in b[1:]) / max(1, len(b) - 1)
    tc = sum(r["prompt_tok"] for r in c[1:]) / max(1, len(c) - 1)
    print("   B (constant 34-tool prefix): %.0f tokens, %.2fs prompt" % (tb, mb))
    print("   C (tool list varies)       : %.0f tokens, %.2fs prompt" % (tc, mc))
    if mb < mc and tb > tc:
        print()
        print("   B sends MORE tokens and costs LESS time. A shared prefix is")
        print("   being reused, and probe_prefix.py's 'exact match only' is")
        print("   wrong. This inverts the tool-narrowing idea: the constant")
        print("   payload is what makes the prompt cheap, so varying the tool")
        print("   list per step COSTS time rather than saving it. That is")
        print("   consistent with every narrowing arm measuring slower.")
    elif mb >= mc:
        print()
        print("   No prefix benefit: B is not cheaper than C. probe_prefix.py")
        print("   stands, and the twocat anomaly needs another explanation --")
        print("   do not attribute it to caching.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
