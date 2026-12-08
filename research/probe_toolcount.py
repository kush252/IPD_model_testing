# -*- coding: utf-8 -*-
"""Does sending fewer tools actually make the planner faster?

The live run put 83% of wall clock inside the planner. The router is 1%, so
speeding Laya up cannot help. The two ways to make the planner cheaper are fewer
tokens in and fewer tokens out; this measures the first.

`core` mode sends 22 tool schemas every step. `hierarchical` sends one category's
worth (3-11). Before rewiring anything, find out whether that difference is worth
having -- the schemas are verbose JSON, but LFM2.5 also has a long context and may
not care.

Same prompt, same model, same goal; only the tool list changes. Each setting is
run REPEATS times because single-shot latency on a loaded laptop is noise.

    ./venv/Scripts/python.exe research/probe_toolcount.py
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

from src.agent import config                                    # noqa: E402
from src.agent.planner import build_policy_messages, HAMMER_TOOLS  # noqa: E402
from src.tools.registry import (get_tool_schemas_by_names,       # noqa: E402
                                get_tool_schemas_for_categories)

REPEATS = 3
GOAL = "open notepad and type meeting notes"
HISTORY = "Step 1: open notepad\n  status: ok\n  result: OK: True"


def tool_tokens(tools):
    """Rough size of the tool block: JSON characters / 4."""
    return len(json.dumps(tools)) // 4


def ask(tools, num_predict):
    import ollama
    msgs = build_policy_messages(GOAL, HISTORY)
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=msgs, tools=tools,
                    options={"temperature": 0.0, "num_predict": num_predict})
    dt = time.time() - t0
    msg = r.get("message", {})
    calls = msg.get("tool_calls") or []
    name = calls[0]["function"]["name"] if calls else "(none)"
    return dt, name, r.get("eval_count", 0), r.get("prompt_eval_count", 0)


SETTINGS = [
    ("flat (all registry)", HAMMER_TOOLS),
    ("core (current default)", get_tool_schemas_by_names(config.POLICY_CORE_TOOLS)),
    ("hierarchical: interaction", get_tool_schemas_for_categories(["interaction"])),
    ("hierarchical: application", get_tool_schemas_for_categories(["application"])),
]


def main():
    print("model   : %s" % config.POLICY_MODEL)
    print("goal    : %s" % GOAL)
    print("history : 1 step done (so the right answer is type_text)")
    print("repeats : %d\n" % REPEATS)

    print("   %-28s %5s %7s %9s %9s  %s"
          % ("tool list", "n", "~tok", "median s", "prompt tok", "picked"))
    rows = []
    for label, tools in SETTINGS:
        times, name, ptoks = [], "", 0
        for _ in range(REPEATS):
            dt, name, _etok, ptok = ask(tools, 512)
            times.append(dt)
            ptoks = ptok or ptoks
        med = statistics.median(times)
        rows.append((label, len(tools), med, ptoks, name))
        print("   %-28s %5d %7d %9.1f %9d  %s"
              % (label, len(tools), tool_tokens(tools), med, ptoks, name))

    base = next(r for r in rows if r[0].startswith("core"))
    print("\n   versus core (%d tools, %.1fs):" % (base[1], base[2]))
    for label, n, med, _p, _name in rows:
        if label == base[0]:
            continue
        d = med - base[2]
        print("      %-28s %+6.1fs  (%+.0f%%)" % (label, d, 100.0 * d / base[2]))

    print("\n   A shortlist only helps if the saving is large AND the right tool is")
    print("   still in the list. A fast wrong answer is worse than a slow right one.")


if __name__ == "__main__":
    main()
