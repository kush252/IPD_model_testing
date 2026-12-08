# -*- coding: utf-8 -*-
"""Which TOOL_SELECTION mode is fastest now that the category head is accurate?

THE CONFIG DECISION THIS EXISTS TO SETTLE

src/agent/config.py documents three modes and rules one out by name:

    "hierarchical" -- Laya picks a category, the SLM gets only that category's
                      tools. Smaller prompt BUT Laya can't reliably predict the
                      next-step category in an autoregressive loop, so this can
                      send the wrong tools and break multi-step tasks.
                      Not recommended.

That was a correct call against checkpoint v2, which scored 0.776 on the STEP
slice and got 0/10 open_url continuations right. Checkpoint v3 scores 0.992 on
STEP and 1.000 on every class transition, so the premise no longer holds and
the mode deserves re-measuring rather than inheriting the old verdict.

WHY IT MIGHT MATTER: where the time goes (research/probe_prefix.py)

    one call, 34 tools, cold prompt   wall 24.7s = prompt 11.3s + decode 13.4s
    the same call, prompt cached      wall 13.7s = prompt  0.2s + decode 13.4s

Prompt processing is ~11 s of a ~20 s call, and it is paid on nearly every call:
Ollama only reuses the KV cache on an EXACT prompt match, not on a shared
prefix. Measured directly -- four calls with an identical 34-tool system prompt
and different user messages each paid the full ~11.6 s. So "stable prefix" does
not buy anything here, and the only way to cut prompt time is to make the
prompt shorter.

THE TRAP THIS PROBE IS BUILT TO AVOID

A shorter tool list is not automatically faster. If the needed tool is missing,
the model emits no call, burns the whole 512-token budget, and the planner
escalates to the full set with a bigger budget -- two calls instead of one. An
earlier probe measured a 22->10 tool cut as 38% SLOWER for exactly this reason,
and a first version of probe_prefix.py reproduced it at 3.6x slower by pairing
each goal with a deliberately WRONG category subset.

So this probe reports, together and never apart:
    prompt_s, decode_s, wall, output tokens, done_reason, the tool returned,
    and whether that tool is the expected one.
A mode that is faster per call but returns no call has not made the agent
faster, and the `escalations` column is what shows it.

Usage
    ./venv/Scripts/python.exe research/probe_speed.py
    ./venv/Scripts/python.exe research/probe_speed.py --repeats 2
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama  # noqa: E402

from src.agent import config, planner  # noqa: E402
from src.agent.router import brain  # noqa: E402

NS = 1e9
NO_HISTORY = "(no steps executed yet)"


def hist(*steps):
    return "\n".join(
        "Step %d: %s\n  status: SUCCESS\n  result: %s" % (i + 1, d, r)
        for i, (d, r) in enumerate(steps))


# (goal, history string, history steps for the router, expected tool)
# The expected tool is what makes a speed number meaningful. It is the tool the
# agent must call next for the goal to progress; anything else is a failure
# however fast it arrived.
CASES = [
    ("open notepad", NO_HISTORY, [], "open_app"),
    ("list the files in D:\\Kush", NO_HISTORY, [], "list_directory"),
    ("take a screenshot", NO_HISTORY, [], "take_screenshot"),
    ("open notepad and type hello world",
     hist(("Open the notepad application", "OK: launched notepad")),
     [{"tool": "open_app", "result": "OK"}], "type_text"),
    ("start notepad from the command line, and then take me to https://github.com",
     hist(("Open notepad via the command line", "OK: launched notepad")),
     [{"tool": "open_application_cmd", "result": "OK"}], "open_url"),
    ("search for mumbai weather then open youtube",
     hist(("Search the web for mumbai weather", "OK: search opened")),
     [{"tool": "search_browser", "result": "OK"}], "open_url"),
    ("list the files in D:\\Kush, then open notepad and type done",
     hist(("List the files in D:\\Kush", "OK: 14 entries: notes.txt, src, venv")),
     [{"tool": "list_directory", "result": "OK"}], "open_app"),
]


def schemas_for(mode, goal, steps):
    """Reproduce planner._select_tools_for_step without a run folder.

    The production function reads history from a run folder on disk. A probe has
    no business creating one, so the category comes from brain.peek_category on
    the same (goal, steps) the router would see. Everything else -- which
    registry call, the <=1 tool fallback -- mirrors the production branch.
    """
    from src.tools.registry import (get_tool_schemas_by_names,
                                    get_tool_schemas_for_categories)
    if mode == "flat":
        return planner.HAMMER_TOOLS, "all"
    if mode == "core":
        return (get_tool_schemas_by_names(config.POLICY_CORE_TOOLS)
                or planner.HAMMER_TOOLS), "core"
    cat, conf = brain.peek_category(goal, steps)
    if not cat or conf < brain.CONFIDENCE_THRESHOLD:
        return planner.HAMMER_TOOLS, "no-category->all"
    tools = get_tool_schemas_for_categories([cat])
    if not tools or len(tools) <= 1:
        return planner.HAMMER_TOOLS, "%s->all(too few)" % cat
    return tools, cat


def one_call(messages, tools, num_predict):
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=messages, tools=tools,
                    keep_alive=config.KEEP_ALIVE,
                    options={"temperature": config.POLICY_TEMPERATURE,
                             "num_predict": num_predict})
    wall = time.time() - t0
    g = (lambda k: r.get(k)) if hasattr(r, "get") else (lambda k: getattr(r, k, None))
    msg = r.get("message", {}) if hasattr(r, "get") else r.message
    return {
        "wall": wall,
        "prompt_s": (g("prompt_eval_duration") or 0) / NS,
        "decode_s": (g("eval_duration") or 0) / NS,
        "in_tok": g("prompt_eval_count") or 0,
        "out_tok": g("eval_count") or 0,
        "done_reason": str(g("done_reason")),
        "calls": [c[0] for c in planner._extract_tool_calls(msg)],
    }


def run_mode(mode, cases, repeats):
    """One attempt per case, PLUS the escalation the planner would really do.

    Measuring only the first attempt would credit a mode for being fast at
    returning nothing. The planner's ladder is: selected subset at NUM_PREDICT,
    then all tools at NUM_PREDICT, then all tools at NUM_PREDICT_RETRY. This
    reproduces the first two rungs, which is where the cost of a bad subset
    shows up.
    """
    rows = []
    for ci, (goal, history, steps, expect) in enumerate(cases):
        tools, how = schemas_for(mode, goal, steps)
        messages = planner.build_policy_messages(goal, history)
        for rep in range(repeats):
            r = one_call(messages, tools, config.NUM_PREDICT)
            r.update(mode=mode, case=ci, rep=rep, goal=goal, expect=expect,
                     n_tools=len(tools), selected=how, escalated=False)
            if not r["calls"] and len(tools) != len(planner.HAMMER_TOOLS):
                e = one_call(messages, planner.HAMMER_TOOLS, config.NUM_PREDICT)
                r["escalated"] = True
                for k in ("wall", "prompt_s", "decode_s", "out_tok"):
                    r[k] += e[k]
                r["calls"] = e["calls"]
                r["done_reason"] += "+esc:" + e["done_reason"]
            got = r["calls"][0] if r["calls"] else None
            r["right"] = (got == expect)
            print("   %-13s case %d/%d  %6.2fs = p %5.2f + d %5.2f  "
                  "in %4d out %4d  %-22s got=%-20s %s%s"
                  % (mode, ci, rep, r["wall"], r["prompt_s"], r["decode_s"],
                     r["in_tok"], r["out_tok"], "[%s %d]" % (how, len(tools)),
                     got or "NONE", "OK " if r["right"] else "WRONG(want %s)" % expect,
                     "  ESCALATED" if r["escalated"] else ""))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--modes", default="core,flat,hierarchical")
    ap.add_argument("--out", default="research/probe_speed.json")
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print("policy model   : %s" % config.POLICY_MODEL)
    print("router ckpt    : %s" % os.path.basename(
        os.path.normpath(brain.ROUTER_CHECKPOINT)))
    print("finetuned      : %s  (threshold %.2f)"
          % (brain.FINETUNED, brain.CONFIDENCE_THRESHOLD))
    print("num_predict    : %d (retry %d)"
          % (config.NUM_PREDICT, config.NUM_PREDICT_RETRY))
    print("production mode: %s\n" % config.TOOL_SELECTION)

    print("warming up...")
    one_call(planner.build_policy_messages("open the calculator", NO_HISTORY),
             planner.HAMMER_TOOLS, config.NUM_PREDICT)
    print("warm.\n")

    rows = []
    for m in modes:
        print("[%s]" % m)
        rows.extend(run_mode(m, CASES, args.repeats))
        print()

    print("=" * 94)
    print(" %-14s %8s %8s %8s %7s %7s %10s %s"
          % ("mode", "median", "mean", "prompt", "decode", "out", "correct",
             "escalations"))
    print("=" * 94)
    summary = {}
    for m in modes:
        v = [r for r in rows if r["mode"] == m]
        if not v:
            continue
        lat = [r["wall"] for r in v]
        summary[m] = {
            "median_wall": round(statistics.median(lat), 2),
            "mean_wall": round(statistics.mean(lat), 2),
            "mean_prompt_s": round(statistics.mean([r["prompt_s"] for r in v]), 2),
            "mean_decode_s": round(statistics.mean([r["decode_s"] for r in v]), 2),
            "mean_out_tok": round(statistics.mean([r["out_tok"] for r in v]), 1),
            "mean_in_tok": round(statistics.mean([r["in_tok"] for r in v]), 1),
            "correct": "%d/%d" % (sum(r["right"] for r in v), len(v)),
            "escalations": sum(r["escalated"] for r in v),
            "wrong_cases": sorted({r["case"] for r in v if not r["right"]}),
        }
        s = summary[m]
        print(" %-14s %7.2fs %7.2fs %7.2fs %6.2fs %7.1f %10s %s"
              % (m, s["median_wall"], s["mean_wall"], s["mean_prompt_s"],
                 s["mean_decode_s"], s["mean_out_tok"], s["correct"],
                 s["escalations"]))

    prod = config.TOOL_SELECTION
    if prod in summary:
        b = summary[prod]["median_wall"]
        print("\n relative to the production mode (%s), negative = faster:" % prod)
        for m in modes:
            if m == prod or m not in summary:
                continue
            s = summary[m]
            verdict = "SAFE" if s["correct"] == summary[prod]["correct"] \
                else "CHANGES CORRECTNESS: %s vs %s" % (s["correct"],
                                                        summary[prod]["correct"])
            print("   %-14s %+6.1f%%   %s" % (m, 100.0 * (s["median_wall"] - b) / b,
                                              verdict))
        print("\n A mode is only adoptable if the correct column did not get worse.")
        print(" Read `escalations` too: a non-zero count means the subset was")
        print(" missing the needed tool, which is the failure that made an")
        print(" earlier 22->10 tool cut 38% slower instead of faster.")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": config.POLICY_MODEL,
                   "checkpoint": brain.ROUTER_CHECKPOINT,
                   "num_predict": config.NUM_PREDICT,
                   "summary": summary, "rows": rows}, fh, indent=1, default=str)
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
