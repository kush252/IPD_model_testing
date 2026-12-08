# -*- coding: utf-8 -*-
"""Does sending the router's TOP-TWO categories of tools beat sending all 34?

probe_speed.py concluded that narrowing the per-step tool list was a dead end:
"hierarchical" ran 79% slower and got 5/7 instead of 6/7. probe_prompt_cost.py
shows why that conclusion was half right and the wrong half was load-bearing:

    tools sent          prompt     decode      wall    tool calls returned
    all 34            22.81 s    23.37 s   48.24 s    3/3
    1 category (4-10) ~11 s      16-38 s   27-51 s    0/3 .. 3/3
    2 categories (13) 14.15 s    10.41 s   24.59 s    3/3
    none               5.25 s    39.83 s   45.11 s    0/3

Prompt time is linear and predictable at 7.4 ms/token. Decode time is not: give
the model too FEW tools and it deliberates to the 512-token cap and returns no
call at all, which is the 0/3 rows and the whole of hierarchical's failure. So
the lever is not "fewer tools", it is "enough tools to answer confidently and
no more" -- and two categories looked like that point.

That run was 3 goals per arm with decode variance of +/- 15 s, which is far too
thin to act on. This probe is the same question with enough goals and an
explicit correctness check, because a speed win that loses tool calls is not a
speed win: a missed call escalates and costs a whole extra planner round.

It needs only the CATEGORY head, which already exists, so unlike the fast path
it is not blocked on the tool head.

Usage
    ./venv/Scripts/python.exe research/probe_twocat.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import ollama                                                     # noqa: E402

from src.agent import config, planner                             # noqa: E402
from src.agent.router import brain                                # noqa: E402
from src.agent.router.state_format import render_state            # noqa: E402
from src.tools import registry                                    # noqa: E402

NS = 1e9

# (goal, history, the tool a correct planner should call next)
CASES = [
    ("open notepad and type hello world", [], "open_app"),
    ("open notepad and type hello world",
     [{"tool": "open_app", "result": "ok"}], "type_text"),
    ("search for mumbai weather then open youtube",
     [{"tool": "search_browser", "result": "ok"}], "open_url"),
    ("list the files in C:/temp then open notepad",
     [{"tool": "list_directory", "result": "ok"}], "open_app"),
    ("take a screenshot", [], "take_screenshot"),
    ("go to https://github.com then take a screenshot",
     [{"tool": "open_url", "result": "ok"}], "take_screenshot"),
    ("research quantum computing", [], "research_topic"),
    ("what files are in C:/temp", [], "list_directory"),
    ("open notepad using the start menu then go to https://github.com",
     [{"tool": "open_application_gui", "result": "ok"}], "open_url"),
    ("press ctrl s", [], "press_hotkey"),
]

ALL = registry.get_slm_tool_schemas()


def ranked_categories(goal, history):
    """The router's classes, best first, from the raw per-class scores."""
    text = render_state(goal, history)
    r = brain.laya_router.predict(text, brain.LAYA_QUESTIONS)["answers"]["label"]
    # The key is "probabilities". An earlier version of this probe looked for
    # "scores"/"choice_scores", found neither, and silently fell back to the
    # single top choice -- so the top-2 arm sent the SAME tool set as top-1,
    # Ollama matched the identical prompt in its KV cache, prompt eval came
    # back as 0.12 s, and the arm looked 43.6% faster. That number was my bug,
    # not a speedup. Hence the hard failure here instead of a fallback.
    scores = r.get("probabilities") or {}
    if not scores:
        raise RuntimeError(
            "no per-class probabilities in the router answer (keys: %s). "
            "Do not fall back to the top choice: that silently makes the "
            "top-2 arm identical to top-1 and the timing meaningless."
            % sorted(r))
    return sorted(scores, key=lambda k: -scores[k]), scores


def ask(goal, history, tools, note):
    msgs = planner.build_policy_messages(
        goal, render_state(goal, history).split("DONE:")[-1].strip()
        if history else "(nothing yet)")
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=msgs,
                    tools=tools or None,
                    options={"num_predict": 512, "temperature": 0})
    wall = time.time() - t0
    calls = [c["function"]["name"]
             for c in (r["message"].get("tool_calls") or [])]
    return {
        "wall": wall,
        "prompt_s": r.get("prompt_eval_duration", 0) / NS,
        "decode_s": r.get("eval_duration", 0) / NS,
        "prompt_tok": r.get("prompt_eval_count", 0),
        "out_tok": r.get("eval_count", 0),
        "calls": calls,
        "capped": r.get("done_reason") == "length",
        # Ollama reuses the KV cache only on an EXACT prompt match. A prompt
        # of hundreds of tokens that evaluates in under a second did not get
        # evaluated -- it was served from cache, and its timing says nothing
        # about what this arm costs.
        "cached": (r.get("prompt_eval_duration", 0) / NS < 1.0
                   and r.get("prompt_eval_count", 0) > 100),
    }


def main():
    print("model: %s   checkpoint: %s"
          % (config.POLICY_MODEL, os.path.basename(brain.ROUTER_CHECKPOINT)))
    print("%d goals x 3 arms. Correct = the expected tool is among the calls."
          % len(CASES))
    print()

    arms = {"all 34": [], "top-1 cat": [], "top-2 cats": []}
    detail = []
    for goal, hist, want in CASES:
        order, scores = ranked_categories(goal, hist)
        top1 = registry.get_tool_schemas_for_categories(order[:1])
        top2 = registry.get_tool_schemas_for_categories(order[:2])
        # Guard the thing that broke this probe once: if two arms end up with
        # the same tool set their prompts are byte-identical, the second is a
        # cache hit, and the comparison is void.
        if len(top2) <= len(top1):
            raise RuntimeError(
                "top-2 (%d tools, %s) is not larger than top-1 (%d tools, %s) "
                "for %r -- the arms would send identical prompts"
                % (len(top2), order[:2], len(top1), order[:1], goal))
        row = {"goal": goal, "want": want, "cats": order[:2]}
        for name, tools in (("all 34", ALL), ("top-1 cat", top1),
                            ("top-2 cats", top2)):
            r = ask(goal, hist, tools, name)
            r["correct"] = want in r["calls"]
            r["n_tools"] = len(tools)
            arms[name].append(r)
            row[name] = r
        detail.append(row)
        print("   %-58s want=%-16s cats=%s"
              % (goal[:58], want, ",".join(order[:2])))
        for name in ("all 34", "top-1 cat", "top-2 cats"):
            r = row[name]
            print("      %-11s %2d tools  wall %6.2fs  p %5.2f d %5.2f  "
                  "%-14s %s%s"
                  % (name, r["n_tools"], r["wall"], r["prompt_s"],
                     r["decode_s"], ",".join(r["calls"]) or "(no call)",
                     "OK " if r["correct"] else "WRONG",
                     "  CAPPED" if r["capped"] else ""))

    print()
    print("=" * 76)
    print(" SUMMARY  (%d goals)" % len(CASES))
    print("=" * 76)
    print(" %-12s %6s %9s %9s %9s %7s %7s %7s"
          % ("arm", "tools", "wall med", "prompt", "decode", "correct",
             "capped", "CACHED"))
    base_med = None
    for name in ("all 34", "top-1 cat", "top-2 cats"):
        rs = arms[name]
        med = statistics.median(r["wall"] for r in rs)
        if base_med is None:
            base_med = med
        print(" %-12s %6.1f %8.2fs %8.2fs %8.2fs %6d/%d %7d %7d"
              % (name, statistics.mean(r["n_tools"] for r in rs), med,
                 statistics.median(r["prompt_s"] for r in rs),
                 statistics.median(r["decode_s"] for r in rs),
                 sum(r["correct"] for r in rs), len(rs),
                 sum(r["capped"] for r in rs),
                 sum(r["cached"] for r in rs)))
        if any(r["cached"] for r in rs):
            print("      ^ %d cache hit(s): this arm sent a prompt an"
                  " earlier arm had already sent. Timing VOID."
                  % sum(r["cached"] for r in rs))
    print()
    for name in ("top-1 cat", "top-2 cats"):
        rs = arms[name]
        med = statistics.median(r["wall"] for r in rs)
        d = 100.0 * (med - base_med) / base_med
        nc = sum(r["correct"] for r in rs)
        nb = sum(r["correct"] for r in arms["all 34"])
        verdict = "USABLE" if (d < -10 and nc >= nb) else "NOT USABLE"
        print("   %-11s %+6.1f%% wall, correct %d vs %d baseline  -> %s"
              % (name, d, nc, nb, verdict))
    print()
    print("   A faster arm that loses a tool call is NOT faster: a missed call")
    print("   escalates and pays a second planner round. That is why 'correct'")
    print("   is a gate here and not a column to trade against.")

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "twocat.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "n_goals": len(CASES),
            "arms": {k: {"wall_median": statistics.median(r["wall"] for r in v),
                         "prompt_median": statistics.median(r["prompt_s"]
                                                            for r in v),
                         "decode_median": statistics.median(r["decode_s"]
                                                            for r in v),
                         "correct": sum(r["correct"] for r in v),
                         "capped": sum(r["capped"] for r in v),
                         "mean_tools": statistics.mean(r["n_tools"] for r in v)}
                     for k, v in arms.items()},
        }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
