# -*- coding: utf-8 -*-
"""How much of the per-call latency is the TOOL SCHEMAS, not the model's output?

probe_speed.py compared core / flat / hierarchical on total wall time and found
hierarchical 79% SLOWER, which killed the idea. But total wall time pools two
costs that respond to opposite pressures:

    prompt_eval_duration -- grows with the number of tool schemas sent
    eval_duration        -- grew when FEWER tools were sent, because the model
                            deliberated more and hit the 512-token cap

So "fewer tools is slower" was a true statement about the sum and told us
nothing about the parts. If prompt eval is the larger half, it is worth knowing
exactly what it costs per schema, because that is the half a router can remove
without touching what the model generates.

This probe sends the SAME goal with different tool-set sizes and reads Ollama's
own duration fields, so prompt and decode are never pooled.

Usage
    ./venv/Scripts/python.exe research/probe_prompt_cost.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import ollama                                                    # noqa: E402

from src.agent import config, planner                             # noqa: E402
from src.tools import registry                                    # noqa: E402

NS = 1e9

GOALS = [
    ("open notepad and type hello world", ""),
    ("search for mumbai weather then open youtube",
     "1. search_browser -> OK"),
    ("list the files in C:/temp then open notepad", "1. list_directory -> OK"),
]

ALL = registry.get_slm_tool_schemas()
CATS = registry.get_top_level_categories()


def arm_sets():
    """Tool payloads from biggest to smallest, all real registry output."""
    out = [("all %d tools" % len(ALL), ALL)]
    for c in ("interaction", "application", "browser"):
        s = registry.get_tool_schemas_for_categories([c])
        out.append(("category=%s (%d)" % (c, len(s)), s))
    s2 = registry.get_tool_schemas_for_categories(["application", "interaction"])
    out.append(("2 categories (%d)" % len(s2), s2))
    out.append(("none (0)", []))
    return out


def ask(messages, tools):
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=messages,
                    tools=tools or None,
                    options={"num_predict": 512, "temperature": 0})
    wall = time.time() - t0
    d = r.get("prompt_eval_duration", 0) / NS
    e = r.get("eval_duration", 0) / NS
    return {
        "wall": wall, "prompt_s": d, "decode_s": e,
        "prompt_tok": r.get("prompt_eval_count", 0),
        "out_tok": r.get("eval_count", 0),
        "done": r.get("done_reason"),
        "calls": [c["function"]["name"]
                  for c in (r["message"].get("tool_calls") or [])],
    }


def main():
    print("model: %s" % config.POLICY_MODEL)
    print("NOTE: first call per arm warms nothing reusable -- Ollama reuses the")
    print("      KV cache only on an EXACT prompt match, measured earlier in")
    print("      probe_prefix.py, so every row below pays full prompt eval.")
    print()
    rows = []
    for name, tools in arm_sets():
        payload = len(json.dumps(tools))
        agg = {"prompt_s": 0.0, "decode_s": 0.0, "prompt_tok": 0,
               "out_tok": 0, "wall": 0.0, "n": 0, "ok": 0}
        for goal, hist in GOALS:
            msgs = planner.build_policy_messages(
                goal, hist or "(nothing yet)")
            try:
                r = ask(msgs, tools)
            except Exception as exc:
                print("   %-24s FAILED %s" % (name, exc))
                break
            for k in ("prompt_s", "decode_s", "prompt_tok", "out_tok", "wall"):
                agg[k] += r[k]
            agg["n"] += 1
            agg["ok"] += int(bool(r["calls"]))
        if not agg["n"]:
            continue
        n = agg["n"]
        rows.append((name, payload, agg["prompt_tok"] / n, agg["prompt_s"] / n,
                     agg["out_tok"] / n, agg["decode_s"] / n, agg["wall"] / n,
                     agg["ok"], n))
        print("   %-24s schema %6d B  prompt %5.0f tok %6.2fs  "
              "decode %5.0f tok %6.2fs  wall %6.2fs  calls %d/%d"
              % (name, payload, agg["prompt_tok"] / n, agg["prompt_s"] / n,
                 agg["out_tok"] / n, agg["decode_s"] / n, agg["wall"] / n,
                 agg["ok"], n))

    if len(rows) < 2:
        return 1
    print()
    print("=" * 74)
    print(" WHERE THE TIME GOES")
    print("=" * 74)
    base = rows[0]
    print("   baseline (%s): prompt %.2fs + decode %.2fs = %.2fs"
          % (base[0], base[3], base[5], base[6]))
    print("   prompt is %.0f%% of the baseline call"
          % (100.0 * base[3] / max(base[6], 1e-9)))
    print()
    print("   %-24s %12s %12s %12s" % ("arm", "prompt dt", "decode dt", "wall dt"))
    for r in rows[1:]:
        print("   %-24s %+11.2fs %+11.2fs %+11.2fs"
              % (r[0], r[3] - base[3], r[5] - base[5], r[6] - base[6]))
    print()
    tok_saved = base[2] - rows[-1][2] if len(rows) > 1 else 0
    s_saved = base[3] - rows[-1][3]
    if tok_saved > 0:
        print("   dropping ALL schemas removes %.0f prompt tokens and %.2fs,"
              % (tok_saved, s_saved))
        print("   i.e. %.1f ms per prompt token on this machine."
              % (1000.0 * s_saved / tok_saved))
    print()
    print("   Read it this way: the decode column is what the five rejected")
    print("   levers were fighting over. The prompt column is a separate budget")
    print("   and the router is the only thing that can shrink it. If the prompt")
    print("   column barely moves, then narrowing the tool set cannot buy speed")
    print("   and the fast path has to SKIP the SLM, not feed it less.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
