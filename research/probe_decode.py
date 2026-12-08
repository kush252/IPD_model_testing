# -*- coding: utf-8 -*-
"""Can the planner's decode be shortened without losing the tool call?

Established by research/probe_latency.py: latency is decode-bound.
    correlation(latency, OUTPUT tokens) = +1.000
    correlation(latency, INPUT  tokens) = -0.818
Shrinking the tool list 22 -> 10 halved the prompt and made it 38% SLOWER,
because the model hit the 512-token cap mid-thinking and escalated to 896.

So the lever is output tokens, and the output is mostly a <think> block the
model emits whether or not it is asked to. `think=False` on /api/chat does not
suppress it for this model.

This probe measures, on the SAME prompts the agent really sends
(planner.build_policy_messages), what each candidate intervention does to BOTH
latency and correctness. Correctness is not optional here: a variant that is
twice as fast and drops the tool call is worse than no change, and that is the
exact trap the 22->10 tool-list experiment fell into.

Variants
  baseline        /api/chat as the agent does today
  think_false     /api/chat with think=False (expected: no effect, kept as the
                  control that shows the parameter is inert for this model)
  stop_think      /api/chat with a stop sequence on the thinking close tag
  prefill_raw     /api/generate raw=True, prompt built from the model's own
                  chat template with an EMPTY thinking block already closed, so
                  the model resumes after it instead of generating it

Usage
    ./venv/Scripts/python.exe research/probe_decode.py
    ./venv/Scripts/python.exe research/probe_decode.py --repeats 3 --variant prefill_raw
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

# The package imports itself as `src.agent.*`, so the REPO ROOT goes on the
# path, not src/. Putting src/ there instead gets as far as
# router/brain.py's `from src.tools.registry import ...` and dies.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama  # noqa: E402

from src.agent import config, planner  # noqa: E402

# Goals chosen to span the shapes the agent actually meets: bare openers,
# two-clause goals, and continuations that already have history. The
# continuations are the ones that matter -- the planner is called once per step,
# so its latency is paid again at every depth.
#
# History is given as the STRING the policy really receives.
# planner._format_history_for_policy reads a run folder, which a probe has no
# business creating, so the shape it emits is reproduced here:
#     "Step N: <desc>\n  status: SUCCESS|FAILED\n  result: <result>"
# and "(no steps executed yet)" when empty. If that formatter changes, this
# probe's prompts stop matching production and the numbers stop transferring --
# which is why build_policy_messages itself is still called rather than copied.
NO_HISTORY = "(no steps executed yet)"


def hist(*steps):
    return "\n".join(
        "Step %d: %s\n  status: SUCCESS\n  result: %s" % (i + 1, desc, res)
        for i, (desc, res) in enumerate(steps))


CASES = [
    ("open notepad", NO_HISTORY),
    ("open notepad and type hello world", NO_HISTORY),
    ("list the files in D:\\Kush", NO_HISTORY),
    ("open notepad and type hello world",
     hist(("Open the notepad application", "OK: launched notepad"))),
    ("search for mumbai weather then open youtube",
     hist(("Search the web for mumbai weather",
           "OK: opened a search for 'mumbai weather'"))),
    ("list the files in D:\\Kush, then open notepad and type done",
     hist(("List the files in D:\\Kush",
           "OK: 14 entries: notes.txt, report.docx, src, venv, ..."))),
]


def tool_names(calls):
    return [c[0] for c in calls] if calls else []


def run_chat(messages, tools, num_predict, think=None, stop=None):
    opts = {"temperature": config.POLICY_TEMPERATURE, "num_predict": num_predict}
    if stop:
        opts["stop"] = stop
    kw = {}
    if think is not None:
        kw["think"] = think
    t0 = time.time()
    r = ollama.chat(model=config.POLICY_MODEL, messages=messages, tools=tools,
                    keep_alive=config.KEEP_ALIVE, options=opts, **kw)
    dt = time.time() - t0
    msg = r.get("message", {}) if hasattr(r, "get") else r.message
    get = (lambda k: r.get(k)) if hasattr(r, "get") else (lambda k: getattr(r, k, None))
    return {
        "latency": dt,
        "eval_count": get("eval_count") or 0,            # output tokens
        "prompt_eval_count": get("prompt_eval_count") or 0,
        "done_reason": get("done_reason"),
        "calls": tool_names(planner._extract_tool_calls(msg)),
        "thinking_chars": len((msg.get("thinking") if hasattr(msg, "get")
                               else getattr(msg, "thinking", None)) or ""),
        "content_chars": len((msg.get("content") if hasattr(msg, "get")
                              else getattr(msg, "content", None)) or ""),
    }


def run_prefill(messages, tools, num_predict):
    """Build the prompt with the model's own template, then append an empty
    closed thinking block so generation resumes after it.

    Uses /api/chat with an assistant message carrying the closed block as its
    content. Ollama appends an empty assistant turn after it, so this is not a
    true prefill on every template -- which is precisely why the result is
    measured rather than assumed, and why `calls` is reported next to latency.
    """
    msgs = list(messages) + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}]
    return run_chat(msgs, tools, num_predict)


VARIANTS = {
    "baseline": lambda m, t, n: run_chat(m, t, n),
    "think_false": lambda m, t, n: run_chat(m, t, n, think=False),
    "stop_think": lambda m, t, n: run_chat(m, t, n, stop=["</think>"]),
    "prefill_raw": lambda m, t, n: run_prefill(m, t, n),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--variant", action="append", default=None,
                    help="run only these (repeatable)")
    ap.add_argument("--out", default="research/probe_decode.json")
    args = ap.parse_args()

    names = args.variant or list(VARIANTS)
    for n in names:
        if n not in VARIANTS:
            print("unknown variant %r; have %s" % (n, list(VARIANTS)))
            return 1

    print("model         : %s" % config.POLICY_MODEL)
    print("num_predict   : %d" % config.NUM_PREDICT)
    print("cases         : %d, repeats %d, variants %s\n"
          % (len(CASES), args.repeats, names))

    # The full tool set, as the escalation ladder's second rung sends it. Holding
    # the input constant across variants is what makes a latency difference
    # attributable to the decode -- varying both at once is the confound that
    # made the 22->10 tool-list experiment unreadable.
    TOOLS = planner.HAMMER_TOOLS

    # One untimed call so model load time does not land on the first variant.
    print("warming up the model (%d tools)..." % len(TOOLS))
    run_chat(planner.build_policy_messages(CASES[0][0], CASES[0][1]), TOOLS,
             config.NUM_PREDICT)
    print("warm.\n")

    rows = []
    for vname in names:
        fn = VARIANTS[vname]
        for ci, (goal, history) in enumerate(CASES):
            messages = planner.build_policy_messages(goal, history)
            for rep in range(args.repeats):
                try:
                    r = fn(messages, TOOLS, config.NUM_PREDICT)
                except Exception as e:
                    print("   %-12s case %d rep %d FAILED: %s"
                          % (vname, ci, rep, e))
                    rows.append({"variant": vname, "case": ci, "rep": rep,
                                 "error": str(e)})
                    continue
                r.update(variant=vname, case=ci, rep=rep, goal=goal,
                         has_history=history != NO_HISTORY)
                rows.append(r)
                print("   %-12s case %d rep %d  %5.2fs  out=%4d in=%4d  "
                      "think=%5dch  done=%-8s calls=%s"
                      % (vname, ci, rep, r["latency"], r["eval_count"],
                         r["prompt_eval_count"], r["thinking_chars"],
                         str(r["done_reason"]), r["calls"] or "NONE"))
        print()

    ok = [r for r in rows if "error" not in r]
    if not ok:
        print("every call failed -- is ollama running?")
        return 1

    # A variant is only comparable on speed if it still produces a call on the
    # same cases the baseline did. Report both, together, never speed alone.
    base = [r for r in ok if r["variant"] == "baseline"]
    base_calls = {r["case"]: bool(r["calls"]) for r in base}

    print("=" * 78)
    print(" %-13s %7s %7s %8s %9s %s" % ("variant", "median", "mean",
                                         "out tok", "calls", "verdict"))
    print("=" * 78)
    summary = {}
    for vname in names:
        v = [r for r in ok if r["variant"] == vname]
        if not v:
            continue
        lat = [r["latency"] for r in v]
        got = sum(1 for r in v if r["calls"])
        # Did it lose a call on a case the baseline handled?
        lost = sorted({r["case"] for r in v
                       if not r["calls"] and base_calls.get(r["case"])})
        verdict = "lost calls on cases %s" % lost if lost else "same calls"
        summary[vname] = {
            "median_latency": round(statistics.median(lat), 3),
            "mean_latency": round(statistics.mean(lat), 3),
            "mean_out_tokens": round(statistics.mean(
                [r["eval_count"] for r in v]), 1),
            "mean_in_tokens": round(statistics.mean(
                [r["prompt_eval_count"] for r in v]), 1),
            "mean_thinking_chars": round(statistics.mean(
                [r["thinking_chars"] for r in v]), 1),
            "calls_produced": "%d/%d" % (got, len(v)),
            "lost_calls_on_cases": lost,
            "done_reasons": dict(collections.Counter(
                str(r["done_reason"]) for r in v)),
        }
        print(" %-13s %6.2fs %6.2fs %8.1f %9s %s"
              % (vname, statistics.median(lat), statistics.mean(lat),
                 summary[vname]["mean_out_tokens"],
                 summary[vname]["calls_produced"], verdict))

    if "baseline" in summary:
        b = summary["baseline"]["median_latency"]
        print("\n relative to baseline (negative = faster):")
        for vname in names:
            if vname in summary and vname != "baseline":
                d = summary[vname]["median_latency"]
                print("   %-13s %+6.1f%%   out tokens %+.0f%%   %s"
                      % (vname, 100.0 * (d - b) / b,
                         100.0 * (summary[vname]["mean_out_tokens"]
                                  - summary["baseline"]["mean_out_tokens"])
                         / max(1.0, summary["baseline"]["mean_out_tokens"]),
                         "SAFE" if not summary[vname]["lost_calls_on_cases"]
                         else "UNSAFE -- dropped tool calls"))
        print("\n A faster variant that dropped a call is not a speedup. The")
        print("22->10 tool-list experiment looked like a 50% prompt cut and was")
        print(" 38% slower because it returned no call and escalated.")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": config.POLICY_MODEL,
                   "num_predict": config.NUM_PREDICT,
                   "repeats": args.repeats,
                   "summary": summary, "rows": rows}, fh, indent=1)
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
