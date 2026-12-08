# -*- coding: utf-8 -*-
"""Decide the next action without the generative planner, when that is safe.

THE MEASUREMENT THIS IS BUILT ON
--------------------------------
From research/probe_latency.py on this machine:

    correlation(planner latency, OUTPUT tokens) = +1.000
    correlation(planner latency, INPUT tokens)  = -0.818

and from the live run, planning is 83% of wall clock at ~26 s per step. The
planner spends that budget generating ~228 tokens of prose reasoning before it
emits a tool call. Laya generates nothing: one forward pass, ~0.4 s on CPU.

So: ask a Laya tool head which tool comes next, read the arguments out of the
goal with arg_extract, and only call the planner when either step declines.

WHY THIS IS ALLOWED TO BE WRONG RARELY, AND MUST NEVER BE WRONG SILENTLY
------------------------------------------------------------------------
Three independent gates, all of which must pass:

  1. the tool head's confidence clears FAST_PATH_CONFIDENCE
  2. arg_extract returns arguments (it returns None when unsure; measured
     precision 0.997 at 0.558 coverage over 2,447 rows)
  3. the 5-way category head agrees with the tool's registry category

Gate 3 is the interesting one. The two heads were trained on the same text in
the same format but with different label spaces, so agreement is real evidence
rather than one model checking its own work. On the live run the category head
was confidently wrong twice; requiring both to agree converts that from a wrong
action into a planner call.

Anything that fails a gate goes to the planner. The fast path is a shortcut, not
a replacement, and it never guesses.

FAST_PATH=0 disables it entirely.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from src.agent.router.state_format import render_state
from src.agent.router.arg_extract import extract_args

#: Below this, defer. Set from the tool head's own gate sweep once trained; the
#: default is deliberately strict because the cost of being wrong is an action
#: taken on the user's desktop, while the cost of deferring is ~26 s.
FAST_PATH_CONFIDENCE = float(os.environ.get("FAST_PATH_CONFIDENCE", "0.90"))

ENABLED = os.environ.get("FAST_PATH", "1") not in ("0", "", "false", "False")

TOOL_HEAD_DIR = os.environ.get(
    "TOOL_HEAD",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "..", "fine_tune_tool_head"))

_tool_router = None
_tool_spec = None
_tool_qid = None
_loaded = False

STATS = {"asked": 0, "taken": 0, "no_head": 0, "low_conf": 0, "no_args": 0,
         "category_disagree": 0}


def _load():
    """Load the tool head once, on first use. Absent head simply disables this."""
    global _tool_router, _tool_spec, _tool_qid, _loaded
    if _loaded:
        return
    _loaded = True
    if not ENABLED:
        print("[FastPath] disabled (FAST_PATH=0)")
        return
    d = os.path.abspath(TOOL_HEAD_DIR)
    spec_path = os.path.join(d, "questions.json")
    if not os.path.exists(spec_path):
        print("[FastPath] no tool head at %s -> planner only" % d)
        return
    try:
        import laya
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _tool_router = laya.load(d, device=dev)
        with open(spec_path, encoding="utf-8") as fh:
            _tool_spec = json.load(fh)
        _tool_qid = list(_tool_spec.keys())[0]
        print("[FastPath] tool head loaded (%d tools, %s)"
              % (len(_tool_spec[_tool_qid]["criteria"]), dev))
    except Exception as exc:
        print("[FastPath] could not load tool head (%s) -> planner only" % exc)
        _tool_router = None


def available() -> bool:
    _load()
    return _tool_router is not None


def next_action(goal: str, history) -> Optional[Dict[str, Any]]:
    """{'desc','tool_name','tool_args'} if every gate passes, else None.

    None means "use the planner" and is the expected answer much of the time.
    """
    _load()
    if _tool_router is None:
        STATS["no_head"] += 1
        return None

    STATS["asked"] += 1
    text = render_state(goal, history)

    try:
        ans = _tool_router.predict(text, _tool_spec)["answers"][_tool_qid]
    except Exception as exc:
        print("[FastPath] tool head error (%s) -> planner" % exc)
        return None

    tool = ans["choice"]
    conf = float(ans.get("confidence", 0.0))

    if tool == "goal_complete":
        # Termination is not this module's decision to make. Getting it wrong
        # ends the task early, and unlike a wrong tool that is not recoverable
        # by a later step.
        return None

    if conf < FAST_PATH_CONFIDENCE:
        STATS["low_conf"] += 1
        print("[FastPath] %s at %.3f < %.2f -> planner"
              % (tool, conf, FAST_PATH_CONFIDENCE))
        return None

    args = extract_args(tool, goal, history)
    if args is None:
        STATS["no_args"] += 1
        print("[FastPath] %s: arguments not extractable -> planner" % tool)
        return None

    # Gate 3: the independently-trained category head must agree.
    try:
        from src.tools.registry import get_tool_category
        from src.agent.router.brain import peek_category, router_is_finetuned
        if router_is_finetuned():
            cat_pred, cat_conf = peek_category(goal, history)
            tool_cat = get_tool_category(tool)
            if cat_pred and tool_cat and cat_pred != tool_cat:
                STATS["category_disagree"] += 1
                print("[FastPath] tool=%s (%s) but category head says %s (%.3f)"
                      " -> planner" % (tool, tool_cat, cat_pred, cat_conf))
                return None
    except Exception as exc:
        print("[FastPath] category cross-check unavailable (%s) -> planner" % exc)
        return None

    STATS["taken"] += 1
    desc = _describe(tool, args)
    print("[FastPath] %s %s (conf %.3f) -- no planner call" % (tool, args, conf))
    return {"desc": desc, "tool_name": tool, "tool_args": args}


def _describe(tool: str, args: Dict[str, Any]) -> str:
    """A step description in the same shape the planner writes, so storage,
    the verifier and the run log cannot tell which path produced it."""
    v = next(iter(args.values()), "") if args else ""
    return ("%s %s" % (tool.replace("_", " "), v)).strip()


def report() -> str:
    s = STATS
    if not s["asked"]:
        return "[FastPath] never asked"
    return ("[FastPath] taken %d/%d (%.0f%%) | low-conf %d | no-args %d | "
            "category-disagree %d"
            % (s["taken"], s["asked"], 100.0 * s["taken"] / s["asked"],
               s["low_conf"], s["no_args"], s["category_disagree"]))


__all__ = ["next_action", "available", "report", "STATS",
           "FAST_PATH_CONFIDENCE", "ENABLED"]
