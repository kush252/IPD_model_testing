# -*- coding: utf-8 -*-
"""Decide the next action without the generative planner, when that is safe.

THE MEASUREMENT THIS IS BUILT ON
--------------------------------
From research/probe_prefix.py and research/probe_speed.py, using Ollama's own
per-request timings rather than inferring from a correlation:

    one planner call, 22 `core` tools    wall ~17 s = prompt ~9.5 s + decode ~7.5 s
    the same call, prompt already cached wall ~13.7 s = prompt 0.2 s + decode 13.4 s

and from the live run, planning is 83% of wall clock. Laya generates nothing:
one forward pass, ~0.4 s on CPU.

THIS IS THE ONLY SPEED LEVER LEFT. Five others were measured and rejected:

    smaller per-step tool list    +79% SLOWER, and 5/7 vs 6/7 correct. Given
                                  fewer tools the model generates MORE --
                                  620-687 tokens against ~100 -- hits the 512
                                  cap, returns no call, and escalates.
    flat (34) vs core (22)        +3.6%, i.e. nothing
    a stable prompt prefix        no effect: Ollama reuses the KV cache only on
                                  an EXACT prompt match, so four calls sharing
                                  an identical 34-tool prefix each paid the
                                  full ~11.6 s of prompt processing
    think=False                   output tokens 116.3 either way. Inert.
    stop sequence on </think>     -12% tokens and lost ALL SIX tool calls
    assistant prefill with a
      closed empty think block    thinking field emptied, output tokens UP
                                  (122.7 vs 116.3) -- the reasoning just moves
                                  into `content`

The thinking is intrinsic to this model, and shortening the prompt makes it
worse. So not calling the planner is the whole of the remaining speed story,
which is why the gates below are strict rather than generous.

So: ask a Laya tool head which tool comes next, read the arguments out of the
goal with arg_extract, and only call the planner when either step declines.

WHY THIS IS ALLOWED TO BE WRONG RARELY, AND MUST NEVER BE WRONG SILENTLY
------------------------------------------------------------------------
Three independent gates, all of which must pass:

  1. the tool head's confidence clears FAST_PATH_CONFIDENCE
  2. arg_extract returns arguments (it returns None when unsure; measured
     precision 1.000 at 0.608 coverage over 2,775 rows -- 1352/1352 scored
     extractions correct)
  3. the 5-way category head agrees with the tool's registry category

Gate 3 is the interesting one, and HOW MUCH it is worth depends on which tool
head is loaded:

  models/laya-router-tool-v1   trained from STOCK laya with the encoder
                               unfrozen, so it shares no weights with the
                               category head. Agreement is then genuine
                               evidence from two independent models.
  fine_tune_tool_head          the CPU fallback: a frozen category-checkpoint
                               encoder with a new head on top. The two heads
                               SHARE that encoder, so they agree partly because
                               they share representations. Gate 3 is a weaker
                               check here, and the preference order below exists
                               for exactly this reason.

On the live run the category head was confidently wrong twice; requiring both
to agree converts that from a wrong action into a planner call.

NOT YET A GATE: out_of_scope. research/probe_out_of_scope.py showed the category
head clearing its own threshold on 77% of instructions no tool can express, so
neither gate above can tell "do this" from "this cannot be done". The 6-way head
(research/kaggle/cell_oos_head.py) is the fix. That head now exists and
classifies well -- in-scope accuracy 1.0000, 0/408 false refusals, OOS recall
0.9881 -- but its confidence separation is 0.0616 against v3's 0.4270, so it
cannot be gated on confidence the way this module gates everything else, and
nodes.py has no out_of_scope branch yet. Until both are resolved the fast path
inherits that blind spot and so does the planner path.

GATE 3 IS ONLY AS GOOD AS THE CATEGORY HEAD'S WORST POSITION
------------------------------------------------------------
Gate 3 asks the 5-way category head to agree. Checkpoint v3 is 0.995 overall
and still answers mid-goal `open_url` wrong 4 times out of 5 at 0.846-0.959
confidence (research/probe_clausecount.py and RESULTS.md, "The positional
defect is not fixed -- it moved"). Those are the goals with three or more
clauses, which is where a multi-step run spends most of its steps.

That matters here in both directions:

  * a correct tool-head prediction gets REJECTED by a confidently wrong gate 3,
    so the fast path silently degrades to the planner exactly on the goals it
    would save the most time on; and
  * if the tool head shares the defect -- likely, since it is trained on the
    same composed goals -- the two can agree while both are wrong, which is the
    one failure mode three gates are supposed to make impossible.

So the v4 retrain is a PREREQUISITE for trusting this module, not a separate
accuracy errand. Do not raise the fast path's share of decisions until the
v4 bench reports a mid-goal `open_url` cell (v3's bench had zero such rows, so
its 0.995 says nothing about them).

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

#: Preference order, and the order matters for gate 3 rather than for accuracy:
#: the first is trained from stock laya so it is INDEPENDENT of the category
#: head, the second shares that head's frozen encoder. See the module docstring.
_TOOL_HEAD_DEFAULTS = ["models/laya-router-tool-v1", "fine_tune_tool_head"]
_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..")
TOOL_HEAD_DIR = os.environ.get("TOOL_HEAD") or next(
    (os.path.join(_REPO, p) for p in _TOOL_HEAD_DEFAULTS
     if os.path.exists(os.path.join(_REPO, p, "questions.json"))),
    os.path.join(_REPO, _TOOL_HEAD_DEFAULTS[0]))

_tool_router = None
_tool_spec = None
_tool_qid = None
_loaded = False

#: Counted so `report()` adds up. Every return path out of next_action()
#: increments exactly one of these, which is the only way to tell "the fast path
#: covered 20% of steps" from "the fast path was never asked".
STATS = {"asked": 0, "taken": 0, "no_head": 0, "low_conf": 0, "no_args": 0,
         "category_disagree": 0, "goal_complete": 0, "error": 0}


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
        STATS["error"] += 1
        print("[FastPath] tool head error (%s) -> planner" % exc)
        return None

    tool = ans["choice"]
    conf = float(ans.get("confidence", 0.0))

    if tool == "goal_complete":
        # Termination is not this module's decision to make. Getting it wrong
        # ends the task early, and unlike a wrong tool that is not recoverable
        # by a later step.
        STATS["goal_complete"] += 1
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
        STATS["error"] += 1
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
    deferred = (s["low_conf"] + s["no_args"] + s["category_disagree"]
                + s["goal_complete"] + s["error"])
    line = ("[FastPath] taken %d/%d (%.0f%%) | low-conf %d | no-args %d | "
            "category-disagree %d | goal_complete %d | error %d"
            % (s["taken"], s["asked"], 100.0 * s["taken"] / s["asked"],
               s["low_conf"], s["no_args"], s["category_disagree"],
               s["goal_complete"], s["error"]))
    # If these do not reconcile, a return path is not counted and the coverage
    # figure above is wrong -- say so rather than printing a tidy lie.
    if s["taken"] + deferred != s["asked"]:
        line += ("  [UNRECONCILED: taken+deferred=%d but asked=%d]"
                 % (s["taken"] + deferred, s["asked"]))
    return line


__all__ = ["next_action", "available", "report", "STATS",
           "FAST_PATH_CONFIDENCE", "ENABLED"]
