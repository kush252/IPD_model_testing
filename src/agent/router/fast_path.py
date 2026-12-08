# -*- coding: utf-8 -*-
"""Decide the next action without the generative planner, when that is safe.

THE MEASUREMENT THIS IS BUILT ON
--------------------------------
From research/probe_prefix.py and research/probe_speed.py, using Ollama's own
per-request timings rather than inferring from a correlation:

    one planner call, 22 `core` tools    wall ~17 s = prompt ~9.5 s + decode ~7.5 s
    the same call, prompt already cached wall ~13.7 s = prompt 0.2 s + decode 13.4 s

and from the live run, planning is 83% of wall clock. Laya generates nothing:
one forward pass, ~1.3 s on CPU; a full gated step measures 1.40 s warm.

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
Four gates, all of which must pass:

  0. the tool is not in NEVER_FAST -- blast radius, see below
  1. the tool head's confidence clears FAST_PATH_CONFIDENCE
  2. arg_extract returns arguments (it returns None when unsure; measured
     precision 1.000 at 0.608 coverage over 2,775 rows -- 1352/1352 scored
     extractions correct)
  3. the 5-way category head agrees with the tool's registry category

GATE 1 DOES NOT DO WHAT IT LOOKS LIKE IT DOES. It was written as a safety
mechanism on the assumption that deferring is the safe choice. It is not: the
gate does not choose between acting and not acting, it chooses between this
head and the PLANNER, and the planner errs too.

research/probe_head_vs_planner.py put the same GOAL/DONE states to both on 70
bench rows:

    tool head    67/70 (0.957)    1.40 s/step measured
    planner      38/70 (0.543)    28.9 s/step
    discordant: head right on 30, planner right on 1, exact p = 0.0000

So on this bench, every deferral is a coin-flip DOWN in accuracy as well as
~28 s of latency. Sweeping the threshold over those paired rows, the
accuracy-optimal value is 0.0 -- never defer -- and no setting beats it. A gate
that paid off would have to sit above the one row the head got wrong and the
planner right (confidence 0.7954) and below every row the head got right and
the planner wrong (lowest 0.1002). Those sets overlap, so no threshold exists.
Crediting the planner every defensible-alternative row leaves it 3-for-24
against. The threshold is kept env-tunable and the default is left strict, but
it is NOT the safety argument and must not be cited as one.

GATE 0 IS NOT THE SAFETY ARGUMENT EITHER, AND IS OFF BY DEFAULT. It was added
on the reasoning that a confidence number cannot express how much being wrong
costs -- a wrong open_url costs a browser tab, a wrong organize_files moves a
directory, a wrong press_hotkey does whatever the focused window does. That
reasoning is sound. The gate built from it was not.

Simulating the whole chain over the 677-row bench: gates 1+2+3 alone take 230
rows (34.0% coverage) at 0.9913. Gate 0 blocks 22 of those, and ALL 22 WERE
CORRECT -- 16 organize_files, 3 type_text, 2 press_hotkey, 1 press_key. It
prevented zero errors.

And it repeats the very error it was written to fix: declining returns None,
which means "use the planner", and the planner measured 0.543 against this
head's 0.957. Gate 0 therefore does not prevent a risky action, it hands the
decision to a worse decider. A gate bounds blast radius only if its fallback
is SAFER than the thing it guards.

Nor does this module create the exposure. organize_files, delete_item and
send_email were already fired unattended by the planner before the fast path
existed; src/ contains no confirmation path at all. THAT is the real hole, and
it is larger than anything the fast path introduced.

Two things that do survive from the attempt, and are worth keeping in mind:
arg_extract already declines 90.6% of keyboard-class rows, and the ~9% it
answers have the keystroke written literally in the user's own clause, so the
dangerous case -- inventing a chord -- is already refused. And the head is 6
points worse on the gated class (0.8994 vs 0.9614), because press_key,
press_hotkey and type_text are three ways to describe typing and the step
often comes from decomposing a clause like "use windows search to start
notepad", which contains no keyboard verb at all.

Gate 3 is the interesting one, and HOW MUCH it is worth depends on which tool
head is loaded:

  models/laya-router-tool-v1   trained from STOCK laya with the encoder
                               unfrozen, so it shares no weights with the
                               category head. Agreement is then genuine
                               evidence from two independent models.
  fine_tune_tool_head          DOES NOT LOAD, and should not be relied on.
                               Checked 2026-12-08: the directory holds an
                               842 MB model.safetensors but no questions.json,
                               so laya cannot construct the question spec and
                               _load() skips it -- which is why TOOL_HEAD_DIR
                               falls through to the first default even when
                               this path exists.

                               Three further things its rl_agent_config says,
                               against earlier notes here that claimed
                               otherwise. (a) epochs_completed is 1 of the 4
                               requested, so the run was interrupted. (b)
                               freeze_encoder is false and
                               fine_tuned_from_checkpoint is true: the encoder
                               was NOT frozen, it was fine-tuned onward from a
                               category checkpoint. So the two heads do not
                               share an encoder -- they share an
                               initialisation, and the weights then diverged.
                               That still makes gate 3 weaker here than with a
                               stock-trained head, but for a different reason:
                               correlated starting points, not shared weights.
                               (c) its only accuracy figure, 0.9826, is
                               labelled by its own train_report as
                               "in_sample_calibration" over 172 items with
                               is_held_out false. It is not a held-out score
                               and must not be quoted as one.

                               Do not revive it by writing a questions.json by
                               hand. The criteria list is positional -- laya
                               maps criteria to prefix slots by index -- so a
                               reconstructed order that differs from the
                               training CSV's order of first appearance
                               silently permutes every prediction.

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

#: Below this, defer. MEASURED, and the measurement says a confidence gate
#: cannot do the job it was added for -- see GATE 1 in the module docstring.
#: Kept as an env-tunable escape hatch, not as the safety argument.
FAST_PATH_CONFIDENCE = float(os.environ.get("FAST_PATH_CONFIDENCE", "0.90"))

#: GATE 0, and the only gate with a defensible safety story. A confidence
#: number cannot distinguish "wrong, costs a browser tab" from "wrong, moves
#: 200 files"; the tool name can.
#:
#: Being wrong once here is not bounded by being wrong once. organize_files
#: moves a whole directory. The keyboard tools are worse than irreversible:
#: their effect is decided by whatever window has focus, so a wrong press_hotkey
#: is not a wrong keystroke but an arbitrary action in an unknown application.
#:
#: This is not hypothetical. The head's only injection-class error on the
#: paired sample was press_hotkey -> press_key at confidence 0.7954 -- which
#: today's 0.90 threshold happens to catch, and which the accuracy-optimal
#: threshold would not. Gating the class removes the dependence on that luck.
IRREVERSIBLE = {"send_email", "delete_item", "move_file", "rename_file",
                "organize_files", "create_event"}
INJECTION = {"type_text", "press_key", "press_hotkey", "click",
             "double_click", "right_click", "move_mouse"}

#: arg_extract.DEFER already declines most of the above, for its own reason
#: (two-path operations are not inferable from one sentence). It does NOT
#: decline organize_files, type_text, press_key or press_hotkey, whose
#: arguments are perfectly extractable -- extractability was never the
#: question. Naming the policy here keeps it independent of that module's
#: argument reasoning, so neither can quietly widen the other.
NEVER_FAST = IRREVERSIBLE | INJECTION

#: OFF BY DEFAULT, because measurement did not support it. Shipping it on was
#: a mistake I made and then measured; the numbers are in RESULTS.md under
#: "Gate 0 was 22-for-0 against".
#:
#: Simulating the whole gate chain over the 677-row bench: gates 1+2+3 alone
#: take 230 rows (34.0% coverage) at 0.9913 accuracy. Gate 0 blocks 22 of
#: those 230 -- and all 22 were CORRECT. It prevented zero errors.
#:
#: The deeper problem is that gate 0 repeats the exact error it was written to
#: fix. Declining here returns None, which means "use the planner", and the
#: planner measured 0.543 against this head's 0.957. So gate 0 does not stop a
#: risky action; it hands the decision to a less reliable decider. A gate can
#: only bound blast radius if the fallback is SAFER than what it is guarding,
#: and nothing in this system currently is.
#:
#: Nor does the fast path newly create the exposure. organize_files,
#: delete_item and send_email were already fired unattended by the planner
#: before this module existed; there is no confirmation path anywhere in src/.
#: That missing path is the real safety hole, and it is bigger than anything
#: the fast path introduced -- see RESULTS.md.
#:
#: The classification above is kept because it is the basis for that work, and
#: the gate is kept behind this flag so it can be turned on deliberately.
GATE_CONSEQUENCE = os.environ.get("FAST_PATH_GATE_CONSEQUENCE",
                                  "0") not in ("0", "", "false", "False")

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
         "category_disagree": 0, "goal_complete": 0, "error": 0,
         "consequence": 0}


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

    if GATE_CONSEQUENCE and tool in NEVER_FAST:
        # Opt-in only. See GATE_CONSEQUENCE above for why this is off by
        # default: it blocked 22 correct rows and 0 wrong ones, and deferring
        # hands the decision to a less accurate model.
        STATS["consequence"] += 1
        print("[FastPath] %s is %s -> planner (conf was %.3f)"
              % (tool, "irreversible" if tool in IRREVERSIBLE else "injection",
                 conf))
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
                + s["goal_complete"] + s["error"] + s["consequence"])
    line = ("[FastPath] taken %d/%d (%.0f%%) | consequence %d | low-conf %d | "
            "no-args %d | category-disagree %d | goal_complete %d | error %d"
            % (s["taken"], s["asked"], 100.0 * s["taken"] / s["asked"],
               s["consequence"], s["low_conf"], s["no_args"],
               s["category_disagree"], s["goal_complete"], s["error"]))
    # If these do not reconcile, a return path is not counted and the coverage
    # figure above is wrong -- say so rather than printing a tidy lie.
    if s["taken"] + deferred != s["asked"]:
        line += ("  [UNRECONCILED: taken+deferred=%d but asked=%d]"
                 % (s["taken"] + deferred, s["asked"]))
    return line


__all__ = ["next_action", "available", "report", "STATS",
           "FAST_PATH_CONFIDENCE", "ENABLED",
           "NEVER_FAST", "IRREVERSIBLE", "INJECTION",
           "GATE_CONSEQUENCE"]
