# -*- coding: utf-8 -*-
"""The router's input format — ONE definition, shared by training and inference.

Why this module exists
----------------------
`categorize_with_laya(request)` used to pass only the original request. In a
multi-step loop that question is ill-posed: for

    "open notepad, type meeting notes, then save by pressing ctrl s"

the correct category is `application` at step 1 and `interaction` at steps 2 and 3,
yet the router was asked the identical question, with the identical input, every time.
There is no single correct answer to give, so a large part of the measured 22%
zero-shot accuracy is the task formulation, not the model.

The fix is to condition on STATE: the goal plus what has already happened. That makes
the label well-defined at every step.

The format must be byte-identical in training and at inference, or the fine-tuned
checkpoint sees a distribution it was never trained on. So both import `render_state`
from here. Do not inline a second copy.

Format
------
    GOAL: organise the files in D:\\temp
    DONE:
      1. list_directory -> OK
      2. create_folder -> ERROR: directory does not exist
    NEXT:

With no history the DONE block is replaced by `DONE: (nothing yet)`, which keeps the
first step in the same shape as later ones.
"""
from typing import Any, Dict, List, Optional, Sequence

# Keep each step's outcome short. The routing decision needs to know whether a step
# worked, not what it returned; a full directory listing would crowd out the goal
# inside the encoder's token budget.
MAX_OUTCOME_CHARS = 60
MAX_GOAL_CHARS = 400
MAX_HISTORY_STEPS = 8          # mirrors config.HISTORY_WINDOW


def summarise_outcome(result: Any) -> str:
    """Collapse a tool result to `OK` or `ERROR: <short reason>`."""
    if result is None:
        return "OK"
    text = " ".join(str(result).split())
    if not text:
        return "OK"
    upper = text.upper()
    if upper.startswith("ERROR"):
        reason = text[5:].lstrip(": ").strip()
        if not reason:
            return "ERROR"
        if len(reason) > MAX_OUTCOME_CHARS:
            reason = reason[:MAX_OUTCOME_CHARS].rstrip() + "…"
        return "ERROR: " + reason
    if upper.startswith("OK"):
        return "OK"
    # Anything else: treat as success but keep a hint of what came back.
    if len(text) > MAX_OUTCOME_CHARS:
        text = text[:MAX_OUTCOME_CHARS].rstrip() + "…"
    return "OK: " + text


def render_state(goal: str, history: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    """Build the router's input text.

    Args:
        goal: the user's original request.
        history: steps already executed, oldest first. Each is a dict with at least
            `tool`, and optionally `result` and `verified`. Accepts the exact dicts
            stored in runs/<id>/steps.json.
    """
    g = " ".join(str(goal or "").split())
    if len(g) > MAX_GOAL_CHARS:
        g = g[:MAX_GOAL_CHARS].rstrip() + "…"

    lines = ["GOAL: " + g]

    steps = [s for s in (history or []) if isinstance(s, dict) and s.get("tool")]
    if not steps:
        lines.append("DONE: (nothing yet)")
    else:
        shown = steps[-MAX_HISTORY_STEPS:]
        first_num = len(steps) - len(shown) + 1
        lines.append("DONE:")
        for i, s in enumerate(shown, start=first_num):
            outcome = summarise_outcome(s.get("result"))
            # An explicit verified=False is worth surfacing even when the tool
            # returned something that looked like success, because the agent's own
            # recovery behaviour keys off it.
            if s.get("verified") is False and not outcome.startswith("ERROR"):
                outcome += " (unverified)"
            lines.append("  %d. %s -> %s" % (i, s.get("tool"), outcome))

    lines.append("NEXT:")
    return "\n".join(lines)


def append_category(state_text: str, category: str) -> str:
    """Add the chosen category to an already-rendered state (second routing layer)."""
    return "%s\nCATEGORY: %s" % (state_text, str(category or ""))


def render_state_for_tool(goal: str, history, category: str) -> str:
    """Input for the second routing layer: same state, plus the chosen category."""
    return append_category(render_state(goal, history), category)


__all__ = ["render_state", "render_state_for_tool", "append_category",
           "summarise_outcome", "MAX_OUTCOME_CHARS", "MAX_GOAL_CHARS",
           "MAX_HISTORY_STEPS"]
