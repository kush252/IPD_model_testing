# -*- coding: utf-8 -*-
"""Integration check for the fine-tuned router inside the agent.

Not a benchmark -- bench accuracy is already measured. This answers a different
question: does the agent actually reach the checkpoint, in the format it was
trained on, and does the category it returns change as history accumulates?

A router that scores 0.976 offline and is fed a bare sentence online scores
nothing useful, and nothing would raise an error. That is the failure this
catches.

    ./venv/Scripts/python.exe research/smoke_router_wiring.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent.router.brain import (categorize_with_laya, router_is_finetuned,
                                    LAYA_QUESTIONS, CATEGORY_CRITERIA)
from src.agent.router.state_format import render_state

FAIL = []


def check(label, cond, detail=""):
    print("   %-54s %s%s" % (label, "PASS" if cond else "FAIL",
                             ("  " + detail) if detail else ""))
    if not cond:
        FAIL.append(label)


print("=" * 72)
print(" 1. is the fine-tuned checkpoint actually loaded?")
print("=" * 72)
check("router_is_finetuned()", router_is_finetuned())
if not router_is_finetuned():
    print("\nThe stock Router is loaded, so nothing below tests the fine-tuned "
          "model.\nSet ROUTER_CHECKPOINT or check fine_tune_output/ exists.")
    raise SystemExit(1)

crit = LAYA_QUESTIONS["label"]["criteria"]
check("criteria is a list of bare names", isinstance(crit, list), str(crit))
check("all 5 categories present", len(crit) == 5)
check("CATEGORY_CRITERIA covers the same 5 (SLM fallback parity)",
      set(crit) == set(CATEGORY_CRITERIA),
      "missing from CATEGORY_CRITERIA: %s" % (set(crit) - set(CATEGORY_CRITERIA)))

print()
print("=" * 72)
print(" 2. does the SAME goal route differently as history grows?")
print("=" * 72)
print(" This is the whole point of state conditioning. If the category never")
print(" changes, the history is being ignored or never reaches the model.")
print()

GOAL = "open notepad, type meeting notes, then save by pressing ctrl s"
stages = [
    ([], "application"),
    ([{"tool": "open_app", "result": "OK"}], "interaction"),
    ([{"tool": "open_app", "result": "OK"},
      {"tool": "type_text", "result": "OK"}], "interaction"),
]

got = []
for hist, expected in stages:
    cat = categorize_with_laya(GOAL, goal=GOAL, history=hist)
    got.append(cat)
    print("   %d step(s) done -> %-14s (expected %s)%s"
          % (len(hist), cat, expected, "" if cat == expected else "   <-- MISMATCH"))

check("step 1 routes to application", got[0] == "application", got[0])
check("step 2 routes to interaction", got[1] == "interaction", got[1])
check("the category CHANGED with history", got[0] != got[1],
      "all stages returned %r" % got[0] if got[0] == got[1] else "")

print()
print("=" * 72)
print(" 3. the fifth class, which previously fell through to browser_node")
print("=" * 72)
for goal, expected in [
    (r"what files are in D:\temp", "file_explorer"),
    (r"organise the files in D:\Downloads", "file_explorer"),
    ("open file explorer", "application"),
]:
    cat = categorize_with_laya(goal, goal=goal, history=[])
    print("   %-42r -> %-14s (expected %s)" % (goal, cat, expected))
    if expected == "file_explorer":
        check("routes %r to file_explorer" % goal[:28], cat == "file_explorer", cat)

print()
print("=" * 72)
print(" 4. the exact text the model receives")
print("=" * 72)
print(render_state(GOAL, [{"tool": "open_app", "result": "OK"}]))
print()
print(" Must match training byte for byte. A bare sentence here means the")
print(" router is being asked a question it was never trained on.")

print()
if FAIL:
    print("%d CHECK(S) FAILED: %s" % (len(FAIL), ", ".join(FAIL)))
    sys.exit(1)
print("all checks passed -- the agent reaches the fine-tuned router correctly")
