# -*- coding: utf-8 -*-
"""Run the whole agent graph on a goal, with every tool stubbed out.

WHY
---
`main.py` is an interactive REPL, and a live run drives the real desktop: the
planner can emit press_key or click, and those land in whatever window has focus.
That makes a live run a poor first test of *wiring*.

This exercises everything except the side effects -- real planner (LFM2.5 via
Ollama), real fine-tuned router, real graph, real cross-check, real storage --
while every tool returns a canned "OK". So it answers "does the agent reach the
router correctly, and do planner and router agree", which is the open question,
without touching a file or a window.

It is NOT a test that the tools work. Tool behaviour is unchanged by any of this.

    ./venv/Scripts/python.exe research/dryrun_agent.py "list the files in D:\\temp"
    ./venv/Scripts/python.exe research/dryrun_agent.py --goal-file goals.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# The agent prints arrows and emoji. On a cp1252 Windows console that raises
# UnicodeEncodeError from inside a graph node, which langgraph surfaces as a task
# failure -- it looks like an agent bug and is not one. main.py does the same.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Stub every tool BEFORE the graph is built ────────────────────────────────
# execute_tool_node imports these inside the function body, so the lookup happens
# at call time against the module object -- patching the module attribute here is
# enough, and nothing in src/ has to know about dry-run mode.
import src.tools.browser as _browser
import src.tools.browser.email_tools as _email
import src.tools.application as _app
import src.tools.interaction as _inter
import src.tools.research as _research
import src.tools.file_explorer as _files

CALLS = []


def _stub(name, result="OK"):
    def fn(*a, **kw):
        CALLS.append({"tool": name, "args": kw or list(a)})
        print("      [DRY RUN] %s(%s) -> not executed" % (name, kw or a))
        return result
    return fn


_PLAN = {
    _browser: ["open_url", "search_browser"],
    _email: ["get_unread_emails", "send_email", "wait_for_new_email",
             "get_upcoming_events", "create_event"],
    _app: ["open_app", "open_application_cmd", "open_application_gui"],
    _inter: ["type_text", "press_key", "press_hotkey", "move_mouse", "click",
             "double_click", "right_click", "get_mouse_position", "take_screenshot"],
    _research: ["research_topic", "read_research", "list_research"],
    _files: ["search_files", "move_file", "copy_file", "rename_file",
             "list_directory", "get_all_file_names", "create_folder",
             "organize_files", "open_folder", "get_file_metadata", "delete_item"],
}

_patched = 0
for mod, names in _PLAN.items():
    for n in names:
        if hasattr(mod, n):
            setattr(mod, n, _stub(n))
            _patched += 1
        else:
            print("WARNING: %s has no %s -- it will NOT be stubbed" % (mod.__name__, n))
print("stubbed %d tools; nothing below touches the desktop or the filesystem\n"
      % _patched)

from src.agent.graph import build_agent_graph          # noqa: E402
from src.agent import config                            # noqa: E402
from src.agent.router.brain import router_is_finetuned  # noqa: E402


def run(goal, graph):
    print("=" * 74)
    print(" GOAL: %s" % goal)
    print("=" * 74)
    state = {"request": goal, "step_count": 0, "goal_satisfied": False}
    cfg = {"recursion_limit": config.MAX_STEPS * 6 + 20}
    run_folder = None
    for output in graph.stream(state, cfg):
        for node, upd in output.items():
            if node == "init_run":
                run_folder = upd.get("run_folder")
                print("  run: %s" % upd.get("run_id"))
            elif node == "plan":
                if upd.get("current_step"):
                    print('  planned: "%s"' % upd["current_step"])
                if upd.get("selected_tool"):
                    print("     tool: %s %s" % (upd["selected_tool"],
                                                upd.get("tool_arguments") or ""))
            elif node == "categorize":
                print("     router category: %s" % upd.get("category"))
            elif node == "verify":
                print("     verified=%s goal_satisfied=%s"
                      % (upd.get("step_verified"), upd.get("goal_satisfied")))
    return run_folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goals", nargs="*")
    ap.add_argument("--goal-file")
    args = ap.parse_args()

    goals = list(args.goals)
    if args.goal_file:
        with open(args.goal_file, encoding="utf-8") as fh:
            goals += [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    if not goals:
        ap.error("give at least one goal")

    print("planner : %s (%s)" % (config.POLICY_MODEL, config.PLANNING_MODE))
    graph = build_agent_graph()
    print("router  : %s\n" % ("FINE-TUNED" if router_is_finetuned() else "stock"))

    folders = [run(g, graph) for g in goals]

    print("\n" + "=" * 74)
    print(" cross-check records from these runs")
    print("=" * 74)
    total = agree = 0
    for f in folders:
        p = os.path.join(f or "", "router_crosscheck.jsonl")
        if not (f and os.path.exists(p)):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            total += 1
            agree += bool(r["agree"])
            print("   d%d %-20s planner=%-14s router=%-14s %.3f  %s"
                  % (r["history_depth"], r["planner_tool"], r["planner_category"],
                     r["router_category"], r["router_confidence"],
                     "agree" if r["agree"] else "DISAGREE"))
    if total:
        print("\n   %d/%d agree (%.0f%%)" % (agree, total, 100.0 * agree / total))
    else:
        print("   none -- the planner emitted no registry tool, or the router is "
              "not fine-tuned")
    print("\n   %d tool call(s) intercepted, 0 executed" % len(CALLS))


if __name__ == "__main__":
    main()
