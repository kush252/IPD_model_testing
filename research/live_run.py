# -*- coding: utf-8 -*-
"""Run the agent FOR REAL on timed goals, and report where the time goes.

THIS CONTROLS THE DESKTOP. It opens applications and sends real keystrokes and
mouse clicks, which land in whatever window has focus. Do not type while it runs.

Scope limits, deliberate:
  * file operations are pointed at a scratch folder this script creates
  * no email goal is included -- sending is not something to test by accident

What it measures, per step:
    plan     time in the planner (Ollama, autoregressive -- expected bottleneck)
    route    time in the Laya router (category decision + cross-check)
    exec     time in the tool itself
    verify   time deciding whether the step worked

    ./venv/Scripts/python.exe research/live_run.py            # all goals
    ./venv/Scripts/python.exe research/live_run.py --dry       # stub the tools
    ./venv/Scripts/python.exe research/live_run.py --only 2    # just the 2-step
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRATCH = os.path.join(ROOT, "scratch_live")

# (n_steps_expected, goal). Chosen so the tools used are ones whose failure is
# visible and harmless.
GOALS = [
    (2, "open notepad and type hello world"),
    # Deliberately NOT ctrl+a / ctrl+s. If the app does not take focus in time,
    # a select-all followed by typing lands in whatever editor is in front and
    # overwrites it. `enter` is the harmless version of the same 3-step shape.
    (3, "open notepad, type meeting notes, then press enter"),
    (4, r"list the files in {scratch}, then open notepad and type done"),
]


def make_scratch():
    if not os.path.isdir(SCRATCH):
        os.makedirs(SCRATCH)
    for n in ("alpha.txt", "beta.txt", "notes.md"):
        p = os.path.join(SCRATCH, n)
        if not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("scratch file for the live agent test\n")
    print("scratch folder: %s (%d files)"
          % (SCRATCH, len(os.listdir(SCRATCH))))


def stub_tools():
    import src.tools.browser as b, src.tools.browser.email_tools as e
    import src.tools.application as a, src.tools.interaction as i
    import src.tools.research as r, src.tools.file_explorer as f
    plan = {b: ["open_url", "search_browser"],
            e: ["get_unread_emails", "send_email", "wait_for_new_email",
                "get_upcoming_events", "create_event"],
            a: ["open_app", "open_application_cmd", "open_application_gui"],
            i: ["type_text", "press_key", "press_hotkey", "move_mouse", "click",
                "double_click", "right_click", "get_mouse_position",
                "take_screenshot"],
            r: ["research_topic", "read_research", "list_research"],
            f: ["search_files", "move_file", "copy_file", "rename_file",
                "list_directory", "get_all_file_names", "create_folder",
                "organize_files", "open_folder", "get_file_metadata",
                "delete_item"]}
    for mod, names in plan.items():
        for n in names:
            if hasattr(mod, n):
                setattr(mod, n, (lambda nm: lambda *a, **k: "OK (dry)")(n))


def run(goal, graph, config):
    print("\n" + "=" * 74)
    print(" %s" % goal)
    print("=" * 74)
    state = {"request": goal, "step_count": 0, "goal_satisfied": False}
    cfg = {"recursion_limit": config.MAX_STEPS * 6 + 20}

    phase = {"plan": 0.0, "route": 0.0, "exec": 0.0, "verify": 0.0, "other": 0.0}
    NODE_PHASE = {
        "plan": "plan",
        "parse": "route", "categorize": "route", "router_crosscheck": "route",
        "browser_node": "route", "application_node": "route",
        "interaction_node": "route", "research_node": "route",
        "file_explorer_node": "route",
        "execute_tool": "exec", "email_triage_node": "exec",
        "verify": "verify", "save_step": "other", "init_run": "other",
    }

    t_wall = time.time()
    last = time.time()
    run_folder, steps, tools = None, 0, []
    for output in graph.stream(state, cfg):
        now = time.time()
        for node, upd in output.items():
            phase[NODE_PHASE.get(node, "other")] += now - last
            if node == "init_run":
                run_folder = upd.get("run_folder")
            elif node == "plan" and upd.get("selected_tool"):
                tools.append(upd["selected_tool"])
            elif node == "execute_tool":
                res = str(upd.get("tool_result", ""))[:70].replace("\n", " ")
                print("   -> %s" % res)
            elif node == "save_step":
                steps = upd.get("step_count", steps)
        last = now
    wall = time.time() - t_wall

    print("\n   steps executed : %d" % steps)
    print("   tools          : %s" % ", ".join(tools) if tools else "   tools: -")
    print("   wall clock     : %.1f s   (%.1f s per step)"
          % (wall, wall / max(1, steps)))
    print("   where it went  : plan %.1fs (%.0f%%) | route %.1fs (%.0f%%) | "
          "exec %.1fs (%.0f%%) | verify %.1fs (%.0f%%)"
          % (phase["plan"], 100 * phase["plan"] / wall,
             phase["route"], 100 * phase["route"] / wall,
             phase["exec"], 100 * phase["exec"] / wall,
             phase["verify"], 100 * phase["verify"] / wall))
    return {"goal": goal, "steps": steps, "wall": round(wall, 2),
            "per_step": round(wall / max(1, steps), 2), "tools": tools,
            "phase": {k: round(v, 2) for k, v in phase.items()},
            "run_folder": run_folder}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="stub the tools")
    ap.add_argument("--only", type=int, help="run only the N-step goal")
    args = ap.parse_args()

    make_scratch()
    if args.dry:
        stub_tools()
        print("DRY: tools stubbed, nothing will touch the desktop\n")
    else:
        print("\n*** LIVE: this will open apps and send real keystrokes. ***")
        print("*** Keystrokes go to whichever window has focus.        ***\n")

    from src.agent.graph import build_agent_graph
    from src.agent import config
    from src.agent.router.brain import router_is_finetuned

    graph = build_agent_graph()
    print("planner %s (%s) | router %s\n"
          % (config.POLICY_MODEL, config.PLANNING_MODE,
             "FINE-TUNED" if router_is_finetuned() else "stock"))

    chosen = [(n, g) for n, g in GOALS if args.only is None or n == args.only]
    results = [run(g.format(scratch=SCRATCH), graph, config) for _, g in chosen]

    print("\n" + "=" * 74)
    print(" SUMMARY")
    print("=" * 74)
    print("   %-46s %5s %7s %9s" % ("goal", "steps", "wall", "per step"))
    for r in results:
        print("   %-46s %5d %6.1fs %8.1fs"
              % (r["goal"][:46], r["steps"], r["wall"], r["per_step"]))

    tot = {k: sum(r["phase"][k] for r in results) for k in results[0]["phase"]}
    allw = sum(tot.values()) or 1.0
    print("\n   total time by phase:")
    for k in ("plan", "route", "exec", "verify", "other"):
        print("      %-8s %6.1fs  %4.0f%%" % (k, tot[k], 100 * tot[k] / allw))
    print("\n   'route' is Laya (category + cross-check). 'plan' and 'verify'")
    print("   are the Ollama SLM. If plan+verify dominate, the router is not")
    print("   the bottleneck and making it faster would not help.")

    # cross-check agreement across these runs
    n = ag = 0
    for r in results:
        p = os.path.join(r["run_folder"] or "", "router_crosscheck.jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                rec = json.loads(line)
                n += 1
                ag += bool(rec["agree"])
    if n:
        print("\n   planner/router agreement: %d/%d (%.0f%%)" % (ag, n, 100.0 * ag / n))

    out = os.path.join(HERE, "live_run_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print("\n   wrote %s" % out)


if __name__ == "__main__":
    main()
