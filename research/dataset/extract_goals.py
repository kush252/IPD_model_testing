# -*- coding: utf-8 -*-
"""Step 1 of the dataset pipeline: extract every distinct goal the agent has been given,
with the tool sequences it actually ran.

IMPORTANT — what this does NOT do
---------------------------------
It does not produce training labels. The agent's own `verified` flag is not a
correctness signal: nodes.py verifies file / research / email-read tools
deterministically, so `verified: true` for those means only "the call did not raise",
not "this was the right tool". Measured on these runs, tools in that group verify at
~100% while genuinely-checked GUI tools sit at 39-94%, and 28+ verified steps use a
category their goal never asked for (e.g. `what are my upcoming events` ->
`research_topic`, `organise the files` -> `read_research`).

Training on those rows would teach the router the agent's own misroutes. So this
script only reports OBSERVED behaviour; the gold labels are authored separately in
gold_sequences.py and reviewed by a human.

Output: goals_observed.json  — one entry per distinct goal:
    {goal, n_runs, run_ids, observed_sequences (with counts), results_seen}
"""
import argparse
import io
import json
import os
import sys
from collections import Counter, defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPOS = {
    "B": r"D:\Kush\2nd Year\projects\IPD_models_testing",
    "A": r"D:\Kush\2nd Year\projects\IPD",
}

TOOL_CATEGORY = {}
for _cat, _tools in {
    "browser": ["open_url", "search_browser", "get_unread_emails", "send_email",
                "wait_for_new_email", "get_upcoming_events", "create_event"],
    "application": ["open_app", "open_application_gui", "open_application_cmd"],
    "interaction": ["type_text", "press_key", "press_hotkey", "move_mouse", "click",
                    "double_click", "right_click", "get_mouse_position", "take_screenshot"],
    "research": ["research_topic", "read_research", "list_research"],
    "file_explorer": ["search_files", "move_file", "copy_file", "rename_file",
                      "list_directory", "get_all_file_names", "create_folder",
                      "organize_files", "get_file_metadata", "delete_item", "open_folder"],
}.items():
    for _t in _tools:
        TOOL_CATEGORY[_t] = _cat


def normalise_goal(goal: str) -> str:
    """Collapse trivial variations so the same task is not counted twice."""
    return " ".join(goal.strip().split()).strip().strip('"').strip()


def is_stalled(tools):
    """A run where one tool dominates >=4 steps is a loop/stall, not a solution."""
    present = [t for t in tools if t]
    if len(present) < 4:
        return False
    top = Counter(present).most_common(1)[0][1]
    return top >= max(4, len(present) * 0.5)


def load_runs(repo):
    runs_dir = os.path.join(repo, "runs")
    if not os.path.isdir(runs_dir):
        return
    for rid in sorted(os.listdir(runs_dir)):
        rd = os.path.join(runs_dir, rid)
        sp, gp = os.path.join(rd, "steps.json"), os.path.join(rd, "goal.txt")
        if not os.path.isfile(sp):
            continue
        goal = ""
        if os.path.isfile(gp):
            try:
                goal = open(gp, encoding="utf-8", errors="replace").read()
            except Exception:
                goal = ""
        try:
            steps = json.load(open(sp, encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(steps, list):
            yield rid, normalise_goal(goal), steps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(HERE, "goals_observed.json"))
    ap.add_argument("--print-all", action="store_true",
                    help="print every goal with its observed sequences")
    args = ap.parse_args()

    entries = {}
    stats = Counter()

    for tag, repo in DEFAULT_REPOS.items():
        for rid, goal, steps in load_runs(repo):
            stats["runs"] += 1
            if not goal:
                stats["runs_without_goal"] += 1
                continue
            if not steps:
                stats["runs_with_zero_steps"] += 1
                continue

            tools = [s.get("tool") for s in steps if isinstance(s, dict)]
            stalled = is_stalled(tools)
            if stalled:
                stats["stalled_runs"] += 1

            key = goal.lower()
            e = entries.setdefault(key, {
                "goal": goal,
                "n_runs": 0,
                "run_ids": [],
                "sequences": Counter(),
                "stalled_runs": 0,
                "results_seen": {},     # tool -> a short real result string
                "failures_seen": {},    # tool -> a short real ERROR string
            })
            e["n_runs"] += 1
            e["run_ids"].append("%s/%s" % (tag, rid))
            e["sequences"][" -> ".join(t or "?" for t in tools)] += 1
            if stalled:
                e["stalled_runs"] += 1

            for s in steps:
                if not isinstance(s, dict):
                    continue
                t, res = s.get("tool"), str(s.get("result", ""))
                if not t or not res:
                    continue
                short = " ".join(res.split())[:200]
                bucket = "failures_seen" if res.lstrip().upper().startswith("ERROR") \
                    else "results_seen"
                e[bucket].setdefault(t, short)
                stats["steps"] += 1

    out = []
    for key in sorted(entries):
        e = entries[key]
        seqs = [{"tools": s, "count": c} for s, c in e["sequences"].most_common()]
        out.append({
            "goal": e["goal"],
            "n_runs": e["n_runs"],
            "stalled_runs": e["stalled_runs"],
            "run_ids": e["run_ids"][:8],
            "observed_sequences": seqs,
            "results_seen": e["results_seen"],
            "failures_seen": e["failures_seen"],
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print("EXTRACTED OBSERVED BEHAVIOUR  (not labels -- see module docstring)")
    print("=" * 78)
    for k, v in stats.most_common():
        print("  %-22s %d" % (k, v))
    print("  %-22s %d" % ("distinct goals", len(out)))
    print("\nwrote %s" % args.out)

    if args.print_all:
        print()
        for i, e in enumerate(out, 1):
            flag = "  [STALLED %d/%d]" % (e["stalled_runs"], e["n_runs"]) \
                if e["stalled_runs"] else ""
            print("%2d. (%dx)%s %s" % (i, e["n_runs"], flag, e["goal"]))
            for s in e["observed_sequences"][:2]:
                print("      observed(%dx): %s" % (s["count"], s["tools"]))


if __name__ == "__main__":
    main()
