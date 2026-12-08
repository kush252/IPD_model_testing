# -*- coding: utf-8 -*-
"""How often can arguments be read out of the goal, and how often is that right?

The fast path is: Laya picks the tool -> arg_extract reads the arguments -> run
it, with no planner call. That is only safe if extraction is nearly always right
when it answers. A wrong argument types the wrong text or opens the wrong folder;
a refusal just costs a planner call.

So the two numbers are:

    coverage   how often it answers at all           (nice to have)
    precision  how often the answer is right          (the requirement)

Precision near 1.0 at modest coverage is a good result. High coverage with
imperfect precision is a bad one, and should send the tool to DEFER.

GOLD LABELS WITHOUT HAND-LABELLING
----------------------------------
build_dataset.py expands placeholders from a CLOSED vocabulary (SUBSTITUTIONS):
four apps, four directories, three queries, and so on. So for a row whose gold
tool is open_app, the correct app_name is whichever of the four known app names
appears in the clause. That recovers gold arguments mechanically, with no
judgement, for every row those placeholders produced.

Rows whose arguments were authored freehand (not placeholder-expanded) carry no
recoverable gold and are reported separately as "unscored" rather than silently
counted as passes.

    ./venv/Scripts/python.exe research/eval_arg_extract.py
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "dataset"))

from src.agent.router.arg_extract import (extract_args, clause_for_step,  # noqa
                                          NO_ARGS, DEFER, EXTRACTORS)

DATA = os.path.join(HERE, "dataset", "out")

#: Which placeholder bucket supplies each tool's argument.
ARG_SOURCE = {
    "open_app": "<APP>", "open_application_gui": "<APP>",
    "open_application_cmd": "<APP>",
    "type_text": "<TEXT>",
    "open_url": None,                 # urls are authored, not substituted
    "search_browser": "<QUERY>", "research_topic": "<TOPIC>",
    "list_directory": "<DIR>", "get_all_file_names": "<DIR>",
    "open_folder": "<DIR>", "organize_files": "<DIR>",
    "get_file_metadata": "<FILE>",
}


def main():
    from build_dataset import SUBSTITUTIONS

    rows = []
    for split in ("train", "eval", "bench"):
        for m in csv.DictReader(io.open(os.path.join(DATA, "meta_%s.csv" % split),
                                        encoding="utf-8-sig")):
            rows.append(m)
    print("rows: %d\n" % len(rows))

    stats = collections.defaultdict(
        lambda: {"n": 0, "answered": 0, "right": 0, "unscored": 0, "wrong": []})

    for m in rows:
        tool = m.get("tool", "")
        if not tool or tool == "goal_complete":
            continue
        text = m["text"]
        goal = text.split("GOAL:", 1)[-1].split("\nDONE:")[0].strip()
        done = text.split("DONE:")[1].split("NEXT:")[0].strip()
        depth = 0 if done == "(nothing yet)" else done.count("->")
        history = [{"tool": "x", "result": "OK"}] * depth

        s = stats[tool]
        s["n"] += 1
        got = extract_args(tool, goal, history)
        if got is None:
            continue
        s["answered"] += 1
        if tool in NO_ARGS:
            s["right"] += 1
            continue

        bucket = ARG_SOURCE.get(tool)
        if not bucket:
            s["unscored"] += 1
            continue
        clause = clause_for_step(goal, history)
        present = [v for v in SUBSTITUTIONS[bucket] if v.lower() in clause.lower()]
        if not present:
            s["unscored"] += 1
            continue
        gold = max(present, key=len)
        value = list(got.values())[0]
        if str(value).strip().lower() == gold.strip().lower():
            s["right"] += 1
        else:
            s["wrong"].append((clause[:58], gold, value))

    print("   %-24s %5s %9s %9s %10s %8s"
          % ("tool", "rows", "answered", "scored", "precision", "unscored"))
    tot = {"n": 0, "answered": 0, "right": 0, "scored": 0, "unscored": 0}
    for tool in sorted(stats, key=lambda t: -stats[t]["n"]):
        s = stats[tool]
        scored = s["right"] + len(s["wrong"])
        prec = (s["right"] / scored) if scored else float("nan")
        tot["n"] += s["n"]; tot["answered"] += s["answered"]
        tot["right"] += s["right"]; tot["scored"] += scored
        tot["unscored"] += s["unscored"]
        tag = ""
        if tool in DEFER:
            tag = "  (deferred by design)"
        elif scored and prec < 0.95:
            tag = "  <-- MOVE TO DEFER"
        print("   %-24s %5d %9d %9d %9s %8d%s"
              % (tool, s["n"], s["answered"], scored,
                 ("%.3f" % prec) if scored else "  -  ", s["unscored"], tag))

    cov = tot["answered"] / max(1, tot["n"])
    prec = tot["right"] / max(1, tot["scored"])
    print("\n   coverage  %d/%d = %.3f   (how often it answers)"
          % (tot["answered"], tot["n"], cov))
    print("   precision %d/%d = %.3f   (how often that answer is right)"
          % (tot["right"], tot["scored"], prec))
    print("   unscored  %d  (no closed-vocabulary gold recoverable)" % tot["unscored"])

    bad = [(t, s) for t, s in stats.items() if s["wrong"]]
    if bad:
        print("\n" + "=" * 70)
        print(" every wrong extraction")
        print("=" * 70)
        for t, s in sorted(bad, key=lambda kv: -len(kv[1]["wrong"])):
            print("\n   %s  (%d wrong)" % (t, len(s["wrong"])))
            seen = set()
            for clause, gold, value in s["wrong"]:
                key = (gold, str(value))
                if key in seen:
                    continue
                seen.add(key)
                print("      clause %-58r" % clause)
                print("         gold %-28r got %r" % (gold, value))

    print("\n   Precision is the gate. Any tool below 0.95 should be moved into")
    print("   DEFER in arg_extract.py -- a slow correct step beats a fast wrong one.")

    with io.open(os.path.join(HERE, "arg_extract_report.json"), "w",
                 encoding="utf-8") as fh:
        json.dump({"coverage": round(cov, 4), "precision": round(prec, 4),
                   "by_tool": {t: {"n": s["n"], "answered": s["answered"],
                                   "right": s["right"], "wrong": len(s["wrong"])}
                               for t, s in stats.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
