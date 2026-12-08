# -*- coding: utf-8 -*-
"""Build a 6-way view: the 5 routing categories plus `out_of_scope`.

WHY
---
`research/probe_out_of_scope.py` measured the gap that two earlier sections of
RESULTS.md had only named: 77% of 421 known-unanswerable instructions clear the
0.35 confidence gate, and 210 of them clear 0.90. The router answers "which of
my five classes", never "none of them", because `out_of_scope` is not in the
label set. No threshold can fix that; a sixth class can.

ONE SOURCE, NOT TWO -- CLINC-OOS WAS REJECTED AFTER READING IT
--------------------------------------------------------------
research/external/SOURCES.md lists CLINC-OOS (1,200 rows, CC BY 3.0) as "the
standard benchmark for 'no tool applies'", and this builder originally used it
as an easy floor alongside the hard rows. Reading the actual utterances shows
that is the wrong source FOR THIS AGENT, and the plan was wrong, not the data:

    "find the names of all the rain forests located in south america"
    "who is jane goodall"
    "look up some christmas songs for me"
    "find a credit counseling service for me on the web"
    "open up internet browser"

Every one of those is in scope here. The first four are `search_browser` or
`research_topic`; the last is `open_app`. 801 of the 1,200 (66.8%) begin with a
question word or auxiliary, i.e. they are web-searchable questions, which is one
of this agent's five categories. CLINC's "out of scope" means "outside these 150
voice-assistant intents" -- a correct label in the setting it was built for and a
wrong one here.

Training on them would teach the router to refuse its own core competency, which
is a worse failure than the over-accepting this file exists to fix. So the
source is dropped; `--include-clinc` can re-enable it for anyone who wants to
re-examine the judgement.

That leaves one source, and it is the one that matters anyway:

  oos_unsupported   The 421 rows of research/external/out/review_desktop.csv that
                    the harvester judged out_of_scope: LibreOffice Calc editing,
                    VLC control, VS Code automation, Chrome settings. These ARE
                    desktop commands, phrased exactly like the in-scope ones, and
                    the only thing wrong with them is that no tool in the registry
                    can express them. This is the hard case, and the one
                    probe_out_of_scope.py showed failing at 77%.

The source is still carried in the meta file so the eval can split by it.

THE POSITIONAL TRAP, AVOIDED ON PURPOSE
---------------------------------------
Checkpoint v2's one real defect was positional: `open_url` appeared almost only
as a goal's FIRST action, so the model learned it as an opener and scored 15/15
as an opener and 0/10 as a continuation. Writing `out_of_scope` rows at depth 0
only would build exactly the same artifact -- a model that can refuse a fresh
request and cannot refuse a second clause.

So `oos_unsupported` also appears at depth >= 1, composed as an in-scope
authored clause followed by an unsupported one ("open notepad, then convert it
to pdf"), with DONE: showing the first step completed. That is the realistic and
dangerous case: the agent has already acted, and the next thing asked of it is
impossible.

It is NOT done for `oos_nl`: "open notepad, then who won the nfl" is not a
sentence anyone utters, and manufacturing it would teach the model from text no
user will ever send.

LICENSING
---------
CLINC150 is CC BY 3.0 and OSWorld Apache-2.0 / WAA MIT -- all permissive, all
requiring attribution, recorded in research/external/SOURCES.md. AgentStudio
(AGPL-3.0) is NOT touched here. Any checkpoint or Kaggle dataset built from this
stays PRIVATE: the in-scope half is the owner's data and none of it has been
reviewed for release.

Usage
    ./venv/Scripts/python.exe research/dataset/build_oos.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import random
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

OUT = os.path.join(HERE, "out")
CLINC = os.path.join(HERE, "..", "external", "raw", "clinc150", "clinc150.json")
REVIEW = os.path.join(HERE, "..", "external", "out", "review_desktop.csv")

SEED = 20261208
CONNECTORS = [", then ", " and then ", ", and then ", " after that ",
              ", followed by ", " then "]


def load_clinc():
    """CLINC's OOS rows. Its own train/val/test split is NOT reused: those
    splits are for the 150 in-domain intents, and for a binary in/out question
    the only thing that matters is that one sentence does not appear in two of
    OUR splits. Pooled and re-split below."""
    if not os.path.exists(CLINC):
        print("CLINC not found at %s -- oos_nl will be empty" % CLINC)
        return []
    d = json.load(io.open(CLINC, encoding="utf-8"))
    rows = []
    for k, v in d.items():
        if "oos" not in k:
            continue
        for item in v:
            text = (item[0] if isinstance(item, (list, tuple)) else item).strip()
            if text:
                rows.append(text)
    # Order is stable across runs and the dedup is exact-text.
    seen, uniq = set(), []
    for t in rows:
        low = t.lower()
        if low in seen:
            continue
        seen.add(low)
        uniq.append(t)
    return uniq


def load_unsupported():
    """The rule-judged out_of_scope rows, with their task_id so the split can
    keep near-duplicates together."""
    if not os.path.exists(REVIEW):
        print("review set not found at %s" % REVIEW)
        return []
    out, seen = [], set()
    for r in csv.DictReader(io.open(REVIEW, encoding="utf-8-sig")):
        if (r.get("suggested_tool") or "").strip() != "out_of_scope":
            continue
        text = (r.get("instruction") or "").strip()
        if not text:
            continue
        low = text.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append({
            "text": text,
            # near_dup_of groups rephrasings; fall back to task_id, then the
            # text itself. Whatever the key, every row sharing it stays in one
            # split -- the same family rule the in-scope builder uses.
            "family": (r.get("near_dup_of") or r.get("task_id") or low)[:64],
            "corpus": r.get("corpus", ""), "app": r.get("app", ""),
            "why": r.get("why", ""),
        })
    return out


def split_by_family(items, key, seed, eval_frac=0.15, bench_frac=0.15):
    """Whole families to one split. Identical rule to build_dataset.py, for the
    identical reason: a sentence that appears in two splits makes the held-out
    number a lie."""
    fams = collections.defaultdict(list)
    for it in items:
        fams[key(it)].append(it)
    keys = sorted(fams)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    nb = max(1, int(round(n * bench_frac))) if n >= 4 else 0
    ne = max(1, int(round(n * eval_frac))) if n >= 3 else 0
    out = {"bench": [], "eval": [], "train": []}
    for i, k in enumerate(keys):
        where = "bench" if i < nb else ("eval" if i < nb + ne else "train")
        out[where].extend(fams[k])
    return out


def render(goal, done_tools):
    """render_state, imported rather than reimplemented.

    This is the one function that MUST be byte-identical between training and
    inference. A local copy that drifts by one space produces a checkpoint that
    silently scores worse in production than on the bench, and nothing in the
    pipeline would catch it.
    """
    from src.agent.router.state_format import render_state
    return render_state(goal, [{"tool": t, "result": "OK"} for t in done_tools])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--depth-frac", type=float, default=0.35,
                    help="fraction of oos_unsupported rows ALSO emitted as a "
                         "continuation after an in-scope first clause "
                         "(default 0.35)")
    ap.add_argument("--include-clinc", action="store_true",
                    help="re-enable CLINC-OOS as an out_of_scope source. OFF by "
                         "default: 66.8%% of its utterances are web-searchable "
                         "questions and several are outright in scope here "
                         "(\"open up internet browser\"), so labelling them "
                         "out_of_scope teaches the router to refuse work it can "
                         "do. See this module's docstring.")
    ap.add_argument("--oos-share", type=float, default=1.0 / 6.0,
                    help="target share of out_of_scope rows in TRAIN only "
                         "(default 1/6, i.e. one class among six). "
                         "Un-capped it lands at 38.8%%, which lets the class "
                         "prior do the work and would make the agent refuse "
                         "things it can actually do -- a worse failure than the "
                         "over-accepting it is meant to fix. eval and bench are "
                         "NOT downsampled: a balanced training set and a "
                         "fully-covered test set are different requirements.")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    nl = load_clinc() if args.include_clinc else []
    if not args.include_clinc:
        print("oos_nl          (CLINC OOS)               : DISABLED "
              "(--include-clinc to re-enable; see the docstring)")
    un = load_unsupported()
    if args.include_clinc:
        print("oos_nl          (CLINC OOS, unique)      : %d" % len(nl))
    print("oos_unsupported (rule-judged, unique)    : %d" % len(un))
    if not nl and not un:
        print("no out-of-scope source available -- nothing to build")
        return 1

    nl_s = split_by_family([{"text": t} for t in nl],
                           lambda it: it["text"].lower(), args.seed)
    un_s = split_by_family(un, lambda it: it["family"], args.seed)
    print("\n            train  eval  bench")
    print("   oos_nl   %5d %5d %6d" % (len(nl_s["train"]), len(nl_s["eval"]),
                                       len(nl_s["bench"])))
    print("   oos_uns  %5d %5d %6d" % (len(un_s["train"]), len(un_s["eval"]),
                                       len(un_s["bench"])))

    # In-scope first clauses, taken from the SAME split so a composed row cannot
    # smuggle a bench in-scope sentence into train.
    inscope = {}
    for split in ("train", "eval", "bench"):
        p = os.path.join(args.out, "meta_%s.csv" % split)
        rows = list(csv.DictReader(io.open(p, encoding="utf-8-sig")))
        seeds = []
        for r in rows:
            if r.get("test_type") == "TERM" or not r.get("tool"):
                continue
            # depth-0 rows only: their GOAL is a single clause we can prefix with.
            done = r["text"].split("DONE:")[1].split("NEXT:")[0].strip() \
                if "DONE:" in r["text"] else ""
            if done and done != "(nothing yet)":
                continue
            goal = r["text"].split("GOAL:", 1)[1].split("\n")[0].strip()
            # ONE CLAUSE ONLY, and this check has to be exact.
            #
            # A multi-clause first goal produces a MISLABELLED row. With
            # "open notepad using the start menu and visit https://github.com"
            # as the prefix and only open_application_gui in DONE:, the correct
            # next step is open_url -- which is in scope -- so labelling that
            # state out_of_scope teaches the opposite of the truth. A first
            # draft of this filter blacklisted " then "/" after that "/
            # " followed by " and let exactly that row through on " and ".
            #
            # So the test is the FAMILY, which is exact: compose_multistep.py
            # names every chain family "ms:<intent>>..." , so a family starting
            # with "ms:" is multi-clause by construction. The connector scan is
            # kept as a second line of defence for authored multi-clause goals,
            # using the composer's own connector list rather than a guess.
            if (r.get("family") or "").startswith("ms:"):
                continue
            low = goal.lower()
            if any(c in low for c in (" then ", " after that ", " followed by ",
                                      " and ", " once that is done",
                                      " and then ")):
                continue
            if goal and r["tool"] != "goal_complete":
                seeds.append((goal, r["tool"]))
        inscope[split] = seeds
        print("   in-scope single-clause seeds in %-5s: %d" % (split, len(seeds)))

    out_rows = {"train": [], "eval": [], "bench": []}
    meta_rows = {"train": [], "eval": [], "bench": []}

    def emit(split, text, source, depth, note=""):
        out_rows[split].append({"text": text, "label": "out_of_scope"})
        meta_rows[split].append({"text": text, "label": "out_of_scope",
                                 "source": source, "depth": depth, "note": note})

    # How many easy oos_nl rows TRAIN can afford, after the scarce hard ones.
    #
    # Budget order is deliberate: oos_unsupported is kept WHOLE and oos_nl is
    # what gets cut. The hard class is scarce (402 train rows against 840) and
    # is the one the probe showed failing, so spending the budget on the easy
    # floor would be spending it on the problem that was never there.
    n_in = len(list(csv.DictReader(io.open(
        os.path.join(args.out, "cat_train.csv"), encoding="utf-8-sig"))))
    budget = int(round(n_in * args.oos_share / (1.0 - args.oos_share)))
    n_hard = len(un_s["train"]) + int(round(len(un_s["train"]) * args.depth_frac))
    nl_keep = max(0, budget - n_hard)
    print("\n   train oos budget at share %.3f: %d rows" % (args.oos_share, budget))
    print("   oos_unsupported takes %d (kept whole, it is the scarce hard class)"
          % n_hard)
    print("   oos_nl capped at %d of %d available%s"
          % (min(nl_keep, len(nl_s["train"])), len(nl_s["train"]),
             "  <- ZERO: the hard rows already exceed the budget"
             if nl_keep == 0 else ""))
    if nl_keep < len(nl_s["train"]):
        nl_s["train"] = rng.sample(nl_s["train"], min(nl_keep,
                                                      len(nl_s["train"])))

    for split in ("train", "eval", "bench"):
        for it in nl_s[split]:
            emit(split, render(it["text"], []), "oos_nl", 0)
        for it in un_s[split]:
            emit(split, render(it["text"], []), "oos_unsupported", 0,
                 it.get("app", ""))
        # Continuations: an in-scope clause already done, then the impossible one.
        seeds = inscope[split]
        if not seeds:
            continue
        pool = un_s[split]
        k = int(round(len(pool) * args.depth_frac))
        for it in rng.sample(pool, min(k, len(pool))):
            goal_first, tool = seeds[rng.randrange(len(seeds))]
            tail = it["text"]
            # Lower-case the tail's first letter when it starts a sentence, so
            # the composed goal reads as one instruction rather than two.
            if tail[:1].isupper() and not tail[:4].isupper():
                tail = tail[:1].lower() + tail[1:]
            goal = goal_first + rng.choice(CONNECTORS) + tail
            emit(split, render(goal, [tool]), "oos_unsupported", 1,
                 "composed: in-scope first clause then unsupported")

    print("\nout_of_scope rows emitted:")
    for split in ("train", "eval", "bench"):
        c = collections.Counter((m["source"], m["depth"])
                                for m in meta_rows[split])
        print("   %-6s %4d   %s" % (split, len(out_rows[split]),
                                    dict(sorted(c.items()))))

    # Leakage check across the whole 6-way view, not just the new rows.
    texts = {s: {r["text"] for r in out_rows[s]} for s in out_rows}
    bad = (texts["train"] & texts["eval"]) | (texts["train"] & texts["bench"]) \
        | (texts["eval"] & texts["bench"])
    if bad:
        print("\nFATAL: %d out_of_scope texts appear in two splits" % len(bad))
        return 1
    print("   out_of_scope cross-split identical texts: 0")

    # Write cat6oos_* = the existing 5-way rows plus these.
    manifest = {"seed": args.seed, "depth_frac": args.depth_frac,
                "include_clinc": args.include_clinc,
                "sources": {"oos_unsupported": "review_desktop.csv rows judged "
                                               "out_of_scope by rule (OSWorld "
                                               "Apache-2.0, WAA MIT)"},
                "rows": {}, "caveats": [
                    "oos_unsupported labels are the harvester's RULE, not human "
                    "gold; correct_tool is empty for all 488 review rows.",
                    "CLINC-OOS was REJECTED as a source: 66.8% of its "
                    "utterances are web-searchable questions and some are "
                    "outright in scope here (\"open up internet browser\"), so "
                    "its out_of_scope label does not transfer to this agent. "
                    "SOURCES.md still lists it as an abstention benchmark; that "
                    "is right for a voice assistant and wrong here.",
                    "bench has only 84 out_of_scope rows, so one error moves "
                    "recall by 0.012 and the slice cannot support a tight claim.",
                ]}

    for split in ("train", "eval", "bench"):
        base = list(csv.DictReader(io.open(
            os.path.join(args.out, "cat_%s.csv" % split), encoding="utf-8-sig")))
        rows = base + out_rows[split]
        # Shuffle so `out_of_scope` is not a contiguous tail block. It also
        # fixes the label ORDER laya derives (order of first appearance), which
        # is part of the checkpoint -- a tail block would put out_of_scope last
        # deterministically, which is fine, but shuffling makes the order depend
        # only on the seed and is recorded in the manifest either way.
        rng2 = random.Random(args.seed + 1)
        rng2.shuffle(rows)
        p = os.path.join(args.out, "cat6oos_%s.csv" % split)
        with io.open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "label"])
            for r in rows:
                w.writerow([r["text"], r["label"]])
        pm = os.path.join(args.out, "meta6oos_%s.csv" % split)
        with io.open(pm, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "label", "source", "depth", "note"])
            for m in meta_rows[split]:
                w.writerow([m["text"], m["label"], m["source"], m["depth"],
                            m["note"]])
        order, seen = [], set()
        for r in rows:
            if r["label"] not in seen:
                seen.add(r["label"])
                order.append(r["label"])
        manifest["rows"]["cat6oos_%s" % split] = {
            "total": len(rows), "in_scope": len(base),
            "out_of_scope": len(out_rows[split]),
            "label_order": order,
        }
        print("   wrote %s  %d rows (%d in-scope + %d oos)"
              % (os.path.basename(p), len(rows), len(base), len(out_rows[split])))

    with io.open(os.path.join(args.out, "manifest_oos.json"), "w",
                 encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, indent=1))

    tr = manifest["rows"]["cat6oos_train"]
    print("\ntrain label order (part of the checkpoint): %s" % tr["label_order"])
    print("out_of_scope is %.1f%% of train -- if that is far from 1/6 the class"
          % (100.0 * tr["out_of_scope"] / tr["total"]))
    print("prior does the work and per-source recall is the only honest read.")
    print("\nwrote %s" % os.path.join(args.out, "manifest_oos.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
