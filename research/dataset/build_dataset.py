# -*- coding: utf-8 -*-
"""Step 2: turn gold sequences into state-conditioned training rows.

    python research/dataset/build_dataset.py --out research/dataset/out

Produces, in --out:
    cat_train.csv / cat_eval.csv / cat_bench.csv     text,label  (5 categories)
    tool_train.csv / tool_eval.csv / tool_bench.csv  text,label  (33 tools)
    manifest.json                                    counts, split, leakage check

How a row is made
-----------------
A gold sequence [t1..tn] becomes n rows. Row k shows the goal plus the steps already
done and asks for step k:

    GOAL: open notepad, type meeting notes, then save by pressing ctrl s
    DONE:
      1. open_app -> OK
    NEXT:                                            -> label: interaction / type_text

The text comes from src/agent/router/state_format.render_state — the SAME function
brain.py calls at inference. Never inline a second copy of the format here; a
train/inference mismatch would silently waste the whole training run.

Leakage
-------
Every row descends from one gold entry, which is its GOAL FAMILY. Placeholder variants
and all state-prefixes of one entry stay in one family, and families are split whole.
A row-level split would scatter near-duplicate paraphrases of the same task across
train and eval, inflating accuracy for free. The manifest asserts zero family overlap
and the build fails if any is found.
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from gold_sequences import GOLD, TOOL_CATEGORY, validate            # noqa: E402
from seeds import SEEDS                                            # noqa: E402


def _load_state_format():
    """Load state_format.py directly from its path.

    A plain `from src.agent.router.state_format import ...` executes
    src/agent/router/__init__.py, which imports brain.py and loads Laya's 2.3 GB
    checkpoint — a minute of startup and gigabytes of RAM that building a CSV has no
    use for. Loading the file by path skips the package __init__ while still using the
    one and only copy of the format, so training and inference cannot drift apart.
    """
    path = os.path.join(REPO, "src", "agent", "router", "state_format.py")
    spec = importlib.util.spec_from_file_location("_state_format", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_sf = _load_state_format()
render_state, append_category = _sf.render_state, _sf.append_category

# ── placeholder substitution: realistic values, and free variety ──────────────
# Several variants per placeholder so the model sees many surface forms of the same
# task and cannot key on one literal path. All variants of a goal stay in its family.
SUBSTITUTIONS = {
    "<DIR>": [
        r"D:\Kush\2nd Year\projects\IPD\temp",
        r"C:\Users\KUSH\Downloads",
        r"D:\Kush\notes",
        r"C:\Users\KUSH\Documents\reports",
    ],
    "<DIR2>": [
        r"D:\Kush\archive",
        r"C:\Users\KUSH\Documents\backup",
        r"D:\Kush\2nd Year\projects\IPD\sorted",
    ],
    "<FILE>": ["report.pdf", "notes.txt", "budget.xlsx", "slides.pptx"],
    "<FILE2>": ["final.pdf", "draft_v2.txt", "archive.xlsx"],
    # <APP> must hold ONLY locally-installed apps. The owner's convention is that
    # "open youtube" is open_url because no youtube app exists on this machine, so
    # putting youtube here would make "open <APP>" -> open_app contradict the
    # url_vs_app minimal pair and the dataset would be unlearnable at that point.
    "<APP>": ["notepad", "calculator", "paint", "excel"],
    # deliberately disjoint from the queries/topics used in hard_negatives.py, so
    # expansion cannot duplicate a minimal-pair sentence into a second family
    "<QUERY>": ["best laptops under 50000", "weather in mumbai",
                "python list comprehension"],
    "<TOPIC>": ["quantum computing", "solar energy storage",
                "transformer architectures"],
    "<TEXT>": ["hello world", "the meeting notes", "my address"],
    "<URL>": ["https://github.com", "https://en.wikipedia.org",
              "https://news.ycombinator.com"],
}

# ── recovery rows: the agent's REAL misroutes, as failed history ──────────────
# Each entry: if the goal contains `match`, emit an extra row whose history is the
# wrong tool failing, with the correct next action still as the label. The error
# strings are verbatim from runs/. This teaches the router to recover from the exact
# mistakes it has actually made, instead of repeating them.
#: label used for "the goal is finished". Matches the registry's own non-routable
#: tool name so a trained router's output can be fed straight into the agent loop.
TERMINAL_LABEL = "goal_complete"

#: below this many held-out rows, a per-class score is noise, not a measurement
MIN_CLASS_ROWS = 30

# ── recovery rows: the agent's REAL misroutes, as failed history ──────────────
RECOVERY = [
    {"match": ("inbox", "mail", "email"),
     "wrong": "search_files",
     "error": "ERROR: directory 'Inbox' does not exist. Use a full path such as "
              "D:\\ or D:\\Kush.",
     "why": "run 20261105_121551 ran search_files(directory='Inbox')"},
    {"match": ("organise", "organize", "tidy", "sort the files", "clean up"),
     "wrong": "read_research",
     "error": "OK: stored research 'res_001' on 'agentic AI' — characters 0-1500",
     "why": "run 20261105_120510 read stored research while organising a folder"},
    {"match": ("upcoming", "calendar", "scheduled", "meetings"),
     "wrong": "research_topic",
     "error": "OK: researched 'upcoming events' — 3 source(s) read and SAVED.",
     "why": "a 12-step run on 'what are my upcoming events' touched research tools"},
    {"match": ("search for", "google", "search the web", "search youtube"),
     "wrong": "research_topic",
     "error": "OK: researched — 3 source(s) read and SAVED.",
     "why": "run chose research_topic for a plain 'search for X' goal"},
]


def expand_placeholders(goal, max_variants):
    """Return up to max_variants concrete goals from one templated goal."""
    present = [p for p in SUBSTITUTIONS if p in goal]
    if not present:
        return [goal]
    out, n = [], max(1, max_variants)
    for i in range(n):
        g = goal
        for p in present:
            choices = SUBSTITUTIONS[p]
            g = g.replace(p, choices[i % len(choices)])
        if g not in out:
            out.append(g)
    return out


def checklist_type(entry, kind):
    """Tag a row with its CheckList test type (Ribeiro et al., ACL 2020).

    CheckList separates three kinds of behavioural test, and the distinction is what
    makes a single accuracy number interpretable:

      MFT  minimum functionality -- a simple example of one capability. Our authored
           gold/seed goals. Failing these means the capability is absent.
      INV  invariance -- a LABEL-PRESERVING perturbation. Our paraphrase bank and
           its surface transforms. Failing these means the model is keyword matching:
           it had the capability and lost it to a rewording.
      DIR  directional expectation -- a perturbation that CHANGES the expected label.
           Our minimal pairs. Failing these means the model is keyword matching in
           the other direction: it kept an answer that the wording no longer supports.

    Reporting one accuracy over all three hides exactly the failure we care about, so
    these tags are emitted alongside each split in meta_*.csv.

    Two further types are ours rather than CheckList's, because they test the
    state-conditioned formulation itself:

      REC  recovery -- the state shows a failed tool call; the right next tool differs
           from the one that failed.
      TERM termination -- every gold step is done; the right answer is to stop.
      STEP state-conditioned continuation -- a composed multi-step goal with at least
           one completed step in DONE. Tagged separately because this is the slice
           the thesis rests on and it must be reportable on its own: the trained
           checkpoint scored 0.961 with an empty DONE and 0.828 with a non-empty one
           (RESULTS.md, Finding 2), a gap that a pooled accuracy hides completely.
           Step 1 of a composed goal has an empty DONE and stays MFT, because
           nothing about it is state-conditioned.
    """
    if kind == "terminal":
        return "TERM"
    if kind == "recovery":
        return "REC"
    if kind.startswith("step") and kind != "step1":
        # Any step past the first has completed work in DONE, whoever authored the
        # goal. Conditioning this on status == "composed" (an earlier version) left
        # the owner's own 53 multi-step goals tagged MFT, which understated the slice
        # and overstated MFT -- MFT means one capability with no state.
        return "STEP"
    origin = entry.get("origin") or ""
    if origin.startswith("neg:"):
        # "neg:axis#0a" is authored; "neg:axis#0a:prefix+typo" is a transform of it
        return "DIR" if origin[4:].count(":") == 0 else "DIR_var"
    if origin.startswith("bank:"):
        return "INV" if origin[5:].count(":") == 0 else "INV_var"
    return "MFT"


def rows_for_entry(entry, family_id, max_variants, with_recovery, with_termination):
    """Emit every (text, category, tool, family, kind) row for one gold entry."""
    rows = []
    seq = entry["gold"]
    alternates = entry.get("alternates") or {}

    for goal in expand_placeholders(entry["goal"], max_variants):
        # One row per step, each conditioned on the steps before it.
        history = []
        for k, tool in enumerate(seq):
            rows.append({
                "text": render_state(goal, history),
                "category": TOOL_CATEGORY[tool],
                "tool": tool,
                "family": family_id,
                "kind": "step%d" % (k + 1),
                "alternates": ",".join(alternates.get(k, [])),
                "goal": goal,
                "done": "continue",
            })
            history = history + [{"tool": tool, "result": "OK: done", "verified": True}]

        # Termination row: every gold step is done, so the answer is "stop".
        # Skipped for `repeats` goals (one move_file per file): after a single
        # "move_file -> OK: done" the rendered state cannot say whether files remain,
        # so the question has no determinate answer and teaching one would be noise.
        if with_termination and not entry.get("repeats"):
            rows.append({
                "text": render_state(goal, history),
                "category": TERMINAL_LABEL,
                "tool": TERMINAL_LABEL,
                "family": family_id,
                "kind": "terminal",
                "alternates": "",
                "goal": goal,
                "done": "stop",
            })

        # Recovery row: a real misroute failed first; the correct action is unchanged.
        if with_recovery:
            gl = goal.lower()
            for r in RECOVERY:
                if any(m in gl for m in r["match"]) and r["wrong"] != seq[0]:
                    rows.append({
                        "text": render_state(goal, [{"tool": r["wrong"],
                                                     "result": r["error"],
                                                     "verified": False}]),
                        "category": TOOL_CATEGORY[seq[0]],
                        "tool": seq[0],
                        "family": family_id,
                        "kind": "recovery",
                        "alternates": ",".join(alternates.get(0, [])),
                        "goal": goal,
                        "done": "continue",
                    })
                    break
    return rows


def balanced_variants(entries, cap):
    """Pick a placeholder-variant count per category so classes come out even.

    Measures how many rows each category produces at one variant, then gives the
    smaller categories more expansion -- up to `cap` -- so they approach the
    largest. This buys balance with genuine path/target diversity. It cannot
    manufacture diversity that is not there, so residual skew is expected and
    reported; class_weights.json carries the remainder into training.
    """
    base = Counter()
    for e in entries:
        cat = TOOL_CATEGORY[e["gold"][0]]
        base[cat] += len(rows_for_entry(e, "x", 1, False, True))
    if not base:
        return {}
    target = max(base.values())
    out = {}
    for cat, n in base.items():
        out[cat] = max(1, min(cap, int(round(float(target) / n)))) if n else 1
    return out


def split_families(families, seed, eval_frac, bench_frac, fam_pairs=None,
                   fam_tool_pairs=None):
    """Split whole goal families, stratified by (first category, depth, transition).

    Depth is in the key because without it the split under-samples multi-step goals
    by chance: the first build put 18.4% non-empty-DONE rows in train but only 11.3%
    in bench, so the headline score was measured on an easier distribution than the
    one trained on (RESULTS.md, Finding 2). Stratifying on depth makes the
    state-conditioned share of each split match by construction instead of by luck.

    The transition tag is in the key for the same reason one level down, and it
    was added after the stratification on category alone was shown not to be
    enough. Only a handful of families carry any given cross-class transition, so
    a 70/15/15 draw over an `application`-first stratum can put every
    `application -> browser` family in bench. That is exactly what happened on the
    2026-12-08 build: adding gap chains to teach `open_url`-after-an-opener left
    3 such rows in train and 8 in bench, the opposite of the intent, and the
    failure was invisible in every split-level statistic the build already
    printed (family_overlap 0, identical_text_overlap 0, depth shares matched).

    The tag is the family's GLOBALLY RAREST transition, not all of them: keying on
    the whole set would shatter the strata into singletons, and a stratum of 1
    family gets no bench row at all (the n >= 4 / n >= 3 floors below), which
    reintroduces the same blind spot by a different route. Taking the rarest means
    the pairs most at risk of clumping are the ones that get their own stratum.

    fam_pairs is optional so existing callers and tests keep working; without it
    the behaviour is the old category+depth stratification.
    """
    rng = random.Random(seed)

    tag = {}
    if fam_pairs:
        # How many families carry each pair, to decide which is rarest.
        pair_families = Counter()
        for fid in families:
            for p in fam_pairs.get(fid, ()):
                pair_families[p] += 1
        for fid in families:
            ps = fam_pairs.get(fid) or ()
            # sorted() first so ties break deterministically, not by set order
            tag[fid] = min(sorted(ps), key=lambda p: pair_families[p]) if ps else None

    by_stratum = defaultdict(list)
    for fid, cat in families.items():
        by_stratum[(cat, tag.get(fid))].append(fid)

    train, ev, bench = set(), set(), set()
    for key, fids in sorted(by_stratum.items(), key=lambda kv: repr(kv[0])):
        fids = sorted(fids)
        rng.shuffle(fids)
        n = len(fids)
        n_bench = max(1, int(round(n * bench_frac))) if n >= 4 else 0
        n_eval = max(1, int(round(n * eval_frac))) if n >= 3 else 0
        bench.update(fids[:n_bench])
        ev.update(fids[n_bench:n_bench + n_eval])
        train.update(fids[n_bench + n_eval:])

    # ── repair: bench must never test a TOOL transition train does not show ──
    #
    # Stratifying on the rarest CLASS pair is not sufficient, and this is the
    # measured proof. On the 2026-12-08 build every class-level check passed
    # and yet:
    #
    #     open_application_gui -> open_url     train 0   eval 8   bench 8
    #     open_app             -> open_url     train 9   eval 0   bench 0
    #
    # All three launch methods are the same (application, browser) class pair,
    # so they share a stratum and the draw inside it separated them entirely.
    # Checkpoint v3 scored 1/9 on exactly those bench rows at 0.84-0.95
    # confidence. The bench was asking a question the training data never
    # answered, which is not a hard test, it is an unfair one.
    #
    # Stratifying on tool pairs instead was the obvious alternative and is
    # worse: there are far more distinct tool pairs than class pairs, so the
    # strata shatter and the n >= 4 floor silences bench coverage wholesale.
    # Repairing after the draw keeps the coarse strata and fixes the specific
    # defect, by moving whole families only -- so families are still never
    # split across sides.
    if fam_tool_pairs:
        def pairs_in(side):
            out = Counter()
            for fid in side:
                for p in fam_tool_pairs.get(fid, ()):
                    out[p] += 1
            return out

        moved = []
        for _ in range(len(bench)):          # bounded; each pass moves >= 1
            tr_p, bn_p = pairs_in(train), pairs_in(bench)
            orphan = [p for p in bn_p if tr_p[p] == 0]
            if not orphan:
                break
            # Move the bench family that covers the most orphaned pairs, so one
            # move can fix several at once.
            best, best_n = None, -1
            for fid in sorted(bench):
                n = sum(1 for p in fam_tool_pairs.get(fid, ()) if tr_p[p] == 0)
                if n > best_n:
                    best, best_n = fid, n
            if best is None or best_n <= 0:
                break
            bench.discard(best)
            train.add(best)
            moved.append((best, best_n))
        if moved:
            print("   split repair: moved %d bench famil%s to train so no tool "
                  "transition is tested without training support"
                  % (len(moved), "y" if len(moved) == 1 else "ies"))

        # The invariant, asserted rather than hoped for.
        tr_p, bn_p = pairs_in(train), pairs_in(bench)
        still = sorted(p for p in bn_p if tr_p[p] == 0)
        if still:
            print("   WARNING: %d tool transition(s) remain in bench with no "
                  "train support: %s" % (len(still), still[:6]))

    return train, ev, bench


def write_csv(path, rows, label_key, text_key="text"):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for r in rows:
            w.writerow([r[text_key], r[label_key]])
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--variants", type=int, default=3,
                    help="MAX placeholder variants per templated goal (default 3). "
                         "The actual count is chosen per category to even out class "
                         "sizes -- see balanced_variants()")
    ap.add_argument("--flat-variants", action="store_true",
                    help="use --variants for every category instead of balancing")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--bench-frac", type=float, default=0.15)
    ap.add_argument("--no-recovery", action="store_true",
                    help="skip the failed-history recovery rows")
    ap.add_argument("--no-termination", action="store_true",
                    help="skip the goal_complete rows (done_* and cat6_* become "
                         "step-only)")
    ap.add_argument("--no-multistep", action="store_true",
                    help="skip out/multistep.json (the composed multi-step goals); "
                         "without them the state-conditioned slice is ~11% of bench")
    ap.add_argument("--no-augment", action="store_true",
                    help="skip out/augmented.json (the paraphrase bank and minimal "
                         "pairs) -- use to measure what augmentation is worth")
    ap.add_argument("--include-ambiguous", action="store_true",
                    help="keep goals marked ambiguous (excluded by default)")
    args = ap.parse_args()

    aug, claims = [], {}
    if not args.no_augment:
        apath = os.path.join(HERE, "out", "augmented.json")
        cpath = os.path.join(HERE, "out", "family_claims.json")
        if os.path.exists(apath):
            with io.open(apath, encoding="utf-8") as fh:
                aug = json.load(fh)
        else:
            print("note: %s absent -- run augment.py first for paraphrase coverage"
                  % apath)
        if os.path.exists(cpath):
            with io.open(cpath, encoding="utf-8") as fh:
                claims = json.load(fh)

    multi = []
    if not args.no_multistep:
        mpath = os.path.join(HERE, "out", "multistep.json")
        if os.path.exists(mpath):
            with io.open(mpath, encoding="utf-8") as fh:
                multi = json.load(fh)
            print("loaded %d composed multi-step goals from %s"
                  % (len(multi), os.path.basename(mpath)))
        else:
            print("note: %s absent -- run compose_multistep.py for state-conditioned "
                  "coverage" % mpath)

    entries = list(GOLD) + list(SEEDS) + aug + multi
    errs, warns = validate(entries)
    if errs:
        print("Gold/seed table is invalid — fix these first:")
        for e in errs:
            print("  X " + e)
        return 1

    skipped_ambiguous = 0
    if not args.include_ambiguous:
        kept = []
        for e in entries:
            if e.get("status") == "ambiguous":
                skipped_ambiguous += 1
            else:
                kept.append(e)
        entries = kept

    # Placeholder expansion is not class-neutral: <DIR>/<FILE> goals are almost all
    # file_explorer, so a flat x3 multiplied the largest class and took it from 37%
    # to 52% of train. Spending the expansion budget where it is needed instead
    # evens the classes out using real path diversity rather than duplicate rows.
    per_cat = ({} if args.flat_variants
               else balanced_variants(entries, args.variants))
    if per_cat:
        print("placeholder variants per category (budget-balanced):")
        for c in sorted(per_cat):
            print("   %-14s x%d" % (c, per_cat[c]))
        print("")

    # ── expand placeholders FIRST, then resolve families on concrete sentences ──
    # Placeholder expansion creates sentences the authored tables never contained:
    # "open <APP>" becomes "open notepad", which already exists as a gold goal and
    # as a side of two minimal pairs. Resolving families before substitution left
    # the same sentence in three families and leaked it across splits.
    concrete = []
    for i, e in enumerate(entries):
        # An entry may name its own family so that several entries share one.
        # Augmented paraphrases of a single intent MUST share a family: otherwise
        # "tidy up <DIR>" lands in train and "declutter <DIR>" in eval, and the
        # eval score measures paraphrase memorisation instead of generalisation.
        # claims[] pulls a gold/seed goal into a minimal-pair family so that both
        # sides of the pair are split together -- see augment.py.
        base = (e.get("family")
                or claims.get(" ".join(e["goal"].lower().split()))
                or "f%03d" % i)
        cat = TOOL_CATEGORY[e["gold"][0]]
        for g in expand_placeholders(e["goal"], per_cat.get(cat, args.variants)):
            ce = dict(e)
            ce["goal"] = g
            concrete.append((ce, base))

    # One sentence, one family -- enforced by MERGING the families it appears in
    # rather than discarding the duplicate. Merging is always safe: families are
    # split whole, so a larger family can only reduce leakage, whereas discarding
    # a duplicate silently removes one side of a minimal pair.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_text, conflicts = {}, []
    for ce, base in concrete:
        find(base)
        key = " ".join(ce["goal"].lower().split())
        if key in by_text:
            prev_ce, prev_base = by_text[key]
            if prev_ce["gold"] != ce["gold"]:
                conflicts.append((ce["goal"], prev_ce["gold"], ce["gold"]))
            else:
                union(prev_base, base)
        else:
            by_text[key] = (ce, base)

    # Identical sentence, different answer: the dataset would be teaching two
    # contradictory labels for one input. No weighting or split fixes that.
    if conflicts:
        print("CONTRADICTORY LABELS after placeholder expansion:")
        for g, a, b in conflicts[:15]:
            print("   %-52s %s vs %s" % (g[:52], a, b))
        return 1

    merged = Counter()
    all_rows, families, fam_depth = [], {}, {}
    # Which cross-class transitions each family contains. Needed by
    # split_families: stratifying on first category alone let every family
    # carrying a rare transition land in the same split. Measured on the
    # 2026-12-08 build, application->browser ended up with 13 train rows before
    # the gap chains were added and 3 after, while bench had 8 -- the transition
    # the retrain existed to teach got less training signal, not more.
    fam_pairs = defaultdict(set)
    fam_tool_pairs = defaultdict(set)
    for ce, base in concrete:
        fid = find(base)
        if fid != base:
            merged[base] += 1
        # Key on the family's DEEPEST entry, not the last one seen: union-find can
        # merge a single-step family into a multi-step one, and the merged family
        # must be stratified as multi-step or the depth balance it exists to
        # guarantee is lost.
        depth = len(ce["gold"])
        prev = fam_depth.get(fid, 0)
        if depth > prev:
            fam_depth[fid] = depth
        if fid not in families or depth > prev:
            families[fid] = (TOOL_CATEGORY[ce["gold"][0]],
                             "multi" if depth > 1 else "single")
        # Union, not overwrite: a merged family carries every transition of
        # every entry folded into it, and all of them have to be represented.
        gold = ce["gold"]
        for a, b in zip(gold, gold[1:]):
            ca, cb = TOOL_CATEGORY[a], TOOL_CATEGORY[b]
            if ca != cb:
                fam_pairs[fid].add((ca, cb))
            # TOOL pairs as well as CLASS pairs. Stratifying on class pairs
            # alone put all 8 `open_application_gui -> open_url` rows in
            # eval+bench and all 9 `open_app -> open_url` rows in train: the
            # three launch methods collapse into the one (application, browser)
            # stratum, so a 70/15/15 draw inside it can separate them
            # completely. Every class-level statistic looked correct and v3
            # scored 1/9 on that bench slice.
            fam_tool_pairs[fid].add((a, b))
        new = rows_for_entry(ce, fid, 1, not args.no_recovery,
                             not args.no_termination)
        for r in new:
            r["test_type"] = checklist_type(ce, r["kind"])
            r["axis"] = ce.get("axis", "")
            r["origin"] = ce.get("origin", "")
        all_rows.extend(new)
    if merged:
        print("merged %d families that shared a sentence with another "
              "(%d entries affected)" % (len(merged), sum(merged.values())))
        print("")

    train_f, eval_f, bench_f = split_families(
        families, args.seed, args.eval_frac, args.bench_frac, fam_pairs,
        fam_tool_pairs)

    # A placeholder that no substitution table knows stays in the text verbatim,
    # and "open <APP>" is a sentence no user will ever type. 148 such rows shipped
    # once because the bank introduced <APP>/<QUERY>/<TOPIC>/<TEXT> while the table
    # only knew the four path placeholders. Fail loudly instead.
    leftover = Counter()
    for r in all_rows:
        for m in re.findall(r"<[A-Z][A-Z0-9_]*>", r["text"]):
            leftover[m] += 1
    if leftover:
        print("UNSUBSTITUTED PLACEHOLDERS in %d rows -- add them to SUBSTITUTIONS:"
              % sum(leftover.values()))
        for m, n in leftover.most_common():
            print("   %-12s %4d rows" % (m, n))
        return 1

    # Hard leakage check: a family must live in exactly one split.
    overlaps = ((train_f & eval_f) | (train_f & bench_f) | (eval_f & bench_f))
    if overlaps:
        print("LEAKAGE: families in more than one split: %s" % sorted(overlaps))
        return 1

    split_of = {}
    for f in train_f:
        split_of[f] = "train"
    for f in eval_f:
        split_of[f] = "eval"
    for f in bench_f:
        split_of[f] = "bench"

    buckets = defaultdict(list)
    for r in all_rows:
        buckets[split_of[r["family"]]].append(r)

    # Second leakage check, on the rows themselves: no identical text across splits.
    texts = {s: {r["text"] for r in rs} for s, rs in buckets.items()}
    text_overlap = 0
    for a in ("train",):
        for b in ("eval", "bench"):
            inter = texts.get(a, set()) & texts.get(b, set())
            if inter:
                text_overlap += len(inter)
                print("LEAKAGE: %d identical state texts shared by %s and %s"
                      % (len(inter), a, b))
    if text_overlap:
        return 1

    os.makedirs(args.out, exist_ok=True)
    written = {}
    for split in ("train", "eval", "bench"):
        rs = buckets.get(split, [])
        steps_only = [r for r in rs if r["kind"] != "terminal"]

        # View 1 — cat_*: 5-way routing, STEPS ONLY. Kept free of the terminal label so
        # it stays directly comparable with the zero-shot baseline measured on the
        # original 5 categories. This is the number the report compares.
        written["cat_%s" % split] = write_csv(
            os.path.join(args.out, "cat_%s.csv" % split), steps_only, "category")

        # View 2 — tool_*: which tool, given the state and the chosen category.
        tool_rows = [dict(r, text=append_category(r["text"], r["category"]))
                     for r in steps_only]
        written["tool_%s" % split] = write_csv(
            os.path.join(args.out, "tool_%s.csv" % split), tool_rows, "tool")

        # View 3 — done_*: binary termination. Its own task because the two error
        # directions cost differently — a false "stop" abandons the goal half-done,
        # a false "continue" only wastes a step — so it needs precision/recall on
        # "stop", not a single accuracy figure.
        written["done_%s" % split] = write_csv(
            os.path.join(args.out, "done_%s.csv" % split), rs, "done")

        # View 4 — cat6_*: the DEPLOYABLE head. One forward pass decides route-or-stop,
        # which is what the agent loop actually needs; two separate calls would double
        # per-step latency on CPU.
        written["cat6_%s" % split] = write_csv(
            os.path.join(args.out, "cat6_%s.csv" % split), rs, "category")

        # Sidecar — not for training. cat_*.csv must stay exactly two columns for
        # Laya's rows_from_csv, so the per-row provenance that makes a score
        # interpretable lives here, aligned by identical text.
        with open(os.path.join(args.out, "meta_%s.csv" % split), "w",
                  encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text", "category", "tool", "done", "kind", "test_type",
                        "axis", "family", "origin"])
            for r in rs:
                w.writerow([r["text"], r["category"], r["tool"], r["done"],
                            r["kind"], r.get("test_type", ""), r.get("axis", ""),
                            r["family"], r.get("origin", "")])

    manifest = {
        "seed": args.seed,
        "variants_per_templated_goal": args.variants,
        "recovery_rows": not args.no_recovery,
        "ambiguous_goals_excluded": skipped_ambiguous,
        "goal_families": {"train": len(train_f), "eval": len(eval_f),
                          "bench": len(bench_f), "total": len(families)},
        "rows": written,
        "leakage": {"family_overlap": 0, "identical_text_overlap": 0,
                    "checked": "families split whole; train vs eval/bench text compared"},
        "category_balance": {
            s: dict(Counter(r["category"] for r in buckets.get(s, [])
                            if r["kind"] != "terminal").most_common())
            for s in ("train", "eval", "bench")},
        # Families are split whole, so a category with few families gets a thin
        # held-out slice however well the split is stratified. A per-class score
        # computed on a handful of rows is noise, and quoting it as a result would
        # be the easiest way to overclaim. Any class listed here must be reported
        # from `bench` (or eval+bench pooled), never from eval alone.
        "underpowered_classes": {
            s: {c: n for c, n in Counter(
                    r["category"] for r in buckets.get(s, [])
                    if r["kind"] != "terminal").items() if n < MIN_CLASS_ROWS}
            for s in ("eval", "bench")},
        "min_class_rows_for_reporting": MIN_CLASS_ROWS,
        # CheckList test types (Ribeiro et al. 2020) + our two state-conditioned
        # types. INV and DIR are the rows that detect keyword matching; a model that
        # scores well on MFT and badly on DIR has memorised vocabulary, not meaning.
        "checklist_types": {
            s: dict(Counter(r.get("test_type", "?")
                            for r in buckets.get(s, [])).most_common())
            for s in ("train", "eval", "bench")},
        "termination_balance": {
            s: dict(Counter(r["done"] for r in buckets.get(s, [])).most_common())
            for s in ("train", "eval", "bench")},
        "repeats_goals_without_termination_row": sum(
            1 for e in entries if e.get("repeats")),
        "row_kinds": dict(Counter(r["kind"] for r in all_rows).most_common()),
        "views": {
            "cat_*": "5-way routing, steps only — comparable to the zero-shot baseline",
            "tool_*": "33-way tool choice, given state + category",
            "done_*": "binary continue/stop — report precision/recall on 'stop'",
            "cat6_*": "6-way route-or-stop — the deployable single-pass head",
        },
        "state_format": "src/agent/router/state_format.render_state",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("DATASET BUILT  ->  %s" % args.out)
    print("=" * 72)
    print(json.dumps(manifest, indent=2))
    if warns:
        print("\nwarnings (%d):" % len(warns))
        for w in warns:
            print("  ! " + w)
    print("\n--- one sample row per kind ---")
    seen = set()
    for r in all_rows:
        if r["kind"] in seen:
            continue
        seen.add(r["kind"])
        print("\n[%s]  split=%s  ->  category=%s  tool=%s"
              % (r["kind"], split_of[r["family"]], r["category"], r["tool"]))
        print(r["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
