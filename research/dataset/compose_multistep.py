# -*- coding: utf-8 -*-
"""Compose multi-step goals from the single-tool paraphrase bank.

WHY THIS EXISTS
---------------
The trained router scores 0.961 when `DONE:` is empty and 0.828 when it is not, and
only 11.3% of bench rows carry any execution history (RESULTS.md, Finding 2). State
conditioning is the project's thesis and it was the least-tested thing in the dataset.

The cause was structural. `build_dataset.py` already emits one row per step with
cumulative history -- but all 888 augmented entries are single-tool, so they can only
ever produce empty-DONE rows. Every multi-step row in the dataset descended from 53
hand-written goals.

This composes new multi-step goals from material that already exists: 33 intents, each
with a tool anchor and 4-12 authored phrasings.

WHERE THE CHAINS COME FROM, AND WHY NOT FROM FREE COMPOSITION
-------------------------------------------------------------
The first version of this script enumerated all valid intent chains and selected them
to maximise transition coverage. It produced sentences like

    "wait until a new email arrives and copy <FILE> to <DIR2>"
    "list only the files in <DIR>, not the folders then where is my mouse"

which no user would ever say. Maximising coverage selects, by construction, the
*least* natural chains -- and a router trained on arbitrary concatenations learns to
route arbitrary concatenations. That version was discarded.

Chains here are **walks over the transition graph the owner actually authored** -- the
29 tool-to-tool transitions mined from the 53 real multi-step goals in
`gold_sequences.py` and `seeds.py`. Those 53 goals are evidence of what a real desktop
instruction looks like; the phrasings are what get varied, not the workflow shape.

The authored set is closed under **within-class substitution**: where the owner wrote
`open_app -> type_text`, `open_application_cmd -> type_text` is equally coherent,
because the three launch intents are alternatives for the same action -- that is
precisely what the `launch_method` minimal-pair axis asserts. Classes are listed in
`INTERCHANGEABLE` below. Nothing outside those classes is invented.

THE FAMILY / LEAKAGE RULE, STATED HONESTLY
------------------------------------------
A family is one intent chain, so every row of a composed goal -- all its step
prefixes, its terminal row, and all its placeholder variants -- stays in one split.
No composed sentence can appear in two splits.

**Transitions do recur across splits, and that is a real limitation.** Only ~29
coherent desktop transitions exist, so holding each one out would cap the dataset at
29 families and leave most of them untrained. The held-out unit is therefore the goal
family and its phrasings, not the transition.

What that does and does not support:
  * supported: "the router handles execution history it has not seen for this goal"
  * NOT supported: "the router generalises to unseen tool transitions"
The second claim needs a transition-level holdout, which `--holdout-transitions`
builds as a separate small probe set rather than pretending the main split provides it.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paraphrase_bank import ANCHORS, BANK                             # noqa: E402
from gold_sequences import GOLD, TOOL_CATEGORY                        # noqa: E402
from seeds import SEEDS                                               # noqa: E402

SEED = 20261206

# Intents the owner treats as alternatives for the same action. Substituting within a
# class preserves coherence; this is the same claim the launch_method axis makes.
INTERCHANGEABLE = [
    # Genuine alternatives for one action: substituting preserves coherence.
    {"launch_app", "launch_via_cmd", "launch_via_menu"},    # the launch_method axis
    {"move_one", "copy_one", "rename_one", "delete_one"},   # do-something-to-this-file
    {"list_folder", "files_only"},                          # the all_vs_files_only axis
    {"key_combo", "single_key"},
    {"left_click", "dbl_click", "ctx_click"},
    {"read_mail", "await_mail"},
    {"send_mail", "make_event"},                            # alternative continuations
]
# NOT a class, though an earlier version had it as one: find_file / list_folder /
# show_folder / files_only are four DIFFERENT actions (search by name, enumerate,
# reveal in explorer, filenames only), not alternatives. Treating them as one class
# closed the graph into a complete subgraph and produced chains like
#   "list only the files in <DIR> then list the files in <DIR> then find <FILE> ..."
# -- four listing operations in a row, which nobody says.

# Never in one chain, with the reason.
MUTEX = [
    ({"web_search", "research_new"},
     "search_vs_research is the trained model's weakest axis (0.500) and an unsettled "
     "labelling convention; composite sentences would blur it further"),
]

# Beyond MUTEX: two intents from the SAME interchangeable class may not co-occur,
# because they are alternatives and doing both in sequence is redundant -- with one
# exception. If the owner actually authored that within-class transition it stays
# legal, because a real instruction beats a general rule. That exception is what keeps
#   press_hotkey -> press_key   ("press ctrl s, then press enter" -- save, confirm)
#   search_files -> list_directory  ("what all is there inside the KUSH folder in D")
# while still killing the synthetic near-synonym chains.

# An intent that presupposes a focused window cannot OPEN a chain: "press ctrl s,
# then press enter, then open <APP>" is not an instruction anyone gives. An earlier
# version dropped this check and generated exactly that.
NEEDS_WINDOW = {"type_something", "key_combo", "single_key", "left_click",
                "dbl_click", "ctx_click"}
NEEDS_PRIOR = {"research_read": {"research_new"}}


def can_open(intent):
    return intent not in NEEDS_WINDOW and intent not in NEEDS_PRIOR


def prereq_ok(chain):
    """Every NEEDS_PRIOR intent has its prerequisite earlier in the chain."""
    for i, c in enumerate(chain):
        need = NEEDS_PRIOR.get(c)
        if need and not (need & set(chain[:i])):
            return False
    return True


CONNECTORS = [" then ", ", then ", " and then ", ", and then ", " after that ",
              ", followed by ", " and ", ", once that is done "]


def tool_to_intent():
    m = {}
    for intent, seq in ANCHORS.items():
        if len(seq) == 1:
            m.setdefault(seq[0], intent)
    return m


def class_of(intent):
    for c in INTERCHANGEABLE:
        if intent in c:
            return c
    return {intent}


def authored_transitions():
    """The tool-level transitions the owner actually wrote, as intent pairs."""
    t2i = tool_to_intent()
    raw = Counter()
    for e in list(GOLD) + list(SEEDS):
        g = e["gold"]
        for i in range(len(g) - 1):
            raw[(g[i], g[i + 1])] += 1
    pairs, skipped = set(), []
    for (a, b), _ in raw.items():
        ia, ib = t2i.get(a), t2i.get(b)
        if ia and ib:
            pairs.add((ia, ib))
        else:
            skipped.append((a, b))
    return pairs, raw, skipped


# ── Transitions added because the model demonstrably fails on them ──────────
# Everything above is mined from sequences the owner wrote. These are not: each
# one is here because a trained checkpoint got it wrong on held-out bench rows
# or in a real desktop run, and the cause was traced to the shape being absent
# from training.
#
# They are kept separate from authored_transitions() so the distinction stays
# visible. Mining says "a person wrote this"; this table says "the model needs
# this". Both are legitimate reasons for a transition to exist, but they are not
# the same claim and should not be silently merged.
#
# Evidence for each is recorded in research/RESULTS.md.
GAP_TRANSITIONS = {
    # 7 of the 10 bench errors, 6 of them at confidence 0.90-0.94. After an
    # opener or a web search the model answered `interaction` even when the goal
    # said to visit a URL, because training showed interaction following
    # open_application_cmd 46 times out of 46 and open_url never.
    ("launch_app", "visit_site"),
    ("launch_via_cmd", "visit_site"),
    ("launch_via_menu", "visit_site"),
    ("web_search", "visit_site"),

    # Live desktop run, 2026-12-08. Goal: "list the files in <DIR>, then open
    # notepad and type done". After list_directory the router stayed on
    # file_explorer at 0.943 and 0.926 while the planner correctly moved on.
    # Nothing in training moved OUT of a file listing into another category.
    ("list_folder", "launch_app"),
    ("files_only", "launch_app"),
    ("find_file", "launch_app"),
    ("list_folder", "web_search"),
    ("show_folder", "launch_app"),

    # The same defect in the other direction: a chain that begins elsewhere and
    # ends in a file operation. Without these the fix would only teach the model
    # to leave file_explorer, not to enter it mid-chain.
    ("launch_app", "list_folder"),
    ("web_search", "list_folder"),
    ("screenshot", "list_folder"),

    # Mid-goal starvation, found 2026-12-08 in the v3 checkpoint. v3 fixed
    # visit_site as a FINAL step (open_url continuation 0.000 -> 0.900) and left
    # it at 2 train rows / 0 bench rows as a MIDDLE step. A 4-arm probe scored
    # mid-goal open_url 1/5 while well-covered tools scored 5/5 in the same goal
    # shape, and the 4 failures sat at 0.846-0.959 confidence -- above the 0.35
    # gate, so answered wrong rather than escalated.
    #
    # The cause was the graph, not the sampling: visit_site had exactly ONE
    # out-edge (screenshot), so the only mid-goal shape it could occupy was
    # "... -> visit_site -> screenshot", 4 placements in a 449-chain
    # enumeration. research_new had one out-edge and ZERO mid-goal placements,
    # which is the whole of the research_topic continuation gap.
    #
    # An intent with one out-edge is a near-sink, and a near-sink can only be
    # learned at the position its single edge puts it in. These edges are what a
    # person actually does next after landing on a page or finishing a lookup.
    ("visit_site", "type_something"),
    ("visit_site", "key_combo"),
    ("visit_site", "single_key"),
    ("visit_site", "launch_app"),
    ("visit_site", "list_folder"),
    ("research_new", "launch_app"),
    ("research_new", "visit_site"),
    ("research_new", "screenshot"),
    ("research_new", "type_something"),
    ("research_read", "launch_app"),
    ("research_read", "visit_site"),

    # IN-edges. The first pass here added out-edges only, which fixed visit_site
    # (mid-goal train rows 2 -> 40) and did nothing at all for research_new:
    # its in-degree was ZERO, so no out-edge can make it anything but the first
    # step. Its opener count went 24 -> 110 and its mid-goal count stayed 0.
    #
    # The obvious predecessor, web_search -> research_new, is NOT added: MUTEX
    # forbids those two co-occurring on purpose, because search_vs_research is
    # the weakest measured axis (0.500) on an unsettled labelling convention,
    # and a composite sentence would blur it further. Going through an app
    # launch instead gets research_new a middle position without touching that.
    # "open word, then research quantum computing, and write a summary" is the
    # mirror of a goal already in the bench.
    ("launch_app", "research_new"),

    # show_folder had in-degree 1 and 4 mid-goal placements in the enumeration.
    # That is too few to split: the mid-share quota pulled all 4 into bench and
    # left train with none, i.e. the bench tested a shape training never showed
    # -- the blind spot in reverse. These widen the pool so the family split can
    # put some on each side.
    ("web_search", "show_folder"),
    ("screenshot", "show_folder"),
}

# Intents measured as starved mid-goal, with their train/bench MIDDLE counts in
# the v3 build. --mid-share reserves part of each length bucket for chains that
# place one of these in a middle position, for the same reason --gap-share
# exists: adding an edge to the graph is not the same as putting it in the data.
MID_STARVED = {
    "visit_site":    (2, 0),     # open_url
    "research_new":  (0, 0),     # research_topic
    "research_read": (19, 4),    # read_research -- listed to keep it from decaying
    "show_folder":   (0, 0),
    "make_folder":   (0, 0),
}


def uses_mid_starved(chain):
    """True if the chain places a starved intent anywhere but first or last.

    Length-2 chains can never satisfy this, by definition -- every step is
    either first or last. The quota is therefore only applied to L >= 3.
    """
    return any(x in MID_STARVED for x in chain[1:-1])


def uses_gap(chain, gap_edges=None):
    """True if any consecutive pair in the chain is a gap edge.

    gap_edges defaults to the raw table, but main() passes the CLOSED set --
    testing against the raw table would class a chain built from a closure
    variant (list_folder -> launch_via_cmd) as a non-gap chain and defeat the
    quota that exists to keep those chains in the data.
    """
    g = GAP_TRANSITIONS if gap_edges is None else gap_edges
    return any((a, b) in g for a, b in zip(chain, chain[1:]))


def close_under_substitution(pairs):
    out = set()
    for a, b in pairs:
        for aa in class_of(a):
            for bb in class_of(b):
                if aa != bb:
                    out.add((aa, bb))
    return out


def mutex_ok(chain, authored=frozenset()):
    for group, _ in MUTEX:
        if sum(1 for c in chain if c in group) > 1:
            return False
    for i in range(len(chain)):
        for j in range(i + 1, len(chain)):
            a, b = chain[i], chain[j]
            if class_of(a) is not class_of(b) and class_of(a) != class_of(b):
                continue
            if len(class_of(a)) == 1:
                continue
            # same interchangeable class: legal only as an authored adjacent pair
            if not (j == i + 1 and (a, b) in authored):
                return False
    return True


def walks(edges, max_len, authored=frozenset()):
    """Every walk of length 2..max_len over the transition graph, no repeated intent."""
    nxt = defaultdict(set)
    for a, b in edges:
        nxt[a].add(b)
    out = []

    def rec(chain):
        if len(chain) >= 2 and prereq_ok(chain):
            out.append(tuple(chain))
        if len(chain) == max_len:
            return
        for b in sorted(nxt[chain[-1]]):
            if b in chain:
                continue
            cand = chain + [b]
            if mutex_ok(cand, authored):
                rec(cand)

    for a in sorted(nxt):
        if can_open(a):
            rec([a])
    return out


def authored_sequences(min_len, authored_pairs):
    """Intent chains taken WHOLE from the owner's real goals, length >= min_len.

    Why depth is not synthesised: a walk whose every edge is authored can still drift
    across unrelated workflows once it gets long. An earlier version produced

      "do i have anything scheduled tomorrow and open <APP>, once that is done push
       the down arrow and look <QUERY> up on the web, then open <URL>"

    -- five real transitions, one incoherent instruction. Coherence is a property of
    the whole walk, not of its edges, and the only reliable source of coherent deep
    sequences is the 53 goals a person actually wrote. So depth 2-3 is composed freely
    and depth 4+ re-phrases real sequences, closed under within-class substitution.
    """
    t2i = tool_to_intent()
    out = set()
    for e in list(GOLD) + list(SEEDS):
        seq = e["gold"]
        if len(seq) < min_len:
            continue
        chain = [t2i.get(t) for t in seq]
        if any(c is None for c in chain):
            continue
        if len(set(chain)) != len(chain):
            continue                       # repeats a tool; our no-repeat rule
        # close under within-class substitution, position by position
        opts = [sorted(class_of(c)) for c in chain]
        def rec(i, acc):
            if i == len(opts):
                t = tuple(acc)
                if len(set(t)) == len(t) and mutex_ok(t, authored_pairs)                         and can_open(t[0]) and prereq_ok(t):
                    out.add(t)
                return
            for o in opts[i]:
                rec(i + 1, acc + [o])
        rec(0, [])
    return sorted(out)


def compose_goal(chain, rng, phrase_idx):
    parts = []
    for intent in chain:
        opts = BANK[intent]
        parts.append(opts[phrase_idx[intent] % len(opts)])
        phrase_idx[intent] += 1
    text = parts[0]
    for p in parts[1:]:
        text += rng.choice(CONNECTORS) + p
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=5,
                    help="longest chain (default 5, matching the authored goals)")
    ap.add_argument("--max-families", type=int, default=160)
    ap.add_argument("--gap-per-family", type=int, default=4,
                    help="phrasings per chain for chains using a gap edge "
                         "(default 4; --per-family applies to the rest)")
    ap.add_argument("--no-close-gap", dest="close_gap", action="store_false",
                    help="do not close GAP_TRANSITIONS over the "
                         "interchangeable classes (pre-2026-12-08 behaviour)")
    ap.add_argument("--min-per-gap-edge", type=int, default=3,
                    help="every gap edge must be carried by at least this many "
                         "kept chains, so the transition yields enough goal "
                         "families to appear on BOTH sides of the split "
                         "(default 3; 0 disables)")
    ap.add_argument("--mid-share", type=float, default=0.35,
                    help="share of each length-3+ bucket reserved for chains "
                         "that place a MID_STARVED intent in a middle position "
                         "(default 0.35; 0 disables)")
    ap.add_argument("--gap-share", type=float, default=0.5,
                    help="fraction of each length quota reserved for chains that "
                         "use a GAP_TRANSITIONS edge (default 0.5). 0.0 reproduces "
                         "the pre-2026-12-08 behaviour, where the gap edges were "
                         "in the graph but sampled away to a few percent of rows.")
    ap.add_argument("--holdout-transitions", default="",
                    help="comma-separated intent pairs like 'launch_app>type_something' "
                         "to EXCLUDE from the main set and emit as a probe file")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "multistep.json"))
    args = ap.parse_args()

    rng = random.Random(SEED)
    authored, raw, skipped = authored_transitions()
    print("authored tool transitions   : %d" % len(raw))
    print("   as intent pairs          : %d" % len(authored))
    if skipped:
        print("   unmapped (multi-tool anchor): %s" % skipped[:4])
    edges = close_under_substitution(authored)
    print("after within-class closure  : %d transitions" % len(edges))

    # Gap transitions ARE closed over the interchangeable classes, reversing an
    # earlier decision in this file. The earlier reasoning was that closure
    # "would invent shapes no measurement asked for". Two things make that wrong
    # for this table specifically:
    #
    #  1. The table is already half-closed by hand. (launch_app, visit_site) is
    #     written out three times, once per opener, and (.., launch_app) four
    #     times once per listing verb. So the source side was closed manually and
    #     the target side was not -- an inconsistency, not a principle.
    #
    #  2. The element that varies under closure here is the METHOD axis
    #     (launch_method: app/cmd/menu; all_vs_files_only: list/files-only), not
    #     the intent. "list the files in D then open notepad" and "list the files
    #     in D then open notepad via cmd" are the same instruction, and
    #     launch_method is an axis the bench's own minimal pairs already test.
    #     Closure here generates those pairs instead of inventing new intents.
    #
    # It matters because without it there are 12 gap edges, hence exactly 12
    # length-2 gap chains -- one per edge -- and deep chains come from
    # authored_sequences and contain none. With --gap-share 0.5 the composer
    # asked for 36 length-2 gap chains and could only supply 12. 12 edges is too
    # few to put a transition in train AND measure it in bench.
    #
    # --no-close-gap restores the old behaviour.
    gap_edges = (close_under_substitution(GAP_TRANSITIONS) | GAP_TRANSITIONS
                 if args.close_gap else set(GAP_TRANSITIONS))
    print("gap table                   : %d authored -> %d after closure"
          % (len(GAP_TRANSITIONS), len(gap_edges)))
    new_edges = gap_edges - edges
    edges = edges | gap_edges
    print("gap transitions added       : %d new (%d already present)"
          % (len(new_edges), len(gap_edges) - len(new_edges)))
    for a, b in sorted(new_edges):
        print("     + %s -> %s" % (a, b))

    held = set()
    for s in filter(None, (x.strip() for x in args.holdout_transitions.split(","))):
        a, _, b = s.partition(">")
        held.add((a, b))
    if held:
        missing = held - edges
        if missing:
            print("FATAL: holdout transitions not in the graph: %s" % sorted(missing))
            return 1
        edges = edges - held
        print("held out for the probe set  : %s" % sorted(held))

    # Depth 2-3: composed freely over the authored transition graph.
    # Depth 4+:  taken whole from real authored sequences (see authored_sequences).
    shallow = [c for c in walks(edges, 3, authored) if mutex_ok(c, authored)]
    deep = [c for c in authored_sequences(4, authored) if len(c) <= args.max_len]
    print("shallow chains (len 2-3) composed : %d" % len(shallow))
    print("deep chains (len 4+) from authored sequences: %d" % len(deep))
    chains = shallow + deep
    rng.shuffle(chains)

    # Match the LENGTH DISTRIBUTION of the owner's own authored multi-step goals
    # rather than taking the longest N. An all-4-step set would be unrepresentative:
    # real instructions are mostly two actions. Depth is still covered, because a
    # single 4-chain already yields DONE depths 0,1,2,3 plus its terminal row.
    want = Counter(len(e["gold"]) for e in list(GOLD) + list(SEEDS)
                   if len(e["gold"]) > 1)
    tot = float(sum(want.values()))
    by_len = defaultdict(list)
    for c in chains:
        by_len[len(c)].append(c)
    # Within each length bucket, reserve a share of the quota for chains that use
    # at least one gap edge.
    #
    # Without this the gap transitions were added to the graph and then almost
    # entirely sampled away: they are 13 edges out of several hundred, so chains
    # containing one are a few percent of the enumeration and `by_len[L][:quota]`
    # over a shuffled list keeps them at that few percent. The 2026-12-08 build
    # is the proof -- after adding the gap table, `application -> browser` had 11
    # train rows against 4 in bench, and before the split fix it had 3 against 8.
    # Adding an edge to the graph is not the same as putting it in the data.
    #
    # Deliberately over-represented rather than merely present: the authored
    # transitions already score 0.98+, and the gap ones are the measured failure.
    # This DOES skew the transition distribution away from the authored mix, which
    # is a real cost -- it is why the SAME-class slice is reported next to the GAP
    # slice in the eval, so a gain here that was paid for there is visible.
    # ── pass 1: a floor of kept chains per gap edge ──────────────────────────
    #
    # --gap-share got gap chains into the data; it did not get EACH gap edge
    # into the data. On the previous build the enumeration carried 15 chains
    # with `launch_via_menu -> visit_site` and the length quotas kept 2 of
    # them, so the transition had two goal families. Two families cannot be put
    # on both sides of a 70/15/15 draw, so it landed entirely in eval+bench,
    # training saw none of it, and checkpoints v3 and v4 both scored 0/8 on
    # exactly those bench rows.
    #
    # Every gap edge has at least 12 chains available, so this floor is cheap.
    # It costs length mix: the floor prefers short chains, because a length-2
    # chain carries one edge and spends one slot. The mix is reported below so
    # the skew is visible rather than silent.
    floor = []
    edge_short = {}
    if args.min_per_gap_edge > 0:
        have = Counter()
        for e in sorted(gap_edges):
            pool = [c for c in chains
                    if (e in zip(c, c[1:])) and c not in floor]
            # shortest first: a shorter chain spends less of the budget and is
            # less likely to drift incoherently (see authored_sequences)
            pool.sort(key=lambda c: (len(c), c))
            # NOT named `want`: that is the authored length-mix Counter in
            # this same function, and shadowing it made the length quota loop
            # raise TypeError on an int.
            want_e = args.min_per_gap_edge - have[e]
            take = pool[:max(0, want_e)]
            for c in take:
                floor.append(c)
                for p in zip(c, c[1:]):
                    if p in gap_edges:
                        have[p] += 1
            if have[e] < args.min_per_gap_edge:
                edge_short[e] = (have[e], args.min_per_gap_edge)
        print("per-edge floor              : %d chains cover %d/%d gap edges "
              "at >= %d each"
              % (len(floor), sum(1 for e in gap_edges
                                 if have[e] >= args.min_per_gap_edge),
                 len(gap_edges), args.min_per_gap_edge))
        if edge_short:
            print("   edges below the floor (have, wanted): %s"
                  % {("%s>%s" % k): v for k, v in list(edge_short.items())[:6]})

    chains, shortfall, gap_short, mid_short = list(floor), {}, {}, {}
    for L in sorted(want):
        if L > args.max_len:
            continue
        quota = int(round(args.max_families * want[L] / tot))
        _taken = set(chains)
        pool_gap = [c for c in by_len[L]
                    if uses_gap(c, gap_edges) and c not in _taken]
        pool_rest = [c for c in by_len[L]
                     if not uses_gap(c, gap_edges) and c not in _taken]
        quota = max(0, quota - sum(1 for c in chains if len(c) == L))
        want_gap = int(round(quota * args.gap_share))

        # Reserve the mid-starved share FIRST, out of the gap pool where
        # possible, so the two quotas compose instead of competing. A chain like
        # web_search -> visit_site -> screenshot is both a gap chain and a
        # mid-starved chain; spending one budget on it should not cost the other.
        # L < 3 is skipped because a 2-chain has no middle position to fill.
        want_mid = int(round(quota * args.mid_share)) if L >= 3 else 0
        if want_mid:
            mid_gap = [c for c in pool_gap if uses_mid_starved(c)]
            mid_rest = [c for c in pool_rest if uses_mid_starved(c)]
            got_mid = (mid_gap + mid_rest)[:want_mid]
            if len(got_mid) < want_mid:
                mid_short[L] = (len(got_mid), want_mid)
            taken = set(got_mid)
            pool_gap = [c for c in pool_gap if c not in taken]
            pool_rest = [c for c in pool_rest if c not in taken]
            want_gap = max(0, want_gap - sum(1 for c in got_mid
                                             if uses_gap(c, gap_edges)))
        else:
            got_mid = []

        got_gap = pool_gap[:want_gap]
        if len(got_gap) < want_gap:
            gap_short[L] = (len(got_gap), want_gap)
        got = got_mid + got_gap + pool_rest[:quota - len(got_mid) - len(got_gap)]
        chains.extend(got)
        if len(got) < quota:
            shortfall[L] = (len(got), quota)
    if gap_short:
        print("   gap-chain shortfall by length (have, wanted): %s" % gap_short)
    if mid_short:
        print("   mid-starved shortfall by length (have, wanted): %s" % mid_short)
    print("authored length mix        : %s (target for the composed set)"
          % dict(sorted(want.items())))
    if shortfall:
        print("   shortfall (graph has no more chains of that length): %s" % shortfall)
    print("   chains containing a gap edge: %d of %d kept (%.0f%%)"
          % (sum(1 for c in chains if uses_gap(c, gap_edges)), len(chains),
             100.0 * sum(1 for c in chains if uses_gap(c, gap_edges)) / max(1, len(chains))))

    print("chains kept                 : %d   (by length: %s)"
          % (len(chains), dict(sorted(Counter(len(c) for c in chains).items()))))

    phrase_idx = Counter()
    entries, seen = [], set()
    for ch in chains:
        fam = "ms:" + ">".join(ch)
        gold = [ANCHORS[i][0] for i in ch]
        # More phrasings for gap chains. The number of gap FAMILIES is capped by
        # the graph (28 edges, so 28 length-2 chains and no deep ones), and the
        # split is by family, so a pair carried by 3 families gets roughly 2
        # train / 1 bench no matter how the draw goes. Phrasings are the only
        # lever left that does not touch the leakage guarantee: they stay inside
        # one family, so they cannot cross splits, and the paraphrase bank has
        # 4-8 wordings for every intent in the gap table (visit_site has 7).
        #
        # This buys surface variety for a transition, not more transitions. It
        # will NOT fix a pair the graph can only express three ways --
        # application -> browser is the case to watch, since visit_site is a
        # singleton intent and that pair was the live failure.
        n_goals = args.gap_per_family if uses_gap(ch, gap_edges) else args.per_family
        for _ in range(n_goals):
            goal = compose_goal(ch, rng, phrase_idx)
            if goal in seen:
                continue
            seen.add(goal)
            entries.append({
                "goal": goal,
                "gold": gold,
                "family": fam,
                "status": "composed",
                "origin": "compose:" + ">".join(ch),
                "note": "multi-step composition over authored transitions; family is "
                        "the chain so all step prefixes stay in one split",
            })

    rows = sum(len(e["gold"]) + 1 for e in entries)
    ne = sum(len(e["gold"]) for e in entries)       # steps 2..n plus the terminal row
    print("goals composed              : %d" % len(entries))
    print("rows before placeholder expansion: %d, non-empty DONE %d (%.0f%%)"
          % (rows, ne, 100.0 * ne / rows))
    cats = Counter()
    for e in entries:
        for t in e["gold"]:
            cats[TOOL_CATEGORY[t]] += 1
    print("category mix of the steps   : %s" % dict(cats.most_common()))

    outdir = os.path.dirname(args.out)
    if not os.path.isdir(outdir):
        os.makedirs(outdir)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=1, ensure_ascii=False, sort_keys=True)
    print("\nwrote %s" % args.out)

    print("\nsample composed goals (read these -- if any is not something a person "
          "would say, the transition set is wrong):")
    for e in entries[:10]:
        print("   %s" % e["goal"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
