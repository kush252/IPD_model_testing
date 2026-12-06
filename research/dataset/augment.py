# -*- coding: utf-8 -*-
"""Turn the phrasing bank and the minimal pairs into dataset entries.

WHAT THIS IS FOR
----------------
The gold/seed table teaches the router WHICH tool each goal needs. It does not stop
the router from getting there by keyword lookup, because each goal appears in exactly
one wording. A model that memorises "organise -> organize_files" scores full marks and
then fails the first person who types "my downloads is a mess".

This script supplies the two things that force meaning over keywords:

  1. paraphrase_bank.py  -- many unrelated wordings reach the SAME tool.
  2. hard_negatives.py   -- near-identical wordings reach DIFFERENT tools.

and then applies surface transforms (politeness, filler, typos, punctuation) that are
deterministic under --seed. Those are not about meaning, they are about robustness:
the logged runs contain "seach", "hotpress" and "tuninig", so real input is noisy.

WHAT IT REFUSES TO DO
---------------------
It will not corrupt a label-critical word. "research" vs "search", "inbox" vs folder,
"only" in "only the files", the key names in press_key vs press_hotkey -- these ARE
the label. A typo in one of them does not make a noisy example, it makes a WRONG one.
PROTECTED below lists them and transforms skip over them.

It also will not generate paraphrases with a model. lfm2.5-2.6b was probed for that
job on 2026-12-06 and returned "Unveil the notepad" / "Navigate to the notepad" for
"open notepad" -- thesaurus substitutions no user types -- at 18-93 s per goal,
because the model spends its whole budget in `thinking` and returns empty `content`.
Authored phrasings cost less and are worth more.

FAMILIES
--------
Every phrasing of one intent shares a family, and both sides of every minimal pair
share a family. build_dataset.py splits families whole, so an eval score here cannot
be earned by having seen a paraphrase of the same sentence in training.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hard_negatives import PAIRS, TIGHT                      # noqa: E402
from paraphrase_bank import ANCHORS, BANK                    # noqa: E402
from registry_map import CATEGORIES, TOOL_CATEGORY, assert_usable   # noqa: E402

# ── words that carry the label and must never be altered ──────────────────────
#: Corrupting any of these changes the CORRECT ANSWER, not just the surface form.
PROTECTED = {
    # the search/research split -- the agent's most frequent real misroute
    "research", "search", "searched", "researched",
    # the mailbox/filesystem split -- the 2026-12-05 bug
    "inbox", "mail", "email", "emails", "mailbox", "calendar", "schedule",
    "meeting", "meetings", "appointment", "appointments", "event",
    # scope words that flip list_directory <-> get_all_file_names
    "only", "just", "everything", "all", "filenames", "names",
    # press_key vs press_hotkey -- the cue IS the key names
    "ctrl", "alt", "shift", "win", "windows", "cmd", "enter", "escape", "esc",
    "tab", "delete", "del", "backspace", "space", "printscreen", "f1", "f2",
    "f3", "f4", "f5", "f11", "f12",
    # open_app vs open_url -- which nouns are local apps is pure convention
    "youtube", "gmail", "github", "twitter", "amazon", "chatgpt", "notepad",
    "word", "excel", "calculator", "explorer", "chrome",
    # launch-method cues for open_application_gui / _cmd
    "start", "menu", "command", "line", "terminal", "prompt",
    # read vs write, and new vs stored research
    "saved", "stored", "already", "send", "sent", "wait", "until",
    # show vs read
    "open", "list", "folder", "file", "files", "directory", "drive",
}

#: prepended; each keeps the sentence a command
PREFIXES = ["can you ", "could you ", "please ", "hey ", "i need you to ",
            "i want you to ", "would you mind ", "pls "]
#: appended
SUFFIXES = [" please", " for me", " thanks", " now", " when you get a sec"]


def _is_placeholder(w):
    return "<" in w or ">" in w


def _is_pathlike(w):
    return bool(re.search(r"[\\/:.]", w))


def _mutable_words(goal):
    """Indices of words a transform may touch."""
    out = []
    for i, w in enumerate(goal.split()):
        bare = w.strip(".,?!'\"").lower()
        if (len(bare) >= 4 and bare.isalpha() and bare not in PROTECTED
                and not _is_placeholder(w) and not _is_pathlike(w)):
            out.append(i)
    return out


# ── transforms ────────────────────────────────────────────────────────────────
def t_prefix(goal, rng):
    return rng.choice(PREFIXES) + goal


def t_suffix(goal, rng):
    return goal + rng.choice(SUFFIXES)


def t_question(goal, rng):
    return goal.rstrip(".?! ") + "?"


def t_capitalise(goal, rng):
    return goal[:1].upper() + goal[1:]


def t_typo(goal, rng):
    """One realistic typo in one non-label-critical word."""
    idx = _mutable_words(goal)
    if not idx:
        return goal
    words = goal.split()
    i = rng.choice(idx)
    w = words[i]
    kind = rng.choice(("swap", "drop", "double"))
    if len(w) < 4:
        return goal
    j = rng.randrange(1, len(w) - 1)
    if kind == "swap":
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    elif kind == "drop":
        w = w[:j] + w[j + 1:]
    else:
        w = w[:j] + w[j] + w[j:]
    words[i] = w
    return " ".join(words)


def t_drop_article(goal, rng):
    words = [w for w in goal.split()
             if w.lower() not in ("the", "a", "an") or rng.random() < 0.5]
    return " ".join(words) if words else goal


TRANSFORMS = [
    ("prefix", t_prefix),
    ("suffix", t_suffix),
    ("question", t_question),
    ("caps", t_capitalise),
    ("typo", t_typo),
    ("no_article", t_drop_article),
]


def _norm(s):
    return " ".join(s.lower().split())


def variants(goal, n, rng):
    """n surface variants of one phrasing, never a duplicate of the original."""
    out, seen = [], {_norm(goal)}
    names = [k for k, _ in TRANSFORMS]
    tries = 0
    while len(out) < n and tries < n * 12:
        tries += 1
        k = rng.randint(1, 2)
        picked = rng.sample(names, k)
        g = goal
        for name in picked:
            g = dict(TRANSFORMS)[name](g, rng)
        g = " ".join(g.split())
        if _norm(g) in seen or not g.strip():
            continue
        seen.add(_norm(g))
        out.append((g, "+".join(sorted(picked))))
    return out


# ── entry construction ────────────────────────────────────────────────────────
def bank_entries(per_phrasing, rng):
    """One family per AUTHORED PHRASING, not per intent.

    Grouping every phrasing of an intent into one family was too strict. It is what
    we want for surface variants -- "tidy up <DIR>" and "can you tidy up <DIR>
    please" are the same sentence and splitting them would let eval be passed by
    memorisation. But "tidy up <DIR>" in train and "declutter <DIR>" in eval is not
    leakage: it is exactly the question this dataset exists to answer, namely whether
    the router reaches the right tool through vocabulary it was never trained on.

    Grouping by intent also left `application` with 3 families in total, so no
    representative slice of it could be held out at all -- bench ended up with 5
    application rows, too few to report.
    """
    entries = []
    for intent, phrasings in sorted(BANK.items()):
        seq = ANCHORS[intent]
        for pi, p in enumerate(phrasings):
            fam = "bank:%s#%d" % (intent, pi)
            entries.append(dict(goal=p, gold=list(seq), family=fam, status="seed",
                                origin="bank:" + intent))
            for g, how in variants(p, per_phrasing, rng):
                entries.append(dict(goal=g, gold=list(seq), family=fam,
                                    status="seed",
                                    origin="bank:%s:%s" % (intent, how)))
    return entries


def negative_entries(per_phrasing, rng):
    entries = []
    for axis, why, pairs in PAIRS:
        for i, (ga, ta, gb, tb) in enumerate(pairs):
            # Both SIDES of a pair must train together or the contrast is never
            # learned. Different pairs on the same axis may split freely.
            fam = "neg:%s#%d" % (axis, i)
            for side, (g, t) in zip("ab", ((ga, ta), (gb, tb))):
                entries.append(dict(goal=g, gold=[t], family=fam, status="seed",
                                    axis=axis, origin="neg:%s#%d%s" % (axis, i, side),
                                    note=why))
                for v, how in variants(g, per_phrasing, rng):
                    entries.append(dict(goal=v, gold=[t], family=fam, status="seed",
                                        axis=axis,
                                        origin="neg:%s#%d%s:%s" % (axis, i, side, how),
                                        note=why))
    return _merge_shared_pairs(entries)


def _merge_shared_pairs(entries):
    """Pairs that share a sentence become ONE family.

    A goal can belong to several pairs: "open youtube" is one side of url_vs_app
    (vs "open chatgpt") and also of site_vs_site_search (vs "play lofi beats on
    youtube"). Per-pair families plus the one-family-per-sentence rule then forced a
    choice, and the losing pair got split across train and bench -- so the two most
    valuable contrasts in the file, search/research and url/app, were each TESTED
    without ever being TRAINED. Union the families instead: "open youtube", "open
    chatgpt" and "play lofi beats on youtube" all train together.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for e in entries:
        k = _norm(e["goal"])
        f = find(e["family"])
        if k in seen:
            a, b = find(seen[k]), f
            if a != b:
                parent[b] = a
        else:
            seen[k] = f
    for e in entries:
        e["family"] = find(e["family"])
    return entries


def dedupe(bank, negs, external):
    """One sentence may exist in exactly ONE family across the whole dataset.

    The same phrasing legitimately occurs in several places -- "check my inbox" is
    both a natural phrasing of read_mail and one side of the mailbox_vs_filesystem
    pair. They agree on the label, so this is not a contradiction. But families are
    split whole, so the same text sitting in two families can straddle train and
    eval, and then the eval score measures memorisation.

    Priority: gold/seed (already built, cannot be moved) > minimal pairs (the most
    valuable rows, and both sides should stay co-located) > bank phrasings.
    """
    taken = {_norm(e["goal"]): "gold/seed" for e in external}
    kept_negs, kept_bank, dropped, orphaned = [], [], [], []
    for e in negs:
        k = _norm(e["goal"])
        if k in taken:
            dropped.append((e, taken[k]))
            orphaned.append(e)
        else:
            taken[k] = e["family"]
            kept_negs.append(e)
    for e in bank:
        k = _norm(e["goal"])
        if k in taken:
            dropped.append((e, taken[k]))
        else:
            taken[k] = e["family"]
            kept_bank.append(e)
    return kept_bank, kept_negs, dropped, orphaned


def contradictions(entries, external):
    """A goal that appears twice with different tools makes the dataset unlearnable.
    Checked across bank, negatives AND the existing gold/seed table."""
    seen, bad = {}, []
    for src, es in (("augmented", entries), ("gold/seed", external)):
        for e in es:
            k = _norm(e["goal"])
            tool = e["gold"][0]
            if k in seen and seen[k][0] != tool:
                bad.append("%r is %s in %s but %s in %s"
                           % (e["goal"][:54], seen[k][0], seen[k][1], tool, src))
            else:
                seen.setdefault(k, (tool, src))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "augmented.json"))
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--variants", type=int, default=2,
                    help="surface variants per authored phrasing (default 2)")
    ap.add_argument("--neg-variants", type=int, default=2,
                    help="surface variants per minimal-pair side (default 2)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bank = bank_entries(args.variants, rng)
    negs = negative_entries(args.neg_variants, rng)

    from gold_sequences import GOLD, validate
    from seeds import SEEDS
    external = list(GOLD) + list(SEEDS)

    # contradictions are fatal; duplicates are merely resolved
    bad = contradictions(bank + negs, external)
    if bad:
        print("CONTRADICTORY LABELS -- the same sentence is taught two answers:")
        for b in bad:
            print("  X " + b)
        return 1

    bank, negs, dropped, orphaned = dedupe(bank, negs, external)
    entries = bank + negs
    assert_usable([e["gold"][0] for e in entries], where="augmentation")

    errs, warns = validate(entries)
    if errs:
        print("augmented entries fail the gold-table validator:")
        for e in errs[:20]:
            print("  X " + e)
        return 1

    outdir = os.path.dirname(args.out)
    if outdir and not os.path.isdir(outdir):
        os.makedirs(outdir)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=1, ensure_ascii=False, sort_keys=True)

    # A minimal-pair side that already exists in gold/seed was dropped above to keep
    # one sentence in one family. But dropping it splits the pair across families,
    # and a pair split across train and bench teaches nothing while still being
    # tested -- the worst of both. So instead of losing the side, claim the existing
    # entry INTO the pair's family. Merging families is always safe: families are
    # split whole, so a bigger family can only reduce leakage.
    claims = {}
    for e in orphaned:
        if "+" not in e["origin"]:          # authored side, not a surface variant
            claims[_norm(e["goal"])] = e["family"]
    cpath = os.path.join(os.path.dirname(args.out), "family_claims.json")
    with io.open(cpath, "w", encoding="utf-8") as fh:
        json.dump(claims, fh, indent=1, ensure_ascii=False, sort_keys=True)

    by_cat = Counter(TOOL_CATEGORY[e["gold"][0]] for e in entries)
    tot = sum(by_cat.values())
    fams = {e["family"] for e in entries}
    print("authored phrasings : %d bank + %d minimal-pair sides"
          % (sum(len(v) for v in BANK.values()), sum(len(p) for _, _, p in PAIRS) * 2))
    print("entries written    : %d  (%d bank, %d negative)"
          % (tot, len(bank), len(negs)))
    print("families           : %d  (%d intents + %d axes)"
          % (len(fams), len(BANK), len(PAIRS)))
    print("distinct sentences : %d" % len({_norm(e["goal"]) for e in entries}))
    print("\nper category:")
    for c in CATEGORIES:
        n = by_cat.get(c, 0)
        print("   %-14s %4d  %5.1f%%  %s"
              % (c, n, 100.0 * n / tot, "#" * int(30.0 * n / tot)))
    print("")
    print("deduped            : %d dropped, already present elsewhere"
          % len(dropped))
    if orphaned:
        bare = [e for e in orphaned if "+" not in e["origin"]]
        print("   %d minimal-pair sides (%d authored) already existed in"
              " gold/seed;" % (len(orphaned), len(bare)))
        print("   those contrasts are taught across families, not within"
              " one:")
        for e in bare[:8]:
            print("      %-44s -> %s" % (e["goal"][:44], e["gold"][0]))
    print("\ntools covered      : %d/%d"
          % (len({e["gold"][0] for e in entries}), len(TOOL_CATEGORY)))
    print("transform mix:")
    for how, n in Counter(e["origin"].split(":")[-1] for e in entries
                          if "+" in e["origin"] or e["origin"].count(":") > 1
                          ).most_common(8):
        if any(t in how for t, _ in TRANSFORMS):
            print("   %-22s %4d" % (how, n))
    if warns:
        print("\n%d validator warnings (non-fatal)" % len(warns))
    print("\nwrote %s" % args.out)
    print("wrote %s  (%d gold/seed goals claimed into a pair "
          "family)" % (cpath, len(claims)))
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.exit(main())
