"""How much training signal does each tool get as a CONTINUATION, not an opener?

v2's errors say the defect is not "the model will not switch class". It is
"the model will not answer `browser` for a mid-chain step". 7 of its 10 bench
errors were gold=browser / pred=interaction / tool=open_url:

    4 after open_application_cmd   (application -> browser, a class switch)
    3 after search_browser         (browser -> browser, NOT a class switch)

A gap/transition metric puts those last three in the SAME bucket and misses
them, which is why this probe counts by (tool, is-continuation) instead.

The question it answers: for each tool, how many training rows ask for it as
step 1 of a goal versus as step 2+? A tool that is common overall but rare as a
continuation is exactly the failure shape above -- the model learns it as an
opener and never as a next action.

Run:  ./venv/Scripts/python.exe research/probe_continuation.py
      ./venv/Scripts/python.exe research/probe_continuation.py --split bench
"""
import argparse
import collections
import csv
import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")
from tools.registry import _TOOL_CATEGORY  # noqa: E402

OUT = "research/dataset/out"


def load(split):
    """meta_* carries the gold tool and category per row; cat_* carries only
    the category, so the per-TOOL question needs meta."""
    p = os.path.join(OUT, "meta_%s.csv" % split)
    return list(csv.DictReader(io.open(p, encoding="utf-8-sig")))


def is_continuation(text):
    if "DONE:" not in text:
        return False
    body = text.split("DONE:", 1)[1].split("NEXT:", 1)[0].strip()
    return bool(body) and body != "(nothing yet)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    rows = [r for r in load(args.split) if r.get("test_type") != "TERM"]
    opener = collections.Counter()
    cont = collections.Counter()
    for r in rows:
        tool = r.get("tool", "")
        if not tool or tool == "goal_complete":
            continue
        (cont if is_continuation(r["text"]) else opener)[tool] += 1

    tools = sorted(set(opener) | set(cont))
    print("meta_%s.csv, %d non-TERM rows, %d distinct tools"
          % (args.split, len(rows), len(tools)))
    print("\n%-24s %-14s %7s %7s %8s" % ("tool", "category", "opener", "cont",
                                         "cont%"))
    print("-" * 66)
    starved = []
    for t in sorted(tools, key=lambda t: (_TOOL_CATEGORY.get(t, "?"), t)):
        o, c = opener[t], cont[t]
        tot = o + c
        pct = 100.0 * c / tot if tot else 0.0
        flag = ""
        # "Common overall but rare as a continuation" is the shape that broke
        # v2. 20 rows is enough to be learned as an opener; under 10% as a
        # continuation means the model has almost no evidence it can ever be a
        # next action.
        if tot >= 20 and pct < 10.0:
            flag = "  <- STARVED as a continuation"
            starved.append((t, o, c))
        print("%-24s %-14s %7d %7d %7.1f%%%s"
              % (t, _TOOL_CATEGORY.get(t, "?"), o, c, pct, flag))

    print("\n%-24s %7d %7d" % ("TOTAL", sum(opener.values()), sum(cont.values())))

    # Same question one level up: per CATEGORY, since the 5-way head is what
    # actually gets trained and it is the thing that said `interaction`.
    print("\nby category:")
    co = collections.Counter()
    cc = collections.Counter()
    for t in tools:
        cat = _TOOL_CATEGORY.get(t, "?")
        co[cat] += opener[t]
        cc[cat] += cont[t]
    print("%-16s %7s %7s %8s" % ("category", "opener", "cont", "cont%"))
    for cat in sorted(set(co) | set(cc)):
        tot = co[cat] + cc[cat]
        print("%-16s %7d %7d %7.1f%%"
              % (cat, co[cat], cc[cat], 100.0 * cc[cat] / tot if tot else 0.0))

    if starved:
        print("\n%d tool(s) starved as continuations:" % len(starved))
        for t, o, c in starved:
            print("   %-24s %d opener rows, %d continuation rows" % (t, o, c))
        print("\nThis is the v2 failure shape. open_url was 19 of 158 browser")
        print("continuations and the model answered `interaction` 7 times out of")
        print("10 errors. A tool listed here will be predicted as an opener and")
        print("not as a next action, at high confidence.")
    else:
        print("\nNo tool is starved as a continuation at the >=20 rows / <10% bar.")


if __name__ == "__main__":
    main()
