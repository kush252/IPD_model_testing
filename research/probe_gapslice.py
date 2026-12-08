"""Does the new bench actually contain the rows the gap metric needs?

No model involved -- this only counts slice sizes. Worth doing before a GPU
run, because a GAP slice of 4 rows would make the whole retrain unmeasurable
and the right response would be to go back to the composer, not to train.

Run:  ./venv/Scripts/python.exe research/probe_gapslice.py
"""
import collections
import csv
import io
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")
from tools.registry import _TOOL_CATEGORY  # noqa: E402

OUT = "research/dataset/out"
DONE_LINE = re.compile(r"^\s*\d+\.\s*(\S+)\s*->")


def last_done_tool(text):
    if "DONE:" not in text:
        return None
    body = text.split("DONE:", 1)[1].split("NEXT:", 1)[0]
    tools = [m.group(1) for m in (DONE_LINE.match(ln) for ln in body.split("\n")) if m]
    return tools[-1] if tools else None


def classify(split):
    rows = list(csv.DictReader(
        io.open(os.path.join(OUT, "cat_%s.csv" % split), encoding="utf-8-sig")))
    buckets = collections.Counter()
    pairs = collections.Counter()
    unmapped = collections.Counter()
    for r in rows:
        t = last_done_tool(r["text"])
        if t is None:
            buckets["none"] += 1
            continue
        prev = _TOOL_CATEGORY.get(t)
        if prev is None:
            unmapped[t] += 1
            buckets["unmapped"] += 1
            continue
        if prev != r["label"]:
            buckets["gap"] += 1
            pairs[(prev, r["label"])] += 1
        else:
            buckets["same"] += 1
    return len(rows), buckets, pairs, unmapped


def main():
    for split in ("train", "eval", "bench"):
        n, b, pairs, unmapped = classify(split)
        print("=" * 66)
        print(" cat_%s.csv   %d rows" % (split, n))
        print("=" * 66)
        for k in ("none", "same", "gap", "unmapped"):
            if b[k]:
                print("   %-9s %4d   (%.1f%%)" % (k, b[k], 100.0 * b[k] / n))
        if unmapped:
            print("   UNMAPPED TOOLS: %s" % dict(unmapped))
        if pairs:
            print("   gap pairs (%d distinct):" % len(pairs))
            for k, v in pairs.most_common():
                print("      %-14s -> %-14s %3d" % (k[0], k[1], v))
        print()

    # The majority rate on the bench gap slice is what any gap accuracy has to
    # beat. If it is already high the slice is single-class and measures nothing.
    rows = list(csv.DictReader(
        io.open(os.path.join(OUT, "cat_bench.csv"), encoding="utf-8-sig")))
    gold = []
    for r in rows:
        t = last_done_tool(r["text"])
        if t and _TOOL_CATEGORY.get(t) not in (None, r["label"]):
            gold.append(r["label"])
    if gold:
        c = collections.Counter(gold)
        print("bench GAP slice: n=%d, gold spread %s" % (len(gold), dict(c)))
        print("   majority rate = %.3f  <- any gap accuracy must clear this"
              % (c.most_common(1)[0][1] / len(gold)))
        if len(c) == 1:
            print("   SINGLE-CLASS -- accuracy here would measure nothing.")
        if len(gold) < 20:
            print("   TOO FEW ROWS -- a single error moves this by %.3f."
                  % (1.0 / len(gold)))
    else:
        print("bench GAP slice is EMPTY -- do not train, fix the composer.")


if __name__ == "__main__":
    main()
