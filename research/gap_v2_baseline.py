"""Score checkpoint v2 on the GAP/SAME metric, from its own saved predictions.

The gap metric was invented after v2 was trained, so RESULTS.md has no v2
number for it. Without one, any v3 gap score is unanchored -- "0.87 on gap
rows" could be an improvement or a regression and there would be no way to
tell. v2's per-row predictions were bundled into the checkpoint
(fine_tune_output/preds_bench_v3.csv), so the number is recoverable exactly,
with no GPU and no re-inference.

Caveat that has to travel with the result: v2 was scored on the 417-row bench
and v3 will be scored on the 408-row gap-filled bench. Same metric, different
rows. The comparison is indicative, not controlled -- which is the whole reason
the GAP slice is reported next to its own majority rate.

Run:  ./venv/Scripts/python.exe research/gap_v2_baseline.py
"""
import collections
import csv
import io
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")
from tools.registry import _TOOL_CATEGORY  # noqa: E402

PREDS = os.environ.get("V2_PREDS", "fine_tune_output/preds_bench_v3.csv")
DONE_LINE = re.compile(r"^\s*\d+\.\s*(\S+)\s*->")


def last_done_tool(text):
    if "DONE:" not in text:
        return None
    body = text.split("DONE:", 1)[1].split("NEXT:", 1)[0]
    tools = [m.group(1) for m in (DONE_LINE.match(ln) for ln in body.split("\n")) if m]
    return tools[-1] if tools else None


def acc(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else float("nan")


def majority(rows):
    if not rows:
        return float("nan")
    c = collections.Counter(r["gold"] for r in rows)
    return c.most_common(1)[0][1] / len(rows)


def main():
    if not os.path.exists(PREDS):
        print("not found: %s" % PREDS)
        print("Set V2_PREDS, or download the v2 checkpoint:")
        print("  ./venv/Scripts/kaggle.exe datasets download "
              "kushhhhhh16/laya-router-cat-v2 -p fine_tune_output --unzip")
        return 1

    rows = []
    for r in csv.DictReader(io.open(PREDS, encoding="utf-8-sig")):
        r["correct"] = int(r["correct"])
        r["conf"] = float(r["conf"])
        t = last_done_tool(r["text"])
        prev = _TOOL_CATEGORY.get(t) if t else None
        r["prev_tool"] = t
        r["prev_cat"] = prev
        if t is None:
            r["transition"] = "none"
        elif prev is None:
            r["transition"] = "unmapped"
        elif prev != r["gold"]:
            r["transition"] = "gap"
        else:
            r["transition"] = "same"
        rows.append(r)

    counts = collections.Counter(r["transition"] for r in rows)
    print("checkpoint v2, bench = %d rows (the 417-row pre-gap bench)" % len(rows))
    print("transition buckets: %s" % dict(counts))
    unmapped = {r["prev_tool"] for r in rows if r["transition"] == "unmapped"}
    if unmapped:
        print("UNMAPPED TOOLS (excluded): %s" % sorted(unmapped))

    gap = [r for r in rows if r["transition"] == "gap"]
    same = [r for r in rows if r["transition"] == "same"]
    none = [r for r in rows if r["transition"] == "none"]

    print("\n%-22s %5s %7s %10s %8s" % ("slice", "n", "acc", "majority", "skill"))
    for nm, ds in (("GAP (class switch)", gap), ("SAME (class stays)", same),
                   ("none (empty DONE)", none), ("all", rows)):
        if not ds:
            print("   %-20s EMPTY" % nm)
            continue
        print("   %-20s %4d  %.3f    %.3f   %+.3f"
              % (nm, len(ds), acc(ds), majority(ds), acc(ds) - majority(ds)))

    print("\nv2 gap accuracy by (from -> to) class pair:")
    by = collections.defaultdict(list)
    for r in gap:
        by[(r["prev_cat"], r["gold"])].append(r)
    for k in sorted(by, key=lambda k: (-len(by[k]), k)):
        v = by[k]
        print("   %-14s -> %-14s %3d/%3d = %.3f"
              % (k[0], k[1], sum(x["correct"] for x in v), len(v), acc(v)))

    errs = [r for r in gap if not r["correct"]]
    print("\nv2 gap errors (%d of %d gap rows; v2 had %d errors in total, so "
          "%.0f%% of all its errors were gap rows):"
          % (len(errs), len(gap), sum(1 for r in rows if not r["correct"]),
             100.0 * len(errs) / max(1, sum(1 for r in rows if not r["correct"]))))
    for r in errs:
        print("   from=%-13s gold=%-13s pred=%-13s conf=%.2f  %r"
              % (r["prev_cat"], r["gold"], r["pred"], r["conf"],
                 r["text"].replace("\n", " | ")[:88]))

    out = {
        "source": PREDS,
        "n_bench": len(rows),
        "bench_note": "417-row pre-gap bench; v3 is scored on the 408-row "
                      "gap-filled bench, so this is indicative not controlled",
        "transition_counts": dict(counts),
        "gap": {"n": len(gap), "acc": round(acc(gap), 4),
                "majority": round(majority(gap), 4)} if gap else None,
        "same": {"n": len(same), "acc": round(acc(same), 4),
                 "majority": round(majority(same), 4)} if same else None,
        "none": {"n": len(none), "acc": round(acc(none), 4),
                 "majority": round(majority(none), 4)} if none else None,
        "gap_pairs": {"%s->%s" % k: [sum(x["correct"] for x in v), len(v)]
                      for k, v in sorted(by.items())},
    }
    with io.open("research/gap_v2_baseline.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, indent=1))
    print("\nwrote research/gap_v2_baseline.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
