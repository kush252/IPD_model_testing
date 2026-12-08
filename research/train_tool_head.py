# -*- coding: utf-8 -*-
"""Train the 33-way TOOL head locally on CPU, then score it on the bench split.

WHY A TOOL HEAD, AND WHY IT IS THE SPEED FIX
--------------------------------------------
Measured on this laptop (research/probe_latency.py):

    correlation(planner latency, OUTPUT tokens) = +1.000
    correlation(planner latency, INPUT tokens)  = -0.818

Decode dominates completely. The planner spends ~228 generated tokens reasoning
in prose before it emits a tool call, and Ollama's think=False does not suppress
it on this model -- same 228 tokens either way. That reasoning is 83% of the
agent's wall clock.

Laya generates nothing. One forward pass, ~0.4 s on CPU. So the way to make the
agent faster without losing accuracy is to let Laya choose the tool and fall back
to the planner only when it cannot.

ONE HEAD, NOT TWO
-----------------
Labelling with the 33 tool names rather than the 5 categories means the category
comes free via registry.get_tool_category(), so the fast path needs ONE model and
ONE forward pass instead of two checkpoints and 1.7 GB of weights.

FROZEN ENCODER
--------------
torch here is a CPU-only build, so there is no GPU option. A full fine-tune is out
of reach; freeze_encoder=True trains the head alone, ~3 h for 1,722 rows x 4
epochs. That is acceptable because the encoder being frozen is already tuned on
exactly this text distribution -- it is the category checkpoint, trained on the
same GOAL:/DONE:/NEXT: rows.

    ./venv/Scripts/python.exe research/train_tool_head.py
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(HERE, "dataset", "out")

# Base: checkpoint v3 if it is present, else v2. The encoder matters here
# because it is FROZEN -- only the head is trained -- so the base's encoder is
# the entire representation the head gets to work with, and v3's is tuned on
# exactly these GOAL:/DONE:/NEXT: rows.
#
# CAVEAT THIS BUYS, stated because it weakens a gate elsewhere:
#   fast_path.py's third gate is "the 5-way category head agrees with
#   get_tool_category(the tool head's choice)". If the tool head is a frozen
#   v3 encoder with a new head on top, the two heads SHARE that encoder, so
#   they will agree partly because they share representations rather than
#   because two independent models reached the same conclusion. The agreement
#   is then a weaker check than it looks.
#   The Kaggle version (research/kaggle/cell_tool_head.py) trains from STOCK
#   laya with the encoder unfrozen precisely to avoid this. Prefer that
#   checkpoint when it exists; this path is the CPU-only fallback.
BASE = next((p for p in (os.path.join(ROOT, "models", "laya-router-cat-v3"),
                         os.path.join(ROOT, "fine_tune_output"))
             if os.path.exists(os.path.join(p, "questions.json"))),
            os.path.join(ROOT, "fine_tune_output"))
OUT = os.path.join(ROOT, "fine_tune_tool_head")


def rows(name):
    return list(csv.DictReader(io.open(os.path.join(DATA, name),
                                       encoding="utf-8-sig")))


def main():
    tr = rows("tool_train.csv")
    bn = rows("tool_bench.csv")
    # Order of FIRST APPEARANCE, not sorted. laya.train derives the label list
    # that way and the question spec is a list in that order, so sorting here
    # would print a label order that does not match the checkpoint's.
    labels, _seen = [], set()
    for r in tr:
        v = r["label"].strip()
        if v and v not in _seen:
            _seen.add(v)
            labels.append(v)
    print("base  : %s" % BASE)
    print("train %d rows, %d tools | bench %d rows" % (len(tr), len(labels), len(bn)))

    unseen = {r["label"] for r in bn} - set(labels)
    if unseen:
        print("WARNING: bench has tools absent from train: %s" % sorted(unseen))

    from laya.train import finetune, TrainConfig
    cfg = TrainConfig(epochs=4, micro_batch=8, grad_accum=8, loss="rlcd",
                      freeze_encoder=True, target_error=0.10, seed=0)

    print("\ntraining (frozen encoder, CPU) -- expect roughly 3 hours\n")
    t0 = time.time()
    summary = finetune(data=os.path.join(DATA, "tool_train.csv"),
                       model_dir=BASE, output_dir=OUT, config=cfg, device="cpu")
    print("\ntrained in %.0f s" % (time.time() - t0))
    for k in ("train_items", "eval_items", "epoch_loss", "temperature"):
        if k in summary:
            print("   %s: %s" % (k, summary[k]))

    # ---- score on the held-out bench split --------------------------------
    import laya
    router = laya.load(OUT, device="cpu")
    spec = json.load(io.open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
    qid = list(spec.keys())[0]
    print("\nquestion id %r, %d criteria" % (qid, len(spec[qid]["criteria"])))

    from src.tools.registry import get_tool_category

    t0 = time.time()
    detail = []
    for r in bn:
        a = router.predict(r["text"], spec)["answers"][qid]
        detail.append({"gold": r["label"], "pred": a["choice"],
                       "conf": float(a.get("confidence", 1.0)),
                       "text": r["text"]})
    print("scored %d rows in %.0f s (%.2f s/row)"
          % (len(bn), time.time() - t0, (time.time() - t0) / len(bn)))

    exact = sum(d["gold"] == d["pred"] for d in detail) / len(detail)
    cat_ok = sum(get_tool_category(d["gold"]) == get_tool_category(d["pred"])
                 for d in detail) / len(detail)
    major = collections.Counter(d["gold"] for d in detail).most_common(1)[0][1] / len(detail)

    print("\n" + "=" * 66)
    print("   exact tool accuracy      %.3f   (majority %.3f)" % (exact, major))
    print("   category-level accuracy  %.3f   (compare 0.976 from the 5-way head)"
          % cat_ok)
    print("=" * 66)
    print("\n   The second line is what matters for the fast path: if the tool is")
    print("   wrong but in the right category, routing is still right and only the")
    print("   tool pick needs the planner.")

    print("\nworst tools:")
    by = collections.defaultdict(list)
    for d in detail:
        by[d["gold"]].append(d["gold"] == d["pred"])
    for t, v in sorted(by.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:10]:
        print("   %-24s %2d/%2d = %.2f" % (t, sum(v), len(v), sum(v) / len(v)))

    print("\nconfidence split:")
    cr = [d["conf"] for d in detail if d["gold"] == d["pred"]]
    cw = [d["conf"] for d in detail if d["gold"] != d["pred"]]
    if cr:
        print("   right %.3f (n=%d)" % (sum(cr) / len(cr), len(cr)))
    if cw:
        print("   wrong %.3f (n=%d)" % (sum(cw) / len(cw), len(cw)))
        print("   separation %.3f" % (sum(cr) / len(cr) - sum(cw) / len(cw)))
        print("   A usable gate needs this positive and wide: the fast path should")
        print("   defer to the planner exactly when the head is unsure.")

    # threshold: highest accuracy achievable while still covering enough steps
    print("\nfast-path gate sweep (exact-tool):")
    print("   thresh  coverage      accuracy-when-taken")
    best = None
    for t in [i / 20.0 for i in range(0, 20)]:
        taken = [d for d in detail if d["conf"] >= t]
        if not taken:
            continue
        acc = sum(d["gold"] == d["pred"] for d in taken) / len(taken)
        cov = len(taken) / len(detail)
        if acc >= 0.95 and best is None and cov >= 0.3:
            best = (t, cov, acc)
        print("   %.2f    %.3f (%3d)  %.3f" % (t, cov, len(taken), acc))
    if best:
        print("\n   >=95%% accurate at >=30%% coverage from threshold %.2f "
              "(coverage %.3f, acc %.3f)" % best)
        print("   -> take the fast path above it, planner below it")
    else:
        print("\n   no threshold reaches 95% accuracy at 30% coverage.")
        print("   Then the tool head is not safe to act on alone; use it only as")
        print("   the category source and keep the planner for the tool pick.")

    with io.open(os.path.join(HERE, "tool_head_report.json"), "w",
                 encoding="utf-8") as fh:
        json.dump({"exact": round(exact, 4), "category": round(cat_ok, 4),
                   "majority": round(major, 4), "n": len(detail),
                   "gate": best}, fh, indent=1)
    print("\nwrote research/tool_head_report.json")


if __name__ == "__main__":
    main()
