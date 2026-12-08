# ── Tool head: train the 33-way head on GPU, then fit the fast-path gate ─────
#
# WHY A TOOL HEAD -- IT IS THE SPEED FIX, NOT AN ACCURACY ONE
#   Measured on the laptop (research/probe_prefix.py, which supersedes the
#   earlier correlation-only reading in probe_latency.py):
#
#       one planner call, all 34 tools, cold prompt
#           wall 24.7 s = prompt 11.3 s + decode 13.4 s
#       the same call with the prompt already cached
#           wall 13.7 s = prompt  0.2 s + decode 13.4 s
#
#   Decode runs at ~8.5 tok/s and the planner emits 85-180 tokens, most of it a
#   <think> block that think=False does not suppress on this model. Laya
#   generates nothing: one forward pass, ~0.4 s on CPU. So the fast path is
#   worth roughly 20 s per step on every step it covers.
#
# ONE HEAD, NOT TWO
#   Labelling with the 33 TOOL names rather than the 5 categories means the
#   category comes free from registry.get_tool_category(), so the fast path can
#   check tool and category from a single prediction.
#
# BASE: the stock laya checkpoint, NOT the v3 category checkpoint.
#   The local CPU version started from the category checkpoint with a frozen
#   encoder, because a full fine-tune was out of reach on a CPU-only torch
#   build. On a T4 it is two minutes, so the better choice is available: train
#   from stock so the tool head and the category head are INDEPENDENT models.
#   fast_path.py's third gate is "the category head agrees with
#   get_tool_category(tool)". Two heads that share an encoder would agree partly
#   because they share representations, which is not the check that gate is
#   supposed to be. Independence is what makes the agreement evidence.
#
# Needs DATA and BASE from the earlier cells.
import collections
import csv
import io
import json
import os
import time

OUT_TOOL = "/kaggle/working/laya-router-tool-v1"


def _rows(name):
    return list(csv.DictReader(io.open(os.path.join(DATA, name),  # noqa: F821
                                       encoding="utf-8-sig")))


tr = _rows("tool_train.csv")
bn = _rows("tool_bench.csv")
labels = []
_seen = set()
for r in tr:
    v = r["label"].strip()
    if v and v not in _seen:
        _seen.add(v)
        labels.append(v)
print("train %d rows, %d tools | bench %d rows" % (len(tr), len(labels), len(bn)))

# A tool in bench but not in train can never be predicted: it is not a class.
# Those rows would be counted as errors and would depress the score for a reason
# that has nothing to do with the model.
unseen = {r["label"] for r in bn} - set(labels)
if unseen:
    print("WARNING: bench has tools absent from train: %s" % sorted(unseen))
    print("   %d bench rows are unanswerable and will count as errors."
          % sum(1 for r in bn if r["label"] in unseen))

from laya.train import TrainConfig, finetune  # noqa: E402

cfg = TrainConfig(epochs=4, micro_batch=8, grad_accum=8, loss="rlcd",
                  target_error=0.10, seed=0)
t0 = time.time()
summary = finetune(data=os.path.join(DATA, "tool_train.csv"),  # noqa: F821
                   model_dir=BASE,                             # noqa: F821
                   output_dir=OUT_TOOL, config=cfg, device="cuda")
print("\ntrained in %.0f s" % (time.time() - t0))
for k, v in summary.items():
    print("   %s: %s" % (k, v))

# ── score on the held-out bench split ────────────────────────────────────────
import laya  # noqa: E402

router = laya.load(OUT_TOOL, device="cuda")
spec = json.load(io.open(os.path.join(OUT_TOOL, "questions.json"),
                         encoding="utf-8"))
qid = list(spec.keys())[0]
print("\nquestion id %r, %d criteria" % (qid, len(spec[qid]["criteria"])))
if spec[qid]["criteria"] != labels:
    print("WARNING: checkpoint label order != train order of appearance")
    print("   checkpoint: %s" % spec[qid]["criteria"][:6])
    print("   derived   : %s" % labels[:6])

# tool -> category, from src/tools/registry.py. Inlined: the Kaggle session has
# no repo. research/kaggle/make_eval_v4.py asserts this matches the registry.
TOOL_CATEGORY = {
    "click": "interaction", "copy_file": "file_explorer",
    "create_event": "browser", "create_folder": "file_explorer",
    "delete_item": "file_explorer", "double_click": "interaction",
    "get_all_file_names": "file_explorer", "get_file_metadata": "file_explorer",
    "get_mouse_position": "interaction", "get_unread_emails": "browser",
    "get_upcoming_events": "browser", "list_directory": "file_explorer",
    "list_research": "research", "move_file": "file_explorer",
    "move_mouse": "interaction", "open_app": "application",
    "open_application_cmd": "application", "open_application_gui": "application",
    "open_folder": "file_explorer", "open_url": "browser",
    "organize_files": "file_explorer", "press_hotkey": "interaction",
    "press_key": "interaction", "read_research": "research",
    "rename_file": "file_explorer", "research_topic": "research",
    "right_click": "interaction", "search_browser": "browser",
    "search_files": "file_explorer", "send_email": "browser",
    "take_screenshot": "interaction", "type_text": "interaction",
    "wait_for_new_email": "browser",
}

t0 = time.time()
detail = []
for r in bn:
    a = router.predict(r["text"], spec)["answers"][qid]
    done = r["text"].split("DONE:")[1].split("NEXT:")[0].strip() \
        if "DONE:" in r["text"] else ""
    detail.append({
        "gold": r["label"], "pred": a["choice"],
        "conf": float(a.get("confidence", 1.0)),
        "text": r["text"],
        "depth": 0 if (not done or done == "(nothing yet)") else done.count("->"),
    })
dt = time.time() - t0
print("scored %d rows in %.1f s (%.3f s/row)" % (len(bn), dt, dt / len(bn)))


def _acc(ds, key=lambda d: d["gold"] == d["pred"]):
    return sum(key(d) for d in ds) / len(ds) if ds else float("nan")


exact = _acc(detail)
cat_ok = _acc(detail, lambda d: TOOL_CATEGORY.get(d["gold"])
              == TOOL_CATEGORY.get(d["pred"]))
major = collections.Counter(d["gold"] for d in detail).most_common(1)[0][1] / len(detail)

print("\n" + "=" * 70)
print("   exact tool accuracy      %.3f   (majority %.3f)" % (exact, major))
print("   category-level accuracy  %.3f   (the 5-way v3 head scores 0.995)"
      % cat_ok)
print("=" * 70)
print("\n   The second line is what the fast path needs: a wrong tool inside the")
print("   right category still routes correctly, and only the tool pick needs")
print("   the planner. A wrong CATEGORY is a real routing failure.")

# Openers vs continuations, the split that broke the category head at v2.
op = [d for d in detail if d["depth"] == 0]
co = [d for d in detail if d["depth"] > 0]
print("\n   as opener       %3d rows  exact %.3f  category %.3f"
      % (len(op), _acc(op), _acc(op, lambda d: TOOL_CATEGORY.get(d["gold"])
                                 == TOOL_CATEGORY.get(d["pred"]))))
print("   as continuation %3d rows  exact %.3f  category %.3f"
      % (len(co), _acc(co), _acc(co, lambda d: TOOL_CATEGORY.get(d["gold"])
                                 == TOOL_CATEGORY.get(d["pred"]))))

print("\nworst tools (exact):")
by = collections.defaultdict(list)
for d in detail:
    by[d["gold"]].append(d["gold"] == d["pred"])
for t, v in sorted(by.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), -len(kv[1])))[:12]:
    print("   %-24s %2d/%2d = %.2f" % (t, sum(v), len(v), sum(v) / len(v)))

print("\nmost common confusions:")
cf = collections.Counter((d["gold"], d["pred"]) for d in detail
                         if d["gold"] != d["pred"])
for (g, p), k in cf.most_common(12):
    same = "same category" if TOOL_CATEGORY.get(g) == TOOL_CATEGORY.get(p) \
        else "CROSS-CATEGORY"
    print("   %-22s -> %-22s %3d   (%s)" % (g, p, k, same))

cr = [d["conf"] for d in detail if d["gold"] == d["pred"]]
cw = [d["conf"] for d in detail if d["gold"] != d["pred"]]
print("\nconfidence:")
if cr:
    print("   right %.3f (n=%d)" % (sum(cr) / len(cr), len(cr)))
if cw:
    print("   wrong %.3f (n=%d)" % (sum(cw) / len(cw), len(cw)))
    print("   separation %.3f  <- the fast path must defer exactly when the head"
          % (sum(cr) / len(cr) - sum(cw) / len(cw)))
    print("                      is unsure, so this has to be positive and wide")

# ── the fast-path gate ───────────────────────────────────────────────────────
# FAST_PATH_CONFIDENCE is currently 0.90, chosen with no data behind it. Fit it.
#
# Two curves matter and they are not the same question:
#   exact    -- the fast path executes this exact tool, so a wrong tool is a
#               wrong action
#   category -- what the cross-check gate compares against
#
# Report coverage next to accuracy at every step. A gate that is 100% accurate
# at 5% coverage saves nothing, and a gate that covers everything at 90%
# accuracy breaks the agent one step in ten.
print("\n" + "=" * 70)
print(" fast-path gate sweep   (FAST_PATH_CONFIDENCE is 0.90 by guess)")
print("=" * 70)
print("   thresh  coverage        exact    category")
best_exact = None
for t in [i / 20.0 for i in range(0, 20)]:
    taken = [d for d in detail if d["conf"] >= t]
    if not taken:
        continue
    ex = _acc(taken)
    ca = _acc(taken, lambda d: TOOL_CATEGORY.get(d["gold"])
              == TOOL_CATEGORY.get(d["pred"]))
    cov = len(taken) / len(detail)
    if ex >= 0.98 and best_exact is None and cov >= 0.30:
        best_exact = (t, cov, ex, ca)
    print("   %.2f    %.3f (%3d)    %.3f    %.3f" % (t, cov, len(taken), ex, ca))

if best_exact:
    print("\n   >=98%% exact at >=30%% coverage from %.2f "
          "(coverage %.3f, exact %.3f, category %.3f)" % best_exact)
    print("   -> candidate FAST_PATH_CONFIDENCE")
else:
    print("\n   No threshold reaches 98% exact at 30% coverage.")
    print("   Then the head is NOT safe to execute on alone. Use it only as the")
    print("   category source and keep the planner for the tool pick -- that is")
    print("   a real outcome, not a failure to report.")

report = {
    "n_bench": len(detail), "n_train": len(tr), "n_tools": len(labels),
    "exact": round(exact, 4), "category": round(cat_ok, 4),
    "majority": round(major, 4),
    "opener": {"n": len(op), "exact": round(_acc(op), 4)},
    "continuation": {"n": len(co), "exact": round(_acc(co), 4)},
    "conf_right": round(sum(cr) / len(cr), 4) if cr else None,
    "conf_wrong": round(sum(cw) / len(cw), 4) if cw else None,
    "separation": round(sum(cr) / len(cr) - sum(cw) / len(cw), 4) if cw else None,
    "gate_98_exact_30_cov": best_exact,
    "cross_category_confusions": {"%s->%s" % k: v for k, v in cf.most_common()
                                  if TOOL_CATEGORY.get(k[0])
                                  != TOOL_CATEGORY.get(k[1])},
    "unseen_in_train": sorted(unseen),
}
with io.open("/kaggle/working/tool_head_report.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))

with io.open("/kaggle/working/preds_tool_bench.csv", "w", newline="",
             encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["gold", "pred", "correct", "cat_correct", "conf", "depth", "text"])
    for d in detail:
        w.writerow([d["gold"], d["pred"], int(d["gold"] == d["pred"]),
                    int(TOOL_CATEGORY.get(d["gold"])
                        == TOOL_CATEGORY.get(d["pred"])),
                    round(d["conf"], 4), d["depth"], d["text"]])
print("\nwrote tool_head_report.json and preds_tool_bench.csv")

# ── publish ──────────────────────────────────────────────────────────────────
# Private. The base checkpoint is Apache-2.0 but the training data is the
# owner's and nothing has been reviewed for release.
import shutil  # noqa: E402

import kagglehub  # noqa: E402

for f in ("tool_head_report.json", "preds_tool_bench.csv"):
    shutil.copy(os.path.join("/kaggle/working", f), OUT_TOOL)
kagglehub.dataset_upload(
    "kushhhhhh16/laya-router-tool-v1", OUT_TOOL,
    version_notes="33-way tool head, trained from STOCK laya (independent of "
                  "the category head, so fast_path's agreement check means "
                  "something). laya 0.4.6, 4 epochs, rlcd, full fine-tune, "
                  "%d train rows. exact %.3f | category %.3f | majority %.3f. "
                  "See tool_head_report.json."
                  % (len(tr), exact, cat_ok, major))
print("\nuploaded kushhhhhh16/laya-router-tool-v1")


# ===========================================================================
#  TOOL x POSITION  --  do not ship this head on the opener/continuation split
# ===========================================================================
#  The category head scored open_url continuation 0.900 across two checkpoints
#  while scoring 0/8 on the subset where open_url sits MID-goal, because all
#  its continuation rows were final steps. "Continuation" is two populations.
#
#  Read the MIDDLE column. n=0 there means unmeasured, not passing.
# ===========================================================================
import re as _re2

_CON2 = [", then ", " and then ", ", and then ", " after that ",
         ", followed by ", " then ", ", once that is done", " and "]
_SPLIT2 = _re2.compile("|".join(_re2.escape(c) for c in
                                 sorted(_CON2, key=len, reverse=True)),
                       _re2.I)
NL2 = chr(10)


def _nclause2(goal):
    return max(1, len([p for p in _SPLIT2.split(goal) if p and p.strip()]))


def _pos2(d):
    goal = d["text"].split("GOAL:", 1)[-1].split(NL2)[0].strip()
    n = _nclause2(goal)
    if n < 2:
        return "single"
    if d["depth"] == 0:
        return "first"
    if d["depth"] >= n - 1:
        return "last"
    return "middle"


for _d in detail:
    _d["position"] = _pos2(_d)

print(NL2 + "=" * 74)
print(" tool head accuracy by POSITION IN THE GOAL")
print("=" * 74)
print("   %-10s %7s %10s %10s" % ("position", "n", "exact", "category"))
for _p in ("single", "first", "middle", "last"):
    _ds = [d for d in detail if d["position"] == _p]
    if _ds:
        print("   %-10s %7d %10.4f %10.4f"
              % (_p, len(_ds), _acc(_ds),
                 _acc(_ds, key=lambda d: TOOL_CATEGORY.get(d["gold"])
                      == TOOL_CATEGORY.get(d["pred"]))))
    else:
        print("   %-10s %7d        --         --" % (_p, 0))

print(NL2 + " per-tool. MIDDLE n=0 means UNMEASURED.")
print("   %-24s %11s %11s %11s %11s" % ("tool", "single", "first", "MIDDLE",
                                        "last"))
_unmeasured, _failing = [], []
for _t in sorted({d["gold"] for d in detail}):
    _rows = [d for d in detail if d["gold"] == _t]
    _cells = {}
    for _p in ("single", "first", "middle", "last"):
        _ds = [d for d in _rows if d["position"] == _p]
        _cells[_p] = ("%.2f (n=%2d)" % (_acc(_ds), len(_ds))) if _ds else "   --  "
    _mid = [d for d in _rows if d["position"] == "middle"]
    _flag = ""
    if not _mid and len(_rows) >= 6:
        _flag = "  <- UNMEASURED mid-goal"
        _unmeasured.append(_t)
    elif _mid and _acc(_mid) < 0.75:
        _flag = "  <- FAILS mid-goal"
        _failing.append((_t, round(_acc(_mid), 3), len(_mid)))
    print("   %-24s %11s %11s %11s %11s%s"
          % (_t, _cells["single"], _cells["first"], _cells["middle"],
             _cells["last"], _flag))

# A gate fitted on all rows is not a gate for the rows that actually fail.
_mid_all = [d for d in detail if d["position"] == "middle"]
if _mid_all:
    _mr = [d["conf"] for d in _mid_all if d["gold"] == d["pred"]]
    _mw = [d["conf"] for d in _mid_all if d["gold"] != d["pred"]]
    print(NL2 + " confidence on MIDDLE rows only (this is what FAST_PATH_"
          "CONFIDENCE must survive):")
    print("   correct mean %.4f (n=%d)"
          % (sum(_mr) / len(_mr), len(_mr)) if _mr else "   none correct")
    if _mw:
        print("   wrong   mean %.4f (n=%d)  max %.4f"
              % (sum(_mw) / len(_mw), len(_mw), max(_mw)))
        print("   -> a threshold below %.4f does NOT reject the worst mid-goal"
              % max(_mw))
        print("      error. The category head's equivalent errors sat at")
        print("      0.846-0.959, far above its 0.35 gate, so they were acted")
        print("      on rather than deferred. Do not raise the fast path's")
        print("      share of decisions until this line is acceptable.")
    else:
        print("   no mid-goal errors")

report["by_position"] = {
    p: ({"n": len([d for d in detail if d["position"] == p]),
         "exact": round(_acc([d for d in detail if d["position"] == p]), 4)}
        if [d for d in detail if d["position"] == p] else None)
    for p in ("single", "first", "middle", "last")}
report["tool_position"] = {}
for _t in sorted({d["gold"] for d in detail}):
    _rows = [d for d in detail if d["gold"] == _t]
    report["tool_position"][_t] = {
        p: ({"n": len([d for d in _rows if d["position"] == p]),
             "exact": round(_acc([d for d in _rows if d["position"] == p]), 4)}
            if [d for d in _rows if d["position"] == p] else None)
        for p in ("single", "first", "middle", "last")}
report["mid_goal_unmeasured_tools"] = _unmeasured
report["mid_goal_failing_tools"] = _failing
if _mid_all:
    _mw2 = [d["conf"] for d in _mid_all if d["gold"] != d["pred"]]
    report["mid_goal_worst_wrong_conf"] = round(max(_mw2), 4) if _mw2 else None

with io.open("/kaggle/working/tool_head_report.json", "w",
             encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print(NL2 + "tool_head_report.json rewritten with by_position + tool_position.")
