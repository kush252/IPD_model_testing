"""Derive cell5_eval_v4.py from cell5_eval_v3.py.

The eval LOGIC is not retyped: it is the v3 file with the stale anchors
swapped for checkpoint-v2's numbers, plus one appended section that measures
the thing this retrain exists to fix. Keeping it a derivation rather than a
rewrite means the three headline numbers are computed by byte-identical code
to the ones already in RESULTS.md, so a difference in the output is a
difference in the model and not in the metric.
"""
import io
import json
import sys

SRC = "research/kaggle/cell5_eval_v3.py"
DST = "research/kaggle/cell5_eval_v4.py"

NL = chr(10)

# tool -> category, lifted from src/tools/registry.py::_TOOL_CATEGORY.
# Inlined because the Kaggle session has no copy of the repo. Checked against
# the registry at build time by research/kaggle/make_eval_v4.py itself.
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

HEADER_OLD = """#  THE ANCHORS TO BEAT (all measured on the PREVIOUS checkpoint, see RESULTS.md)
#
#    overall accuracy        0.946   <- on the OLD 417-row-ago bench. NOT comparable.
#    overall macro-F1        0.943   <- same caveat
#    empty-DONE slice        0.961   (n=228)   expect roughly flat
#    STEP slice              ~0.530  (n=300 composed)  *** THE NUMBER ***
#    per-axis pooled         0.912   (5/7 axes fully correct)
#    mean confidence         0.842   (242/257 cleared 0.72)
#
#  Overall accuracy may well DROP a little. Bench is now stratified by chain depth,
#  so it is a harder distribution than the one 0.946 was measured on. A drop there
#  with a rise in STEP is a win, not a regression. Do not read the first row alone."""

HEADER_NEW = """#  THE ANCHORS (checkpoint v2, bench = 417 rows; see RESULTS.md and
#  research/gap_v2_baseline.json)
#
#    overall accuracy        0.976   (n=417)
#    overall macro-F1        0.974
#    empty-DONE slice        0.989   (n=265, majority 0.226)
#    STEP slice              0.939   (n=115, majority 0.513)
#    per-axis pooled         0.940   (6/7 axes fully correct)
#    GAP slice               0.963   (n=108, majority 0.407)
#    SAME slice              0.932   (n= 44, majority 0.386)
#
#  *** READ THIS BEFORE READING ANY DELTA ***
#
#  Different training data AND a different bench. Every split changed:
#
#      cat_train  1722 -> 1959      cat_bench  417 -> 408
#      cat_eval    308 ->  408      STEP rows  115 ->  125
#
#  So the deltas below are NOT apples-to-apples. A large drop still means
#  something; a +/-0.01 wobble does not.
#
#  WHAT THE DEFECT ACTUALLY IS -- a correction worth reading
#
#  It was first described as "the model will not follow a goal's remaining
#  clause once the first clause is done", i.e. a class-TRANSITION problem.
#  Scoring v2's own saved predictions on the transition metric shows that is
#  wrong: v2's GAP accuracy is 0.963 and it is 100% correct on 8 of its 9 gap
#  pairs. It switches class perfectly well.
#
#  All 10 of v2's errors are two things, neither of them a transition problem:
#
#    7 rows   gold=browser, pred=interaction, tool=open_url
#               4 after open_application_cmd  (application -> browser)
#               3 after search_browser        (browser -> browser, SAME class)
#             6 of the 7 at confidence 0.90-0.94, so no gate would catch them.
#    3 rows   "bring up file explorer" and two typo variants: gold=application,
#             pred=file_explorer, axis=url_vs_app. That is an unsettled
#             labelling convention, not a model error.
#
#  Because 3 of the 7 are SAME-class, a gap/transition metric puts them in the
#  wrong bucket and misses them. The real shape is: `open_url` was 19 of 158
#  browser continuations in v2's training data, so the model learned it as an
#  OPENER and never as a next action -- whatever preceded it.
#
#  What this build changed, measured by research/probe_continuation.py:
#      open_url as a continuation   19/158 (12%)  ->  34/70 (48.6%)
#      bench has 10 open_url continuation rows, enough to detect the failure
#
#  So read, in this order: the browser-as-continuation slice and the open_url
#  rows at the bottom of this cell; then GAP next to SAME, to check the fix was
#  not bought by making the model switch class indiscriminately."""

DEPTH_OLD = (
    'print("' + chr(92) + 'n   Previous checkpoint fell 0.556 -> 0.469 -> 0.488 as depth rose.")' + NL
    + 'print("   If accuracy still falls with depth, the history is still being ignored.")'
)
DEPTH_NEW = (
    'print("' + chr(92) + 'n   ckpt v2 ran 0.989 / 0.929 / 1.000 at depths 0 / 1 / 2 -- the decay")' + NL
    + 'print("   the untrained model showed (0.556 -> 0.469 -> 0.488) was already gone.")' + NL
    + 'print("   Watch instead for depth 1-2 FALLING now: the gap rows make those")' + NL
    + 'print("   slices genuinely harder, because the next class no longer follows")' + NL
    + 'print("   from the last one. A small drop here bought with a big GAP rise is")' + NL
    + 'print("   the trade this run is making on purpose.")'
)

SKEW_OLD = (
    'print("' + chr(92) + 'n   Previously: application 68 gold / 138 pred (2.03x),")' + NL
    + 'print("               interaction 153 gold / 61 pred (0.40x).")' + NL
    + 'print("   It was reading the goal' + "'" + 's FIRST action and ignoring what was already done.")'
)
SKEW_NEW = (
    'print("' + chr(92) + 'n   Untrained: application 2.03x over, interaction 0.40x under -- it")' + NL
    + 'print("   read the goal' + "'" + 's FIRST action and ignored what was already done.")' + NL
    + 'print("   ckpt v2 fixed that: every ratio landed in 0.93-1.07. A ratio drifting")' + NL
    + 'print("   out again on THIS bench means the gap rows traded one prior for")' + NL
    + 'print("   another, which would be a regression dressed up as a fix.")'
)

SUBS = [
    (HEADER_OLD, HEADER_NEW),
    ("STEP_BASELINE = 0.530          # previous checkpoint, composed STEP rows",
     "STEP_BASELINE = 0.939          # ckpt v2, on the 417-row bench (n=115)"),
    ("EMPTY_BASELINE = 0.961         # previous checkpoint, empty-DONE slice",
     "EMPTY_BASELINE = 0.989         # ckpt v2, empty-DONE slice (n=179)"),
    ("AXIS_BASELINE = 0.912          # previous checkpoint, pooled minimal pairs",
     "AXIS_BASELINE = 0.940          # ckpt v2, pooled minimal pairs (6/7 axes)"),
    ('(prev 0.943, on an easier bench -- see header)',
     '(ckpt v2 0.974, DIFFERENT bench)'),
    (DEPTH_OLD, DEPTH_NEW),
    (SKEW_OLD, SKEW_NEW),
    ('(prev %.3f pooled, 5/7 axes)', '(ckpt v2 %.3f pooled, 6/7 axes)'),
    ('(prev 5/7)', '(ckpt v2 6/7)'),
    ('(prev %.3f)', '(ckpt v2 %.3f)'),
    ('<- previously 0.059, i.e. no signal',
     '<- untrained 0.059 = no signal'),
    ("preds_bench_v3.csv", "preds_bench_v4.csv"),
    ("report_v3.json", "report_v4.json"),
]

# The appended section. This is the only genuinely new measurement.
GAP_SECTION = '''

# ===========================================================================
#  THE GAP-TRANSITION SLICE  --  the reason this retrain happened
# ===========================================================================
#  A "gap" row is a STEP row where the class of the NEXT: step differs from the
#  class of the last tool in DONE:. Those are the rows where predicting the
#  marginal is wrong, and they are the rows ckpt v2 got wrong. Before this
#  dataset version they barely existed, so 0.939 was measured almost entirely
#  on rows where staying put was the right answer.
#
#  The tool -> category map is inlined (the Kaggle session has no repo copy); it
#  is checked against src/tools/registry.py by research/kaggle/make_eval_v4.py.
#
#  Read the SAME-class row too. If GAP went up while SAME went down, the model
#  has learned to switch classes indiscriminately, which is the opposite error
#  and just as broken.
# ===========================================================================
TOOL_CATEGORY = __TOOL_CATEGORY__

import re as _re

_DONE_LINE = _re.compile(r"^\\s*\\d+\\.\\s*(\\S+)\\s*->")


def _last_done_tool(text):
    body = text.split("DONE:", 1)[1].split("NEXT:", 1)[0] if "DONE:" in text else ""
    tools = [m.group(1) for m in (_DONE_LINE.match(ln) for ln in body.split(chr(10)))
             if m]
    return tools[-1] if tools else None


_unmapped = set()
for d in detail:
    t = _last_done_tool(d["text"])
    d["prev_tool"] = t
    if t is None:
        d["transition"] = "none"          # empty DONE:, nothing to continue from
        continue
    prev_cat = TOOL_CATEGORY.get(t)
    if prev_cat is None:
        _unmapped.add(t)
        d["transition"] = "unmapped"
        continue
    d["prev_cat"] = prev_cat
    d["transition"] = "gap" if prev_cat != d["gold"] else "same"

print(chr(10) + "=" * 74)
print(" GAP vs SAME transitions   *** THE NUMBER THIS RUN EXISTS TO MOVE ***")
print("=" * 74)
if _unmapped:
    print("   WARNING: %d tool name(s) not in TOOL_CATEGORY: %s"
          % (len(_unmapped), sorted(_unmapped)))
    print("   Those rows are excluded below. Fix the map before trusting this.")

gap = [d for d in detail if d.get("transition") == "gap"]
same = [d for d in detail if d.get("transition") == "same"]

# built unconditionally so the report can serialise it either way
_bp = collections.defaultdict(list)
for d in gap:
    _bp[(d.get("prev_cat", "?"), d["gold"])].append(d)

print("                        n     acc     majority   skill")
for nm, ds in (("GAP (class switch)", gap), ("SAME (class stays)", same)):
    if not ds:
        print("   %-20s  --    SLICE IS EMPTY -- the build did not produce these"
              % nm)
        continue
    a, mj = acc(ds), majority(ds)
    print("   %-20s %4d   %.3f    %.3f      %+.3f %s"
          % (nm, len(ds), a, mj, a - mj,
             "NO SKILL" if a - mj < 0.05 else "weak" if a - mj < 0.20 else "ok"))

if gap:
    print(chr(10) + "   gap accuracy by (from -> to) class pair:")
    for k in sorted(_bp, key=lambda k: (-len(_bp[k]), k)):
        v = _bp[k]
        print("      %-14s -> %-14s %2d/%2d = %.3f"
              % (k[0], k[1], sum(x["correct"] for x in v), len(v), acc(v)))

    _ge = [d for d in gap if not d["correct"]]
    print(chr(10) + "   gap errors (%d of %d):" % (len(_ge), len(gap)))
    for d in _ge:
        print("      from=%-13s gold=%-13s pred=%-13s conf=%.2f  %r"
              % (d.get("prev_cat", "?"), d["gold"], d["pred"], d["conf"],
                 d["text"].replace(chr(10), " | ")[:85]))

    print(chr(10) + "   ckpt v2 context: 7 of its 10 errors were exactly this, six of")
    print("   them at confidence 0.90-0.94 -- confidently wrong, so a gate would")
    print("   not have caught them. If gap accuracy is high now, check that the")
    print("   SAME slice did not pay for it.")

report["gap"] = ({"n": len(gap), "acc": round(acc(gap), 4),
                  "majority": round(majority(gap), 4)} if gap else None)
report["same"] = ({"n": len(same), "acc": round(acc(same), 4),
                   "majority": round(majority(same), 4)} if same else None)
report["gap_pairs"] = {"%s->%s" % k: [sum(x["correct"] for x in v), len(v)]
                       for k, v in sorted(_bp.items())}
report["transition_counts"] = dict(
    collections.Counter(d.get("transition", "?") for d in detail))
report["unmapped_tools"] = sorted(_unmapped)


# ===========================================================================
#  CONTINUATION vs OPENER  --  the slice that matches what actually broke
# ===========================================================================
#  v2's 7 real errors were all "predict this class as a NEXT action", and 3 of
#  them did not cross a class boundary, so the GAP slice above cannot see them.
#  This is the same question asked the right way: for each gold class, is the
#  model as good at choosing it mid-chain as it is at choosing it first?
#
#  A class with high opener accuracy and low continuation accuracy is the v2
#  failure, whether or not a class boundary was crossed.
# ===========================================================================
print(chr(10) + "=" * 74)
print(" accuracy as OPENER vs as CONTINUATION, by gold class")
print("=" * 74)
print("   v2 context: it answered `interaction` for 7 open_url continuations at")
print("   conf 0.90-0.94. Watch the `browser` continuation cell specifically.")
print()
print("   %-15s %18s %18s" % ("gold class", "opener (depth 0)", "continuation"))
for c in sorted({d["gold"] for d in detail}):
    o = [d for d in detail if d["gold"] == c and d["depth"] == 0]
    k = [d for d in detail if d["gold"] == c and d["depth"] > 0]
    def _f(ds):
        return "   --   (n=0)" if not ds else "%.3f (n=%3d)" % (acc(ds), len(ds))
    note = ""
    if o and k and acc(o) - acc(k) > 0.10:
        note = "  <- WORSE AS A CONTINUATION"
    print("   %-15s %18s %18s%s" % (c, _f(o), _f(k), note))

# The specific rows v2 got wrong, by tool. tool comes from meta_bench.
print(chr(10) + "   open_url rows (the exact v2 failure), by position:")
_ou = [d for d in detail if d["tool"] == "open_url"]
_ou_o = [d for d in _ou if d["depth"] == 0]
_ou_c = [d for d in _ou if d["depth"] > 0]
for nm, ds in (("as opener", _ou_o), ("as continuation", _ou_c)):
    if ds:
        print("      %-18s %2d/%2d = %.3f   mean conf %.3f"
              % (nm, sum(x["correct"] for x in ds), len(ds), acc(ds),
                 sum(x["conf"] for x in ds) / len(ds)))
    else:
        print("      %-18s no rows -- this bench cannot detect the v2 failure" % nm)
if _ou_c:
    _bad = [d for d in _ou_c if not d["correct"]]
    print("      v2 got 7 of these wrong. This checkpoint gets %d wrong." % len(_bad))
    for d in _bad:
        print("         pred=%-13s conf=%.2f  %r"
              % (d["pred"], d["conf"], d["text"].replace(chr(10), " | ")[:80]))

report["opener_vs_continuation"] = {}
for c in sorted({d["gold"] for d in detail}):
    o = [d for d in detail if d["gold"] == c and d["depth"] == 0]
    k = [d for d in detail if d["gold"] == c and d["depth"] > 0]
    report["opener_vs_continuation"][c] = {
        "opener": {"n": len(o), "acc": round(acc(o), 4)} if o else None,
        "continuation": {"n": len(k), "acc": round(acc(k), 4)} if k else None,
    }
report["open_url"] = {
    "opener": {"n": len(_ou_o), "acc": round(acc(_ou_o), 4)} if _ou_o else None,
    "continuation": ({"n": len(_ou_c), "acc": round(acc(_ou_c), 4),
                      "errors": len([d for d in _ou_c if not d["correct"]])}
                     if _ou_c else None),
    "v2_continuation_errors": 7,
}

with io.open("/kaggle/working/report_v4.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(report, indent=1))
print(chr(10) + "report_v4.json written (gap + continuation slices included).")
print("Paste it back into the chat -- that is the whole result.")
'''


def check_registry():
    """Fail loudly if the inlined map has drifted from the real registry.

    The map is copied, not imported, because the Kaggle session has no repo.
    A copy that silently goes stale would mislabel the gap slice, which is the
    one number this run exists to produce -- so verify it here, where the repo
    IS importable, and refuse to emit the cell if it disagrees.
    """
    sys.path.insert(0, "src")
    from tools.registry import _TOOL_CATEGORY
    if _TOOL_CATEGORY != TOOL_CATEGORY:
        only_reg = {k: v for k, v in _TOOL_CATEGORY.items()
                    if TOOL_CATEGORY.get(k) != v}
        only_here = {k: v for k, v in TOOL_CATEGORY.items()
                     if _TOOL_CATEGORY.get(k) != v}
        print("TOOL_CATEGORY has drifted from src/tools/registry.py")
        print("   in registry, not here (or different): %s" % only_reg)
        print("   here, not in registry (or different): %s" % only_here)
        return False
    print("TOOL_CATEGORY matches src/tools/registry.py (%d tools)"
          % len(TOOL_CATEGORY))
    return True


def main():
    if not check_registry():
        return 1
    src = io.open(SRC, encoding="utf-8").read()
    for old, new in SUBS:
        if old not in src:
            print("MISS: %r" % old[:90])
            return 1
        src = src.replace(old, new)

    gap = GAP_SECTION.replace(
        "__TOOL_CATEGORY__",
        json.dumps(TOOL_CATEGORY, indent=4, sort_keys=True))
    out = src + gap
    io.open(DST, "w", encoding="utf-8", newline=NL).write(out)
    print("wrote %s (%d chars, +%d appended)" % (DST, len(out), len(gap)))

    # Does it at least parse?
    compile(out, DST, "exec")
    print("compiles OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
