# ── Cell 6 (v4): get the checkpoint out of the session ───────────────────────
#
# WHY A DATASET AND NOT THE OUTPUT TAB
#   The browser download of a ~1.5 GB blob kept failing. A Dataset downloads
#   over the CLI, which is resumable and involves no browser.
#
#   kagglehub is already authenticated inside a Kaggle session. No token, no
#   secret, nothing pasted anywhere.
#
# KEEP IT PRIVATE.
#   The base checkpoint is Apache-2.0, but the training data is the owner's and
#   nothing here has been reviewed for release. dataset_upload creates private
#   by default -- do not change that.
#
# New handle (…-v4), not a new version of …-v3: the before/after comparison
# needs both checkpoints downloadable at once, and a version bump would make
# the old weights awkward to fetch.
import io
import json
import os
import shutil

import kagglehub

HANDLE = "kushhhhhh16/laya-router-cat-v4"

need = ["model.safetensors", "questions.json"]
missing = [f for f in need if not os.path.exists(os.path.join(OUT, f))]
if missing:
    raise SystemExit("%s is missing %s -- did training finish?" % (OUT, missing))

# The question spec is the one thing that makes the weights usable later. Without
# it in the directory, inference has to guess the label order and will be
# silently wrong rather than loudly broken.
spec = json.load(io.open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
print("questions.json criteria:", spec["label"]["criteria"])
assert spec["label"]["criteria"] == ["application", "interaction", "browser",
                                     "research", "file_explorer"], \
    "the checkpoint's label order is not the one the repo expects"

# The eval artifacts travel inside the checkpoint dir: they are the evidence for
# what it scores, and a checkpoint without them is hard to trust months later.
for f in ("preds_bench_v5.csv", "report_v5.json"):
    src = os.path.join("/kaggle/working", f)
    if os.path.exists(src):
        shutil.copy(src, OUT)
        print("bundled", f)
    else:
        print("WARNING: %s not found -- run the eval cell first" % f)

for junk in ("laya-router-cat.zip", "laya-router-cat-v2.zip",
             "laya-router-cat-v4.zip"):
    p = os.path.join("/kaggle/working", junk)
    if os.path.exists(p):
        os.remove(p)
        print("removed stale", junk)

size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(OUT) for f in fs)
print("\nuploading %.2f GB from %s" % (size / 1e9, OUT))

# Read the headline numbers out of the report rather than hardcoding them, so the
# version notes cannot drift from what was actually measured.
_r = {}
_rp = os.path.join(OUT, "report_v5.json")
if os.path.exists(_rp):
    _r = json.load(io.open(_rp, encoding="utf-8"))
_gap = (_r.get("gap") or {})
notes = (
    "5-class state-conditioned router, trained on the gap-filled build "
    "(cat_train 2043, bench 504, gap transitions closed over the method axes, "
    "transition-stratified split, plus out- and in-edges and a --mid-share "
    "quota for the intents measured as starved mid-goal). laya 0.4.6, 4 "
    "epochs, rlcd -- same recipe as v2 and v3, only the data differs. "
    "overall %s | STEP %s | GAP %s (majority %s, n=%s). "
    "NOT comparable to v3's 0.995: different bench (408 -> 504 rows). "
    "The number that matters is report_v5.json by_position.middle and "
    "tool_position.open_url.middle, which v3's bench could not report."
    % (_r.get("overall_acc"), (_r.get("step") or {}).get("acc"),
       _gap.get("acc"), _gap.get("majority"), _gap.get("n"))
)
print("version notes:", notes)

kagglehub.dataset_upload(HANDLE, OUT, version_notes=notes)

print("\nuploaded. On the laptop, no browser involved:\n")
print("  ./venv/Scripts/kaggle.exe datasets download %s \\" % HANDLE)
print("      -p models/laya-router-cat-v4 --unzip")
print("\nthen re-score it locally against the same bench:\n")
print("  ./venv/Scripts/python.exe research/verify_v3.py   # retarget to v4 first")
