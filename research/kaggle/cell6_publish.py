# ── Cell 6: get the checkpoint out of the session ────────────────────────────
#
# WHY A DATASET AND NOT THE OUTPUT TAB
#   The browser download of a ~1.5 GB blob kept failing, and `kaggle kernels
#   output` 404s on an interactive run (Kaggle only retains retrievable output
#   for "Save & Run All"). A Dataset downloads over the CLI, which is resumable
#   and involves no browser.
#
#   kagglehub is already authenticated inside a Kaggle session. No token, no
#   secret, nothing pasted anywhere.
#
# KEEP IT PRIVATE.
#   The base checkpoint is Apache-2.0, but the training data is yours and
#   nothing here has been reviewed for release. dataset_upload creates private
#   by default -- do not change that.
#
# Run this AFTER the eval cell, so the evidence files exist and travel with the
# weights. A checkpoint without the numbers it scored is hard to trust later.
import os, shutil, json, io, kagglehub

HANDLE = "kushhhhhh16/laya-router-cat-v2"     # new handle: keeps the previous
                                              # checkpoint downloadable for the
                                              # before/after comparison

# --- sanity before uploading 1.5 GB ------------------------------------------
need = ["model.safetensors", "questions.json"]
missing = [f for f in need if not os.path.exists(os.path.join(OUT, f))]
if missing:
    raise SystemExit("%s is missing %s -- did training finish?" % (OUT, missing))

# The question spec is the one thing that makes the weights usable later. If it
# is not in the directory, inference has to guess the label order and will be
# silently wrong.
spec = json.load(io.open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
print("questions.json criteria:", spec["label"]["criteria"])

# Put the eval artifacts inside the checkpoint dir. They belong with it: they are
# the evidence for what it scores.
for f in ("preds_bench_v3.csv", "report_v3.json"):
    src = os.path.join("/kaggle/working", f)
    if os.path.exists(src):
        shutil.copy(src, OUT)
        print("bundled", f)
    else:
        print("WARNING: %s not found -- run the eval cell first" % f)

# A stale zip from an earlier session is dead weight in the upload.
for junk in ("laya-router-cat.zip", "laya-router-cat-v2.zip"):
    p = os.path.join("/kaggle/working", junk)
    if os.path.exists(p):
        os.remove(p)
        print("removed stale", junk)

size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(OUT) for f in fs)
print("\nuploading %.2f GB from %s" % (size / 1e9, OUT))

kagglehub.dataset_upload(
    HANDLE,
    OUT,
    version_notes="5-class state-conditioned router. laya 0.4.6, 4 epochs, rlcd, "
                  "1722 train rows (36.9% state-conditioned). Bench 417: overall "
                  "0.976, empty-DONE 0.989, STEP 0.939 (majority 0.513), per-axis "
                  "0.940 (6/7). See report_v3.json.",
)

print("\nuploaded. On the laptop, no browser involved:\n")
print("  ./venv/Scripts/kaggle.exe datasets download %s \\" % HANDLE)
print("      -p models/laya-router-cat-v2 --unzip")
print("\nthen re-score it locally against the same bench:\n")
print("  ./venv/Scripts/python.exe research/verify_checkpoint.py \\")
print("      models/laya-router-cat-v2")
