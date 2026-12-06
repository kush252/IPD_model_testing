# =============================================================================
#  Rescue the checkpoint from a LIVE interactive session
# =============================================================================
#  Use when /kaggle/working still holds the model but the browser download fails.
#  No retraining. No token. kagglehub is already authenticated inside a Kaggle
#  session, so this works with nothing pasted anywhere.
#
#  Uploads the DIRECTORY, not the zip. kagglehub.dataset_upload walks recursively
#  (gcs_upload.filtered_walk), so the "default dir-mode silently SKIPS
#  subdirectories" trap is a *kaggle CLI* problem and does not apply here --
#  verified by reading the installed source, not assumed. Uploading the directory
#  means `datasets download --unzip` hands back a loadable checkpoint instead of a
#  zip you have to unpack a second time.
#
#  KEEP IT PRIVATE (the default). The base checkpoint is Apache-2.0 but the
#  training data is yours and nothing here has been reviewed for release.
# =============================================================================
import os, kagglehub

MODEL = "/kaggle/working/laya-router-cat"
ZIP   = "/kaggle/working/laya-router-cat.zip"

assert os.path.isdir(MODEL), "no checkpoint dir at %s" % MODEL

# The zip is a second 1.5 GB copy of what we are about to upload. Drop it: it is
# 1.5 GB of the 20 GB /kaggle/working budget and it is not needed any more.
if os.path.exists(ZIP):
    os.remove(ZIP)
    print("removed the redundant zip (freed 1.5 GB)")

n = sum(len(fs) for _, _, fs in os.walk(MODEL))
size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(MODEL) for f in fs)
print("uploading %d files, %.2f GB" % (n, size / 1e9))

# Carry the eval artifacts along if Cell 7 already produced them -- they are the
# evidence for what this checkpoint scores and belong with it.
for f in ("preds_bench_trained.csv", "followup.json"):
    p = os.path.join("/kaggle/working", f)
    if os.path.exists(p):
        os.replace(p, os.path.join(MODEL, f))
        print("  bundled", f)

kagglehub.dataset_upload(
    "kushhhhhh16/laya-router-cat",
    MODEL,
    version_notes="5-class state-conditioned router head, interactive run "
                  "2026-12-06 02:11. laya 0.4.6, 4 epochs, rlcd, 941 train rows. "
                  "bench acc 0.946 / macro-F1 0.943.",
)
print("\ndone -- now on the laptop, no browser:")
print("  kaggle datasets download kushhhhhh16/laya-router-cat -p models/ --unzip")
