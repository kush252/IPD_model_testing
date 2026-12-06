# Fine-tuning Laya on Kaggle

## First: you cannot use both GPUs, and you don't need to

`laya/train.py` (v0.4.6) contains **no multi-GPU code** — no `DataParallel`, no
`DistributedDataParallel`, no `init_process_group`. `finetune()` resolves one device and
calls `model.to(dev)`. The only `torch.cuda.device_count()` anywhere in the package is
in `agent.py`, for picking an *inference* device.

`TrainConfig`'s docstring mentions 2 GPUs:

> *The notebook's effective batch of 64 is 8 per micro-batch x 2 GPUs x 4 accumulation
> steps; on one device that is `micro_batch=8, grad_accum=8`.*

That describes how the authors' original notebook reached batch 64 — not something
`finetune()` does for you. It also hands you the single-device equivalent, which is
exactly what `TrainConfig` already defaults to.

**And the job is small:** 1,045 training rows, a ~800 MB encoder. On one T4 this is
minutes. Writing DDP to use Kaggle's second card would cost more time than it saves.

**So:** select `GPU T4 x2` (same quota as P100, and you get a spare if one is busy) and
let it use `cuda:0`.

---

## Step 1 — upload the data

`research/dataset/kaggle_upload/` is already prepared (524 KB):

| file | rows | what it is |
|---|---|---|
| `cat_train.csv` | 1045 | 5-way category. **Train this first** — it's what the baseline measured, so the comparison is apples-to-apples. |
| `cat_eval.csv` | 237 | model selection |
| `cat_bench.csv` | 257 | held-out. **Only touch this at the end.** |
| `cat6_train.csv` | 1897 | 6-way: 5 categories + `goal_complete`. The deployable head. Train second. |
| `cat6_eval.csv` / `cat6_bench.csv` | 425 / 483 | as above |
| `meta_bench.csv` | 483 | CheckList test types, for slicing the result by MFT / INV / DIR |

On kaggle.com → **Datasets → New Dataset** → drag the whole folder in → name it
something like `laya-router-data`. Note the slug it gives you; the notebook path will be
`/kaggle/input/laya-router-data/`.

## Step 2 — notebook settings

New Notebook → right-hand panel:
- **Accelerator:** `GPU T4 x2`
- **Internet:** `On` (needed to pip-install and pull the base checkpoint — requires
  phone verification on your Kaggle account)
- Add your dataset via **+ Add Input**

Limits worth knowing: 12 h per session, ~30 GPU-hours/week, `/kaggle/working` caps at
20 GB. We need about 1 GB of that.

## Step 3 — the notebook

```python
# ── Cell 1: install ───────────────────────────────────────────────────────────
!pip install -q laya==0.4.6
```

```python
# ── Cell 2: confirm the GPU ───────────────────────────────────────────────────
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i))
# Expect 2 devices. Training will use cuda:0 only -- that is correct, not a bug.
```

```python
# ── Cell 3: base checkpoint ───────────────────────────────────────────────────
from huggingface_hub import snapshot_download
BASE = snapshot_download("convaiinnovations/laya")
print(BASE)
```

```python
# ── Cell 4: train ─────────────────────────────────────────────────────────────
import time
from laya.train import finetune, TrainConfig

DATA = "/kaggle/input/laya-router-data"        # <-- your dataset slug
OUT  = "/kaggle/working/laya-router-cat"

cfg = TrainConfig(
    epochs=4,
    micro_batch=8,      # single-device equivalent of the published 2-GPU recipe
    grad_accum=8,
    loss="rlcd",
    target_error=0.10,
)

t0 = time.time()
summary = finetune(
    data=f"{DATA}/cat_train.csv",
    model_dir=BASE,
    output_dir=OUT,
    config=cfg,
    device="cuda",
)
print(f"\ntrained in {time.time()-t0:.0f}s")
for k, v in summary.items():
    print(f"  {k}: {v}")
```

```python
# ── Cell 5: evaluate on the held-out bench split ──────────────────────────────
# CRITICAL: build the question EXACTLY as training did, or the score is meaningless.
# laya.train.rows_from_csv discovers labels "preserving order of appearance" in the
# TRAIN csv and uses a LIST of bare label names -- not prose descriptions -- with a
# fixed instruction string. Bench has a different order of appearance, so the label
# order must come from cat_train.csv.
import csv, collections, laya

def label_order(path):
    seen, labels = set(), []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = r["label"].strip()
            if v and v not in seen:
                seen.add(v); labels.append(v)
    return labels

LABELS = label_order(f"{DATA}/cat_train.csv")
print("label order from training:", LABELS)

QUESTIONS = {"label": {
    "type": "choice",
    "instructions": "Classify the input into the correct category.",   # laya's default
    "criteria": LABELS,
}}

router = laya.load(OUT, device="cuda")

rows = list(csv.DictReader(open(f"{DATA}/cat_bench.csv", encoding="utf-8-sig")))
meta = {m["text"]: m for m in csv.DictReader(
    open(f"{DATA}/meta_bench.csv", encoding="utf-8-sig"))}

preds, confs = [], []
for r in rows:
    a = router.predict(r["text"], QUESTIONS)["answers"]["label"]
    preds.append(a["choice"]); confs.append(float(a.get("confidence", 1.0)))

gold = [r["label"] for r in rows]
acc  = sum(g == p for g, p in zip(gold, preds)) / len(gold)

def macro_f1(gold, preds):
    f1s = []
    for c in sorted(set(gold)):
        tp = sum(1 for g, p in zip(gold, preds) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, preds) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, preds) if g == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1s) / len(f1s)

print(f"\naccuracy  {acc:.3f}      <- baseline 0.506")
print(f"macro-F1  {macro_f1(gold, preds):.3f}      <- baseline 0.380  *** THE NUMBER ***")
print(f"mean conf {sum(confs)/len(confs):.3f}  | cleared 0.72: "
      f"{sum(c >= 0.72 for c in confs)}/{len(confs)}   <- baseline 0/257")

# Per-class recall: the baseline collapsed onto `application` (170/257 predictions).
# If that is fixed, research/interaction/browser recall rises off the floor.
print("\nper-class recall:")
by = collections.defaultdict(list)
for g, p in zip(gold, preds):
    by[g].append(g == p)
for c in sorted(by):
    print(f"   {c:<14} {sum(by[c])}/{len(by[c])} = {sum(by[c])/len(by[c]):.2f}")

# By CheckList type: strong MFT with weak INV/DIR means it memorised vocabulary.
print("\nby test type:")
bt = collections.defaultdict(list)
for r, p in zip(rows, preds):
    bt[meta.get(r["text"], {}).get("test_type", "?")].append(r["label"] == p)
for t in sorted(bt):
    print(f"   {t:<9} {sum(bt[t])}/{len(bt[t])} = {sum(bt[t])/len(bt[t]):.2f}")

print("\npredicted distribution:", dict(collections.Counter(preds)))
```

```python
# ── Cell 6: get the model out ─────────────────────────────────────────────────
!du -sh /kaggle/working/laya-router-cat
!cd /kaggle/working && zip -qr laya-router-cat.zip laya-router-cat && ls -lh *.zip
# Then "Save Version" and download from the Output tab, or publish
# /kaggle/working as a Kaggle Dataset to reuse without re-training.
```

Then repeat cells 4–5 with `cat6_train.csv` / `cat6_bench.csv` for the deployable
6-way head.

---

## Step 4 - getting the trained model out

Check what you are moving first:

```python
!du -sh /kaggle/working/laya-router-cat
!ls -la /kaggle/working/laya-router-cat
```

Expect roughly 800 MB - 1 GB (safetensors + config JSON). Which route you want depends
on where the model needs to end up.

### Route A - onto your laptop, to wire into `brain.py`

1. **Save Version** (top right) -> *Save & Run All (Commit)*. Nothing in
   `/kaggle/working` survives the session otherwise.
2. When it finishes, open the notebook's **Output** tab.
3. Download `laya-router-cat.zip` (cell 6 already made it), or download the folder.
4. Unzip it next to the project and point `laya.load()` at that path.

This is what you want if the goal is running the fine-tuned router locally.

### Route B - as a Kaggle Dataset, to reuse inside Kaggle

Better when you want to evaluate in a fresh notebook, train the `cat6` head in a
second run, or just not retrain every time you reopen Kaggle.

**B1. From the UI (simplest, no API token):**

1. **Save Version** -> *Save & Run All (Commit)* and let it finish.
2. Notebook -> **Output** tab.
3. Click **New Dataset** (top right of the output panel).
4. Give it a title, pick visibility, **Create**.

Kaggle copies the output straight into a new dataset. In the next notebook, add it via
**+ Add Input** and load with:

```python
import laya
router = laya.load("/kaggle/input/laya-router-cat/laya-router-cat", device="cuda")
```

(Check the exact path with `!ls /kaggle/input/<slug>` - whether there is a nested folder
depends on how it was packaged.)

**B2. From the notebook with the API** (useful once you are iterating and want it
scripted):

First put your credentials in **Add-ons -> Secrets** as `KAGGLE_USERNAME` and
`KAGGLE_KEY` (from your kaggle.com account page -> *Create New Token*), then:

```python
import json, os
from kaggle_secrets import UserSecretsClient

us = UserSecretsClient()
os.environ["KAGGLE_USERNAME"] = us.get_secret("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"]      = us.get_secret("KAGGLE_KEY")

USER = os.environ["KAGGLE_USERNAME"]
SRC  = "/kaggle/working/laya-router-cat"
SLUG = "laya-router-cat"

with open(f"{SRC}/dataset-metadata.json", "w") as f:
    json.dump({
        "title": "Laya router fine-tuned (5-way category)",
        "id": f"{USER}/{SLUG}",
        "licenses": [{"name": "other"}],   # the base checkpoint is Apache-2.0
    }, f, indent=1)

# --dir-mode zip matters: the default ('skip') silently SKIPS subdirectories,
# so a nested checkpoint layout would upload incomplete.
!kaggle datasets create -p {SRC} --dir-mode zip
```

To push a later run over the same dataset instead of creating a second one:

```python
!kaggle datasets version -p {SRC} -m "epochs=6, cat6 head" --dir-mode zip
```

### Route C - when the browser download just will not work

A ~1 GB download from the Output tab fails often: the browser times out, or the
connection drops and there is no resume. Three ways around it, cheapest first.

**C1. Split it into browser-sized pieces (no tokens needed).**

In the notebook:

```python
!cd /kaggle/working && split -b 90M laya-router-cat.zip laya-part-
!ls -lh /kaggle/working/laya-part-*
!rm /kaggle/working/laya-router-cat.zip   # so the Output tab is not ~2 GB
```

Save Version, then download each `laya-part-aa`, `laya-part-ab`, ... from the Output
tab. Each is 90 MB, which browsers handle fine. Rejoin on your laptop in Git Bash
(order matters, and the glob sorts correctly):

```bash
cat laya-part-* > laya-router-cat.zip
unzip laya-router-cat.zip
```

The real advantage: if one piece fails you re-download only that piece.

**C2. Kaggle CLI from your laptop (most reliable overall).**

Skips the browser entirely. One-time setup:

1. kaggle.com -> your avatar -> **Settings** -> **API** -> *Create New Token*.
   This downloads `kaggle.json`.
2. Put it at `C:/Users/KUSH/.kaggle/kaggle.json`.
3. Install the CLI into the project venv:

```bash
./venv/Scripts/python.exe -m pip install kaggle
```

Then pull the notebook's committed output (the slug is from the notebook URL,
`kaggle.com/code/<user>/<slug>`):

```bash
./venv/Scripts/kaggle.exe kernels output <user>/<notebook-slug> -p ./laya-out
```

Or, if you published it as a Dataset via Route B:

```bash
./venv/Scripts/kaggle.exe datasets download -d <user>/laya-router-cat -p . --unzip
```

**C3. Hugging Face Hub as a relay (resumable, best on a bad connection).**

`huggingface_hub` is already installed locally, so only the upload side needs setting
up. Add an HF token (hf.co -> Settings -> Access Tokens, **write** scope) to Kaggle
**Add-ons -> Secrets** as `HF_TOKEN`, then in the notebook:

```python
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, create_repo

tok  = UserSecretsClient().get_secret("HF_TOKEN")
REPO = "<your-hf-username>/laya-router-cat"

create_repo(REPO, private=True, repo_type="model", token=tok, exist_ok=True)
HfApi().upload_folder(folder_path="/kaggle/working/laya-router-cat",
                      repo_id=REPO, repo_type="model", token=tok)
print("uploaded:", REPO)
```

Locally:

```bash
./venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('<your-hf-username>/laya-router-cat', token='hf_...'))"
```

`snapshot_download` resumes interrupted transfers and verifies file hashes, which the
browser does not. Keep the repo **private** - it holds a model trained on our data.

### Which to pick

Do **both**, in this order: B1 first (one click, and it means a crashed or expired
session has not cost you the training run), then A when you are ready to wire it in
locally. The download is ~1 GB, so there is no reason to do it more than once.

> Note on licensing if you ever make the dataset public: the base checkpoint
> `convaiinnovations/laya` is Apache-2.0, so a fine-tune of it carries that lineage.
> The training data is ours. Keep it **private** unless you have decided to release,
> since nothing here has been reviewed for publication yet.

---

> **This run has happened.** Results, caveats and what is still untested:
> [RESULTS.md](RESULTS.md). Macro-F1 **0.380 -> 0.943**, gate firing **0/257 ->
> 242/257**, trained in 120 s. The sections below are kept as the recipe; the
> "numbers to beat" table now has a third column with what was actually scored.

## Reference numbers to beat

Measured zero-shot on these exact 257 bench rows (`research/dataset/out/baseline.json`):

| arm | accuracy | macro-F1 |
|---|---|---|
| as shipped (4 criteria, request only) | 0.288 | 0.152 |
| request only, 5 categories | 0.370 | 0.262 |
| **full state, 5 categories** | **0.506** | **0.380** |
| **fine-tuned, full state** (2026-12-06) | **0.946** | **0.943** |

**Report macro-F1, not accuracy.** The zero-shot model predicted `application` for 170
of 257 rows, so accuracy is inflated by that class being 27% of bench.

Also watch:
- **Gate firing rate.** Zero-shot cleared 0.72 on 0/257. If the fine-tune doesn't raise
  confidence, the router is still dead in production regardless of accuracy.
- **`research` recall.** Zero-shot 0.03. It's the worst class and the one our
  augmentation targeted.
- **INV vs DIR vs MFT.** High MFT with low INV/DIR means it learned vocabulary, not
  meaning — the exact failure this dataset was built to detect.

---

## After training: the wiring, and a trap in it

**`brain.py` does not currently ask the question the model was trained on.** Two
mismatches, both of which would quietly wreck the fine-tuned model's accuracy:

1. **Criteria shape.** Training uses `"criteria": ["browser", "file_explorer", ...]` —
   a list of bare label names — with `instructions = "Classify the input into the
   correct category."` `brain.py` passes `CATEGORY_CRITERIA`, a dict of long prose
   descriptions, with its own instruction text. Different question, different rendering.
2. **Input text.** Training rows are the full rendered state (`GOAL:` / `DONE:` /
   `NEXT:`) from `src/agent/router/state_format.py`. `brain.py` passes the raw request.

So `categorize_with_laya` needs to send `render_state(goal, history)` **and** the
bare-label criteria list in the training order. Also:

3. `CATEGORY_CRITERIA` has only 4 keys — `file_explorer` is missing — and
   `graph.py`'s `categorize` edge has no `file_explorer_node`. Both need adding or 25%
   of real traffic stays unroutable.
4. `CONFIDENCE_THRESHOLD = 0.72` was never met by the base checkpoint. After training,
   re-fit it with `laya.calibrate.fit_temperature_map` and
   `fit_abstention_thresholds` rather than guessing. `MIN_TYPE_N = 10` is reachable;
   `MIN_BUCKET_N = 2000` is not, at this dataset size.

**The numbers moved, so all four of these are now worth doing.** Item 4 has an
answer to start from: `fit_abstention_thresholds` returned **0.313** at
`target_error=0.10`, but on the 104-item in-sample calibration slice. Re-fit on the
257 held-out bench rows before committing a value — `research/kaggle_cell7_followup.py`
section (B) sweeps it and reports the coverage cost at each threshold.

Note also that the fitted temperature landed **on the [0.5, 5] clamp**, so the
confidences are not calibrated, only improved. Do not treat 0.842 mean confidence as
a probability. See RESULTS.md.
