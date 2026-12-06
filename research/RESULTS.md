# Fine-tune results — state-conditioned router head

Run: Kaggle notebook `kushhhhhh16/laya-fine-tuning`, 2026-12-06 02:11 UTC, single
Tesla T4 (two visible, one used), `laya==0.4.6`, base
`convaiinnovations/laya` @ `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`.
Data: `kushhhhhh16/laya-router-data` → `cat_train.csv`. **Trained in 120 s.**

Config: `epochs=4, micro_batch=8, grad_accum=8, loss="rlcd", target_error=0.10`.
60 optimizer updates over 4 epochs; 941 train items + 104 auto-carved calibration
items (`calib_frac=0.1`) = the 1,045 rows the builder emitted.

---

## The headline

Held-out `cat_bench.csv`, 257 rows, families disjoint from train:

| Metric | Baseline (`state` arm, untrained) | Fine-tuned | Δ |
|---|---|---|---|
| Accuracy | 0.506 | **0.946** | +0.440 |
| **Macro-F1** | **0.380** | **0.943** | **+0.563** |
| Rows clearing the 0.72 gate | 0 / 257 | 242 / 257 | +242 |

The gate result is the one with product consequences. Before training, `brain.py`
threw away Laya's answer on 257 of 257 requests and fell through to the keyword
router; the model was never actually in the loop. It now clears on 94% of requests.

## Per-class recall — the collapse is gone

The untrained model predicted `application` for 170 of 257 rows (precision 0.39)
and `research` recall was 0.03. After training:

| Class | Recall | Predicted count (gold count) |
|---|---|---|
| application | 0.97 (68/70) | 77 (70) |
| browser | 0.89 (40/45) | 40 (45) |
| file_explorer | 1.00 (65/65) | 65 (65) |
| interaction | 0.85 (39/46) | 41 (46) |
| research | 1.00 (31/31) | 34 (31) |

Predicted distribution now tracks the gold distribution instead of collapsing onto
one class. `research`, the worst class in the baseline at 0.03, is perfect.
`interaction` at 0.85 is the weakest and is where the remaining errors live.

## By CheckList slice

| Slice | Score | Reading |
|---|---|---|
| INV | 48/48 = 1.00 | label-preserving rewordings survive |
| INV_var | 106/108 = 0.98 | …and so do the generated variants |
| DIR | 17/19 = 0.89 | label-*changing* minimal edits are followed |
| DIR_var | 33/36 = 0.92 | |
| MFT | 27/33 = **0.82** | weakest slice — see below |
| REC | 12/13 = 0.92 | recovery-from-failed-state rows |

**MFT being the weakest slice is the interesting result, and it is not good news
dressed up.** MFT is the *easiest* test type — plain single-function requests.
INV at 1.00 with MFT at 0.82 is the opposite of the usual failure signature
(memorised vocabulary = high MFT, low INV). It suggests the 6 failing MFT rows are
a labelling-convention problem rather than a generalisation problem, and the two
unresolved conventions in METHODOLOGY.md §8 are the first place to look:
whether bare `research X` also needs `read_research`, and `open_app` vs
`open_application_cmd`/`_gui` for a bare "open word". Those rows need reading
one by one before the 0.82 is attributed to the model.

---

## Two caveats that must travel with these numbers

### 1. The calibration temperature hit its clamp

```
RuntimeWarning: laya.train: choice calibration: the fitted temperature 5
is on the [0.5, 5] clamp
```

Temperature scaling fits a divisor for the logits; Laya clamps it to [0.5, 5] and
the fit landed *on* the upper bound. The raw head is more overconfident than the
clamp can correct, so the reported confidences are the best achievable inside the
clamp, not calibrated ones. In-sample calibration slice (104 items, **not**
held-out): accuracy 0.50 → 0.93, ECE 0.184 → 0.031, mean confidence 0.604 → 0.947.
The ECE looks excellent, but it is measured on the same slice the temperature was
fitted on, and the clamp warning says the fit was truncated.

Consequence: **mean confidence 0.842 and "242/257 cleared 0.72" are optimistic.**
Use them as evidence the gate is no longer dead, not as a calibrated probability.

### 2. `CONFIDENCE_THRESHOLD = 0.72` is now the wrong number

Laya's own `fit_abstention_thresholds` at `target_error=0.10` returned:

```
abstention_thresholds: {'choice:3-5': 0.313}
```

0.313, not 0.72. The shipped 0.72 was never fitted to anything — it is the value
that made the untrained model silent. It should be replaced with a threshold
re-fitted on the **held-out** bench, not the 104-item in-sample slice that produced
0.313, which is too small to trust on its own.

### 3. What has *not* been tested

- **Per-axis minimal-pair accuracy was not computed in the eval cell.** This is the
  ungameable metric (baseline 0.211 → 0.609, 0/7 → 3/7 axes fully correct) and it
  is the single most important missing number. 7 axes are present in bench:
  `search_vs_research`, `all_vs_files_only`, `bulk_vs_single`, `move_copy_rename`,
  `research_new_vs_stored`, `launch_method`, `type_vs_click`.
- **`cat6_train.csv` was not trained.** Only the 5-class head exists. The
  6-class deployable head with the `out_of_scope` abstention class is still unbuilt.
- **The external held-out set is still unreviewed.** 0.943 is measured on *our*
  paraphrases, split by family. The WAA+OSWorld rows in
  `research/external/out/review_desktop.csv` are the answer to "your paraphrases
  are your own" and nobody has reviewed them yet, so that claim is still open.
- The `done`-row head (termination) was not trained at all.

---

## Artifact: the 2026-12-06 02:11 checkpoint no longer exists

Verified, not assumed. Checked all four places it could be:

- `kaggle datasets list --mine` — only `laya-router-data` (42 KB of input CSVs)
- `kaggle kernels output kushhhhhh16/laya-fine-tuning` — **404**
- no local copy, no `models/` directory
- `kaggle models list --owner kushhhhhh16` — not registered there either

The run was **interactive, not committed**. Kaggle retains a retrievable
`/kaggle/working` only for a "Save & Run All" version, so the 1.6 GB checkpoint
lived solely in a session that has since timed out. The failing browser download
was never going to work; there was nothing on the other end of it.

**So the scores above are the run's own printed output, read back out of the
notebook's embedded cell outputs. They have not been independently reproduced, and
no weight from that run was ever downloaded or inspected.** `rlcd` samples during
training (`rl_samples=4`, sigma 0.4 → 0.1), so a re-run lands close but not
bit-identical.

### The fix, and the rerun

`research/kaggle/laya-router-train-v2.ipynb` (pushed as
`kushhhhhh16/laya-router-train-v2`, private) is the same recipe as a **committed**
run, so its output survives. Changes from the interactive version:

- Cell 6 no longer zips. On a committed run the zip is a second 1.5 GB copy inside
  `/kaggle/working`, and `kernels output` would download both it and the directory.
- Cell 7 added (`research/kaggle_cell7_followup.py`): per-axis minimal-pair
  accuracy, a threshold sweep on held-out bench with the coverage cost at each
  point, every error row printed with its `test_type`, and a `kagglehub`
  publish of the checkpoint as a **private** Dataset so it downloads over the CLI.

Retrieval once it completes:

```bash
./venv/Scripts/kaggle.exe datasets download kushhhhhh16/laya-router-cat -p models/ --unzip
# or, equivalently, from the committed run itself:
./venv/Scripts/kaggle.exe kernels output kushhhhhh16/laya-router-train-v2 -p models/
```

### Note for anyone reproducing this

The Kaggle CLI at 2.2.5 **no longer reads `~/.kaggle/kaggle.json`.** The token goes
in `~/.kaggle/access_token` as bare text, or `KAGGLE_API_TOKEN`, or use
`kaggle auth login` (OAuth). A valid token in `kaggle.json` fails with
"Authentication required to call the Kaggle API." and nothing points at the cause.
