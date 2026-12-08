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

---

# Independent verification — the checkpoint was downloaded and re-scored locally

The browser download **did** work; both copies landed in `Downloads/`, byte-identical
at 1,554,121,943 bytes. Full CRC verification over all 20 zip entries: no corruption.
The session had not timed out and nothing needed retraining — I was wrong about that.

The zip stores the checkpoint **twice** (top level and `checkpoint_latest/`,
byte-identical), so the real artifact is ~808 MB, not 1.6 GB. Encoder is
**ModernBERT** (`hidden_size` 1024, fp32), not a 2.6B LLM, which is why it scores
257 rows on CPU in 108 s.

`research/verify_checkpoint.py` loads it and re-scores the same 257 held-out rows.
**Every figure reproduces exactly:**

| | local (CPU) | Kaggle self-report |
|---|---|---|
| accuracy | 0.946 | 0.946 |
| macro-F1 | 0.943 | 0.943 |
| cleared 0.72 | 242/257 | 242/257 |
| mean confidence | 0.842 | 0.842 |

Per-class recall and every CheckList slice also match to the digit. The numbers are
confirmed, not merely self-reported.

The checkpoint ships `questions.json`, so the exact training question format does not
have to be inferred or retyped:

```json
{"label": {"type": "choice",
           "instructions": "Classify the input into the correct category.",
           "criteria": ["application","interaction","browser","research","file_explorer"]}}
```

**`brain.py` should read this file from the checkpoint** rather than hardcode a copy.
Retyping it is how train/inference drift starts, and drift here is the original bug.

---

## The metric that was missing: per-axis minimal pairs

| axis | score | |
|---|---|---|
| all_vs_files_only | 6/6 = 1.000 | fully correct |
| bulk_vs_single | 7/7 = 1.000 | fully correct |
| launch_method | 14/14 = 1.000 | fully correct |
| move_copy_rename | 12/12 = 1.000 | fully correct |
| research_new_vs_stored | 6/6 = 1.000 | fully correct |
| **search_vs_research** | **3/6 = 0.500** | |
| **type_vs_click** | **4/6 = 0.667** | |
| **pooled** | **52/57 = 0.912** | baseline 0.609 |
| axes fully correct | **5/7** | baseline 3/7 |

This is the ungameable metric and it moved from 0.609 to 0.912. `search_vs_research`
was 0.00 in *both* baseline arms, so 0.50 is movement, but it remains the worst axis.

Its three failures are all one sentence — `find out the capital of peru`, gold
`search_browser` (browser), predicted `research`, at confidence 0.87–0.91. **That is
arguably a gold-label dispute rather than a model error.** "Find out X" is genuinely
ambiguous between a quick lookup and a research task, and the convention was never
settled (METHODOLOGY.md §8 item 6). Resolve the convention before counting these
against the model.

---

## Finding 1 — the confidence scores are close to useless for abstention

The threshold sweep on held-out data:

| threshold | coverage | accepted accuracy | error |
|---|---|---|---|
| 0.00 | 1.000 (257) | 0.946 | 0.054 |
| 0.50 | 0.965 (248) | 0.948 | 0.052 |
| 0.70 | 0.942 (242) | 0.959 | 0.041 |
| 0.85 | 0.739 (190) | 0.968 | 0.032 |
| 0.90 | 0.233 (60) | **0.933** | **0.067** |

The error rate is **essentially flat** from 0.00 to 0.85 — raising the gate buys
~1 point of accuracy for 26 points of coverage — and at 0.90 accuracy gets *worse*
than taking every prediction ungated. **10 of the 14 errors carry confidence ≥ 0.80**;
the model is confidently wrong. This is the calibration-clamp problem showing up as
behaviour, not just a warning string.

Consequences:

- **Do not re-tune `CONFIDENCE_THRESHOLD` and call abstention solved.** There is no
  threshold that separates right from wrong on this checkpoint. Keeping 0.72 is
  roughly free (coverage 0.942) but it is not doing the job it was put there for.
- **Abstention needs the `out_of_scope` class, not a confidence gate** — i.e. the
  untrained `cat6_train.csv` head. That reframes it from a tuning task to a training
  task.
- One genuine success: the lowest-confidence error in the whole set (0.10, a typo'd
  `Open the conteext menu`) *was* correctly flagged as doubtful. Confidence carries
  some signal at the very bottom of the range, just not at any useful operating point.

---

## Finding 2 — the state-conditioned case is both under-tested and weaker

This is the one that matters for the novelty claim, because state-conditioned routing
is the whole thesis.

Splitting bench by whether `DONE:` has any completed steps:

| slice | score | 95% Wilson CI |
|---|---|---|
| `DONE:` empty | 219/228 = **0.961** | [0.927, 0.979] |
| `DONE:` non-empty | 24/29 = **0.828** | [0.655, 0.924] |

The intervals are **just** non-overlapping (0.924 vs 0.927), so the gap is significant
at 95% but by a margin of 0.003. Treat it as suggestive, not settled.

The bigger problem is the denominator. DONE-state composition by split:

| split | rows | non-empty `DONE:` | % |
|---|---|---|---|
| cat_train | 1,045 | 192 | 18.4% |
| cat_eval | 237 | 49 | 20.7% |
| **cat_bench** | **257** | **29** | **11.3%** |

Two things follow, and neither is comfortable:

1. **The headline 0.943 is overwhelmingly a single-step routing score.** 89% of bench
   carries no execution history, so the metric the project leads with barely exercises
   the mechanism the project is about.
2. **Bench under-represents the state-conditioned case relative to train** (11.3% vs
   18.4%) — an artifact of splitting by goal family, not a deliberate choice. And at
   **29 rows the slice sits below the project's own `MIN_CLASS_ROWS = 30` floor.**
   By the standard already adopted in `build_dataset.py`, this slice is underpowered
   and should be reported as such.

### The failure signature

Four of the six MFT errors are **the same goal at four different `DONE:` depths**, and
the model answers `application` at every one:

```
GOAL: open notepad, write a summary of my upcoming schedule, and save it
  DONE: (nothing yet)                      gold browser(get_upcoming_events)  -> application  0.91
  DONE: get_upcoming_events, open_app      gold interaction(type_text)        -> application  0.90
  DONE: + type_text                        gold interaction(press_hotkey)     -> application  0.69
  DONE: research_topic -> OK (unverified)  gold browser(get_upcoming_events)  -> application  0.91
```

It has learned *"notepad → application"* from the goal string and is not reading
`DONE:` at all. On this family it is goal-anchored and state-blind — the precise
failure state conditioning exists to prevent. Confidence stays at 0.90 while being
wrong three times running.

The two `open_app` errors have the opposite shape (`DONE:` shows `search_browser` and
`take_screenshot` complete, gold is `open_app`, predicted `interaction`) — it jumped to
a later step. So it is not uniformly goal-anchored; it is unreliable once history
exists, in both directions.

---

## What this changes about what to do next

Re-ordered by what the evidence now supports:

1. **Generate multi-step / state-varying rows.** This is now the top priority, ahead
   of the external review. The dataset's weakest axis is the one the thesis depends on,
   and 29 bench rows cannot support a claim about it. Every authored goal that takes
   more than one tool should contribute a row at *each* `DONE:` depth, and the family
   split should stratify on DONE-depth so bench stops under-sampling it.
2. **Train the `cat6` head.** Abstention has to come from the `out_of_scope` class;
   Finding 1 rules out doing it with a confidence threshold.
3. **Settle the `search_vs_research` convention** before attributing that axis's 0.50
   to the model. Same for `type_vs_click`.
4. **Wire `brain.py`** — now with `questions.json` read from the checkpoint. Still
   required, still blocking everything downstream.
5. External review of the 488 WAA+OSWorld rows. Unchanged in importance, but it
   answers a different question (externally-authored phrasing) than the one Finding 2
   opens (state conditioning), and Finding 2 is now the weaker link.

### Reproduce

```bash
./venv/Scripts/python.exe research/verify_checkpoint.py   # ~2.5 min on CPU
```
Writes `research/verify_local.txt` and `research/verify_local.json` (all 14 errors with
confidences). Needs `models/laya-router-cat/` — git-ignored, 808 MB.

---

# Multi-step data: built, and it exposes a much bigger gap than 0.828 suggested

`research/dataset/compose_multistep.py` composes multi-step goals from material that
already existed — 33 intents, each with a tool anchor and 4–12 authored phrasings.

## What the composition is allowed to do

Chains are **walks over the 29 tool-to-tool transitions the owner actually authored**,
mined from the 53 real multi-step goals in `gold_sequences.py` and `seeds.py`, closed
under substitution within classes of interchangeable intents (the three `launch_*`
intents, `move/copy/rename/delete`, and so on). 78 transitions after closure.

Depth 2–3 is composed freely over that graph. **Depth 4+ re-phrases the owner's real
sequences whole**, because coherence turned out not to be an edge-local property: a
walk whose every single edge is authored still drifts across unrelated workflows once
it gets long. Two discarded versions are worth recording, since both looked fine in
code and only failed on reading the output:

| version | sample output | why discarded |
|---|---|---|
| maximise transition coverage | *"wait until a new email arrives and copy `<FILE>` to `<DIR2>`"* | maximising coverage selects, by construction, the least natural chains |
| 4 listing intents as one "interchangeable" class | *"list only the files in `<DIR>` then list the files in `<DIR>` then find `<FILE>`"* | search-by-name / enumerate / reveal-in-explorer / filenames-only are four different actions, not alternatives; treating them as one class closed the graph into a complete subgraph |
| free walks at depth 4–5 | *"do i have anything scheduled tomorrow and open `<APP>`, once that is done push the down arrow and look `<QUERY>` up on the web"* | five real transitions, one incoherent instruction |

Known residual defect: substituting within the hotkey class can pick a hotkey that
does not fit the workflow (*"key in `<TEXT>` then press alt f4"*). The **label** is
still correct (`press_hotkey` → interaction) and the sentence is still sayable, so it
is documented rather than filtered.

## The split now stratifies on depth

`split_families` keys on `(first category, chain depth)`. Previously it keyed on
category alone, which is how bench ended up with 11.3% state-conditioned rows against
train's 18.4% — the headline was measured on an easier distribution than the one
trained on, by luck rather than design.

| split | rows | non-empty `DONE:` before | after |
|---|---|---|---|
| cat_train | 1,045 → 1,722 | 18.4% | **36.9%** |
| cat_eval | 237 → 308 | 20.7% | **34.1%** |
| cat_bench | 257 → 417 | **11.3%** | **36.5%** |

Bench state-conditioned rows: **29 → 152**, comfortably past the project's own
`MIN_CLASS_ROWS = 30` floor. Bench depth coverage is 99 / 30 / 21 / 2 at depths
1 / 2 / 3 / 4 — depth 4 is still thin and should be read as indicative only.

Zero family overlap, zero identical-text overlap, 520 families (was 400), no bench
class below the 30-row floor.

### New `STEP` CheckList type

Any step row past the first is now tagged `STEP`, so the slice the thesis rests on is
reportable on its own instead of being pooled into `MFT`. Train 496 / eval 85 /
bench 115. The tag is deliberately **provenance-independent** — an earlier version
conditioned it on `status == "composed"`, which left the owner's own 53 multi-step
goals tagged `MFT`, understating the slice and overstating `MFT`. `MFT` now means what
CheckList means by it: one capability, no state.

---

## The result that matters: 0.530, not 0.828

The composed rows **did not exist when the checkpoint was trained**, so they are
guaranteed unseen however the re-split moved families. That makes them a clean
held-out measurement. (Scoring the old checkpoint on the *new* `cat_bench.csv` would
not be — those families may have been in the old train split. Not reported.)

Existing checkpoint, 300 composed `STEP` rows:

| slice | accuracy | n |
|---|---|---|
| empty `DONE:` bench rows | 0.961 | 228 |
| old state-conditioned slice | 0.828 | 29 |
| **new composed `STEP` rows** | **0.530** | **300** |

**The majority class in that sample is `interaction` at 153/300 = 0.510.** So 0.530 is
within two points of simply always guessing the most common label. On
state-conditioned continuations this checkpoint has **essentially no skill** — and the
29-row slice, at 0.828, was far too small to show it.

By depth: 0.556 (n=171) / 0.469 (n=81) / 0.488 (n=41) / 0.857 (n=7) at depths 1–4.

The `application` collapse is back, exactly as in the pre-training baseline: it
predicted `application` **138** times against a gold count of **68**, while predicting
`interaction` 61 times against a gold count of 153. That is the goal-anchored,
state-blind failure from Finding 2 reproduced at scale.

Confidence separates almost nothing here either: mean 0.742 when right, 0.683 when
wrong. Finding 1 holds on this slice too.

### The honest caveat

Composed goals are not only state-conditioned, they are also **longer and
multi-clause** than anything in the checkpoint's training set, so some of the drop is
distribution shift rather than state-blindness as such. Two things argue the state
component is real and large: accuracy *falls* as depth increases (0.556 → 0.469), and
the error is specifically over-prediction of the goal's first action. Either way the
remedy is the same — train on this material — so the distinction changes the
explanation, not the next step.

## What this means for the headline

**The 0.943 should not be reported on its own again.** It pools a slice where the
model is near-perfect with one where it has no skill, and the under-tested slice was
11% of bench. The honest report is three numbers: overall, empty-`DONE:`, and `STEP`.

### Reproduce

```bash
./venv/Scripts/python.exe research/dataset/compose_multistep.py   # -> out/multistep.json
./venv/Scripts/python.exe research/dataset/build_dataset.py       # -> out/*.csv
```
Both exit non-zero on any leakage, contradiction or unknown-tool condition, so a clean
exit is itself a check.

---

# Retrain on the expanded dataset: the gap closes, and a new one opens

Run of 2026-12-08, `laya-router-cat-v2`, 240 s on a Kaggle T4. Same recipe as before
(laya 0.4.6, 4 epochs, `micro_batch=8`, `grad_accum=8`, `loss="rlcd"`), the only change
being the data: `cat_train.csv` 1,045 → 1,722 rows, state-conditioned share 18.4% →
36.9%. Scored by `research/kaggle/cell5_eval_v3.py` on the 417-row bench.

**Independently verified.** The checkpoint was downloaded and re-scored on this
laptop's CPU, and the local run matched the Kaggle report on **all 49 fields** of
`report_v3.json` -- every slice, every per-axis figure, both prediction distributions,
the threshold candidate and the confidence separation.

The check deliberately does not reimplement the metric: `research/verify_v3.py`
executes `research/kaggle/cell5_eval_v3.py` unmodified against the downloaded weights
and diffs the result field by field, exiting non-zero on any difference. Computing
accuracy a second way and getting 0.976 would only show that two implementations
agree; the claim being tested is that the published run reproduces.

| slice | n | majority | before | after | Δ |
|---|---|---|---|---|---|
| overall accuracy | 417 | 0.245 | 0.946 \* | **0.976** | — \* |
| overall macro-F1 | 417 | — | 0.943 \* | **0.978** | — \* |
| empty-`DONE:` | 265 | 0.226 | 0.961 | **0.989** | +0.028 |
| **`STEP`** | 115 | 0.513 | **0.530** | **0.939** | **+0.409** |
| all stateful (depth ≥ 1) | 152 | 0.388 | — | 0.954 | — |
| per-axis minimal pairs | 50 | — | 0.912 | **0.940** | +0.028 |
| axes fully correct | 7 | — | 5/7 | **6/7** | +1 |

\* Not comparable. The before-figures were measured on the old 257-row bench; the new
bench is depth-stratified and 417 rows. Only the slice rows compare like with like.

The headline claim the dataset work was meant to support holds: the state-conditioned
slice went from **no skill** (0.530 against a 0.513 majority) to **0.939 against the
same 0.513 majority**. Accuracy no longer decays with depth — 0.989 / 0.929 / 1.000 at
depths 0 / 1 / 2. Depths 3 and 4 are 100% `interaction` and are not evidence of
anything; the eval cell labels them as such.

The old failure mode is gone. Predicted-to-gold ratios are now 0.93–1.07 across all
five classes, against `application` 2.03× and `interaction` 0.40× before.

## Reproducibility: the run is bit-exact

The Kaggle session died before the checkpoint was saved, so the whole notebook was
re-run from scratch. The second run reproduced the first exactly: `epoch_loss`
identical to all 16 significant figures
(`[0.7719571817565479, 0.4322318588887562, 0.4890548504598573, 0.37915895252706167]`),
temperature 4.776401996612549, the same 10 errors on the same rows at the same
confidences, and every slice figure unchanged. The only difference in the entire
output was wall-clock, 240 s versus 233 s.

`seed: 0` is in the training config, so this establishes **determinism, not
robustness**. It means the figures below are exactly regenerable. It says nothing
about how much of 0.976 is seed luck -- that needs a run at a different seed, which
has not been done.

## Caveat that has to travel with the 0.939

**68% of the clauses in composed bench goals appear verbatim as a clause in some
training goal** (151 of 222; measured by splitting on the nine connectors in
`compose_multistep.py`). Zero whole goals overlap and the family split is clean — the
*sequences* are genuinely unseen — but the building blocks are mostly shared, because
train and bench rows come from the same 33-intent, 202-phrasing bank.

So 0.939 supports a specific claim: *given clause vocabulary it has seen, recombined
into sequences it has not, the router picks the right next category.* That is
compositional generalisation over known primitives, which is a real result and the one
the architecture needs. It is **not** evidence that the router handles unfamiliar
phrasing in multi-step context. Only externally authored goals can show that, and the
488 WAA/OSWorld rows in `research/external/out/review_desktop.csv` are still unreviewed.

## The 10 errors are 2 problems, and one of them is self-inflicted

Seven of the ten are a single transition, six of them at confidence 0.90–0.94:

```
gold=browser pred=interaction  'run notepad via cmd, and then visit https://github.com'
                               DONE: 1. open_application_cmd -> OK
gold=browser pred=interaction  'search for the weather in mumbai then open youtube'
                               DONE: 1. search_browser -> OK
```

The cause is in the training data, and `compose_multistep.py` put it there. Counting
what category follows each opener in `cat_train.csv`:

| last completed tool | n | what comes next |
|---|---|---|
| `open_application_cmd` | 46 | `interaction` **46/46 — 100%** |
| `open_app` | 82 | `interaction` 77, `browser` 5 |
| `open_application_gui` | 52 | `interaction` 44, `browser` 8 |
| `search_browser` | 47 | `interaction` 37, `application` 7, `browser` 3 |

`open_url` is the thinnest browser continuation in training — 19 rows of 158 — and it
is the only one that fails. The `NEEDS_WINDOW` constraint in the composer says a
keyboard or mouse action must follow an opener, so the generator never produced
"open an app, then navigate to a URL" and the model learned that it cannot happen.

This is the **mirror image of the original defect**. Before, the router ignored the
history and answered from the goal's first action. Now it over-trusts the transition
prior and ignores an explicit remaining clause in the goal. Same underlying failure to
balance the two signals, pointing the other way. It also explains the one axis still
failing, `url_vs_app` at 8/11 — the same confusion, measured a second way.

The remaining three errors are one labelling dispute, not model error:

```
gold=application pred=file_explorer  'bring up file explorer'   conf 0.67
gold=application pred=file_explorer  'brnig up file explorer'   conf 0.55
gold=application pred=file_explorer  'pls bring up file explorer?'  conf 0.58
```

Gold says `application` because launching File Explorer is `open_app`. The model says
`file_explorer`. This is the unresolved `open_app` vs `file_explorer` convention
question, now costing measurable accuracy. The low confidence (0.55–0.67) suggests the
model finds it genuinely ambiguous too. **Settle the convention before counting these
as errors.**

## Finding 1 is not resolved — it is untestable at this error rate

The threshold sweep reports "lowest threshold with ≤10% error and ≥50% coverage: 0.00".
That is degenerate: overall accuracy is 0.976, so *every* threshold clears a 10% error
bar, and the sweep selects the one with the most coverage. **0.00 means never abstain.**
It is not a fitted gate.

Confidence separation did improve, 0.059 → 0.123 (mean 0.932 when right, 0.808 when
wrong), but that is computed over **10 wrong rows**. No threshold conclusion should be
drawn from it. Laya's own `temperature` for this run is 4.776 and its calibration
metrics (ECE 0.004) are `is_held_out: False`, in-sample over 172 items — good practice
to note, not evidence.

Abstention still has to come from an `out_of_scope` **class**, which the dataset does
not contain. `cat6`'s sixth class is `goal_complete` — termination — which is a
different decision.

## What to do next, in order

1. **Re-score the checkpoint locally**, as was done for the previous one, before any of
   these numbers are quoted outside this file.
2. **Fix the `open_url` gap.** Relax `NEEDS_WINDOW` in `compose_multistep.py` so an
   opener can be followed by navigation, and add explicit "open X, then go to `<URL>`"
   chains. This is the highest-value data change and it is small.
3. **Settle `open_app` vs `file_explorer`**, and `search_vs_research`, as conventions.
   Three of ten errors are the first one.
4. **Review the 488 external rows.** They are now the only way to test the thing the
   68% clause-overlap figure says is untested.
5. Deepen bench at depth ≥ 3 with non-`interaction` endings, so the depth trend stays
   readable past depth 2.

---

# Checkpoint v3 — the diagnosis was wrong, and fixing it fixed the model

Everything above this line describes checkpoint **v2** and the dataset it was trained
on. This section covers **v3**, and it starts by retracting a claim made above.

## The claim that was wrong

The section "The 10 errors are 2 problems" reads v2's failures as a *transition*
defect: the router "does not follow a goal's remaining clause once the first clause
is done." Every later decision followed from that reading — the `GAP_TRANSITIONS`
table, the gap/same metric, the stratification work.

It is not what the data says. `research/gap_v2_baseline.py` re-scores v2's own saved
per-row predictions (`fine_tune_output/preds_bench_v3.csv`) on a transition metric —
no GPU, no re-inference, exactly reproducible:

| v2 on the 417-row bench | n | acc | majority |
|---|---|---|---|
| GAP (the class changes) | 108 | **0.963** | 0.407 |
| SAME (the class stays) | 44 | 0.932 | 0.386 |
| none (empty `DONE:`) | 265 | 0.989 | 0.226 |

v2 is **100% correct on 8 of its 9 gap pairs**. It switches class perfectly well.
All ten of its errors are two unrelated things:

- **7 rows** — `gold=browser`, `pred=interaction`, `tool=open_url`. Four of them
  follow `open_application_cmd` (a class switch); **three follow `search_browser`,
  which is `browser → browser` and not a class switch at all.** Six of the seven are
  at confidence 0.90–0.94, so no abstention gate could have caught them.
- **3 rows** — `"bring up file explorer"` and two typo variants, `axis=url_vs_app`.
  An unsettled labelling convention, not a model error.

Because three of the seven do not cross a class boundary, a transition metric puts
them in the *wrong bucket* and cannot see them. The real shape is per-tool and
positional: `open_url` was 19 of 158 browser continuations in v2's training data, so
the model learned it as an **opener** and never as a **next action** — whatever
preceded it. `research/probe_continuation.py` measures this directly and is the probe
that should have been written first.

## Two data bugs that would have made the retrain a no-op

Both were invisible in every split statistic the build already printed
(`family_overlap: 0`, `identical_text_overlap: 0`, depth shares matching).

**1. The split did not stratify on the transition.** `split_families` keyed on
`(first category, multi/single)`. Only a handful of families carry any given
cross-class transition, so a 70/15/15 draw can put all of them in one split. Adding
gap chains to teach `application → browser` took it from **13 train rows to 3, with 8
in bench** — the exact opposite of the intent. Now stratified on the family's
globally *rarest* transition as well. Keying on the whole transition set instead
would shatter the strata into singletons, and a stratum of one family gets no bench
row at all, which reintroduces the blind spot by another route.

**2. Gap edges were added to the graph and then sampled away.** 12 edges produce 12
length-2 chains out of 419 enumerated, and `by_len[L][:quota]` over a shuffled list
keeps them at that few percent. Deep chains come from `authored_sequences` and contain
none at all. **Adding an edge to the graph is not the same as putting it in the data.**
Fixed three ways: `--gap-share 0.5` reserves half of each length quota,
`--gap-per-family 4` gives those chains more phrasings (families stay whole, so the
leakage guarantee is untouched), and `GAP_TRANSITIONS` is now closed over the
interchangeable classes, 12 → 28 edges.

That last one reverses a decision recorded in `compose_multistep.py` not to close the
gap table. The old reasoning was that closure "would invent shapes no measurement
asked for". Two things make that wrong for this table: it was **already half-closed by
hand** (`(launch_app, visit_site)` written out once per opener), and what varies under
closure here is the *method* axis — `app`/`cmd`/`menu`, `list`/`files-only` — not the
intent. "List the files in D then open notepad" and "...then open notepad via cmd" are
the same instruction, and `launch_method` is an axis the bench's own minimal pairs
already test.

Measured effect: `open_url` as a continuation went from **19/158 (12%) to 34/70
(48.6%)**, and bench gained 10 `open_url` continuation rows — enough to detect the
failure.

## The result, as a controlled comparison

The new bench is 408 rows, not 417, so v3-vs-v2 is not comparable as published.
`research/run_eval_local.py` executes the eval cell **unmodified** against v2 on the
**new** bench, which holds the bench fixed and leaves the training data as the only
variable. Same recipe both sides: laya 0.4.6, 4 epochs, `rlcd`, seed 0.

| slice | v2 | v3 | |
|---|---|---|---|
| overall accuracy | 0.907 | **0.995** | |
| overall macro-F1 | 0.911 | **0.996** | |
| empty-`DONE:` | 0.960 | **0.996** | |
| **STEP** | 0.776 | **0.992** | |
| STEP macro-F1 | 0.654 | **0.987** | |
| GAP (class switch) | 0.795 | **1.000** | all 11 pairs 11/11 |
| SAME (class stays) | 0.931 | **0.966** | went *up* — GAP was not bought here |
| per-axis pooled | 0.919 | **1.000** | 5/5 axes vs 4/5 |
| `open_url` as **opener** | 1.000 | 1.000 | |
| `open_url` as **continuation** | **0.000** | **0.900** | v2: 0/10. v3: 9/10 |

The `open_url` row is the whole result. v2 scored **15/15 as an opener and 0/10 as a
continuation** — about as clean a confirmation of "learned positionally, not
semantically" as a bench can give.

Depth decay is gone: 0.996 / 0.991 / 1.000 at depths 0 / 1 / 2. Prediction skew is
gone: every class within 1 of its gold count. Two independent Kaggle sessions at the
same seed produced **identical values on all 21 report fields**, so this is
determinism, not seed robustness — the same distinction recorded for v2.

The three failures seen outside the bench are fixed in the live agent code path:

| goal, first step already done | v2 | v3 |
|---|---|---|
| list files in `D:\Kush`, **then open notepad** | `file_explorer` 0.943 ✗ | `application` 0.944 ✓ |
| notepad via cmd, **then github.com** | `interaction` 0.940 ✗ | `browser` 0.878 ✓ |
| search weather, **then open youtube** | `interaction` ✗ | `browser` 0.764 ✓ |

## Finding 1 is resolved — confidence is now a usable gate

The two earlier attempts failed for opposite reasons: untrained, confidence carried no
signal (separation 0.059); at v2, six of ten errors sat at 0.90–0.94, and a gate
cannot catch a confidently wrong row.

v3's two errors sit at **0.087 and 0.212**. Its lowest *correct* prediction sits at
**0.514**. Separation **0.795**. So `(0.2123, 0.5140)` is an **empty band**, and every
threshold inside it behaves identically: 99.5% coverage, zero errors accepted, zero
correct rows needlessly rejected. `CONFIDENCE_THRESHOLD` is now **0.35**, near the
band's middle, so it has margin on both sides rather than sitting on an observed value.

0.72 was also costing *speed*: it fell above the lowest correct confidence, so ~2.2% of
rows — all of them right — were being pushed into the SLM fallback, the slowest thing
in the loop. laya's own in-sample calibration independently fitted 0.5118, the bottom
edge of the same distribution.

**Honest limit:** fitted on 2 errors, which is 2 points. Leave-one-out catches 1 of 2.
This is a defensible default, not a calibrated value, and the band's *width* is doing
the work rather than its centre. Abstention still has no `out_of_scope` class to fall
back on.

## The bench is now saturated, and that is the binding limitation

Two errors in 408 rows. At that error rate the bench can no longer discriminate between
a good checkpoint and a better one, and the 68% clause-overlap caveat recorded for v2
becomes the dominant constraint rather than a footnote: 0.995 demonstrates composition
over **known primitives**, not robustness to unfamiliar phrasing.

The one remaining error worth reading is `"pencil in a cal with the team on monday"` —
gold `browser` (`create_event`), predicted `interaction` at 0.212. The correctly spelt
`"pencil in a call..."` is right at 0.571. A single typo flips it, which is a real
robustness finding on the `INV` axis and the kind of thing the external review set
exists to measure.

`research/probe_continuation.py` also reports a gap this build did **not** close:
`research_topic` has 97 opener rows and **0** continuation rows in train, and 37/0 in
bench. "Research X after doing Y" is therefore neither trained nor testable — the same
shape as the `open_url` failure, still open. It was left alone deliberately:
`research_new` is MUTEX with `web_search`, and the `search_vs_research` convention is
unsettled, so fixing it blind would bake in a labelling choice nobody has made.

## Speed: five levers measured, five rejected

`research/probe_prefix.py` replaces the correlation-only reading above
(`correlation(latency, OUTPUT tokens) = +1.000`) with Ollama's own per-request
breakdown, which does not need inferring:

```
34 tools, cold prompt      wall 24.7s = prompt 11.3s + decode 13.4s
the same prompt again      wall 13.7s = prompt  0.2s + decode 13.4s
```

So prompt processing is roughly **half** a call, not a negligible part of it — and the
earlier reading was measured over a range where that half was partly hidden. But it
cannot be cached away: **Ollama reuses the KV cache only on an exact prompt match, not
on a shared prefix.** Four calls sharing an identical 34-tool system prefix and
differing only in the user message each paid the full ~11.6 s. "Stable prefix" buys
nothing here, which also disposes of one of the stated reasons for the `core` mode.

| lever | result |
|---|---|
| `hierarchical` (small per-step tool list) | **+79% slower**, 5/7 vs 6/7 correct, 3 escalations |
| `flat` (34) vs `core` (22) | +3.6% — nothing |
| `think=False` | output tokens 116.3 **both ways**. Inert |
| stop sequence on `</think>` | −12% tokens, **lost all 6 tool calls** |
| assistant prefill with a closed empty think block | thinking field 0 chars, output tokens **up** (122.7 vs 116.3) |

The `hierarchical` result is worth stating properly, because `config.py` rules that
mode out on a premise v3 invalidates ("Laya can't reliably predict the next-step
category in an autoregressive loop" — true at 0.776 STEP, false at 0.992). Re-measured
with the accurate router, the categories were right in **every** case. The mode is
still much worse, and the reason is the model, not the router: given fewer tools it
generates **more**, 620–687 output tokens against ~100, hitting the 512 cap, returning
no call, and escalating. A smaller prompt makes this model ramble. `core` stays.

The prefill result is the instructive one. Suppressing the `thinking` field does not
remove the reasoning; it **relocates it into `content`**, and the token count goes up.
The thinking is intrinsic to this model.

So there is exactly one lever left: **do not call the planner at all.** That makes the
Laya fast path the entire speed story rather than one option among several, and it
raises the stakes on the 33-way tool head accordingly.

## What to do next, in order

1. **Finish the tool head** and fit `FAST_PATH_CONFIDENCE` from its gate sweep instead
   of the current 0.90, which has no data behind it. It is training on Kaggle from
   **stock laya**, not from the category checkpoint, so `fast_path`'s third gate
   ("the category head agrees with `get_tool_category(tool)`") compares two
   *independent* models — two heads sharing an encoder would agree partly because
   they share representations, which is not the check that gate is meant to be.
2. **Re-run `research/live_run.py`** against the recorded baseline (plan 83% of wall
   clock, 26–31 s/step, 8/8 steps, agreement 6/8). This is now the only measurement
   that can show whether the fast path delivers, because the bench is saturated.
3. **Review the 488 external rows** (`research/external/out/review_desktop.csv`). At
   2 errors in 408 this has gone from "the only way to test the untested" to the only
   way to test anything further.
4. **Close the `research_topic` continuation gap**, which means settling
   `search_vs_research` first.
5. **Settle `open_app` vs `file_explorer`** (`url_vs_app`) — it was 3 of v2's 10
   errors and is now untested rather than fixed.
6. Deepen bench at depth ≥ 3 with non-`interaction` endings; depths 3 and 4 are still
   single-class (17 and 2 rows), so their 1.000 measures nothing.

## The 0.995 router cannot tell when it should refuse

The bench being saturated means the interesting measurements now come from
elsewhere. `research/probe_out_of_scope.py` runs v3 over the 488 external rows.
**421 of them were pre-judged `out_of_scope` by rule** — LibreOffice Calc editing,
VLC control, VS Code automation, Chrome settings — tasks no tool in the registry can
express. That judgement is the dataset builder's rule, not a model output, so this
particular question needs no human labelling.

| | n | mean conf | median | clears the 0.35 gate | clears 0.90 |
|---|---|---|---|---|---|
| `out_of_scope` (by rule) | 421 | 0.690 | 0.900 | **323 = 76.7%** | **210** |
| in-scope candidates | 67 | 0.799 | 0.912 | 60 = 89.5% | 37 |

```
"Can you set VLC's max volume to 150%"          -> application   0.963
"Use GIMP only to convert my new RAW to JPEG"   -> application   0.964
"Browse spider-man toys for kids, sort by price"-> browser       0.964
"Please help me use VS Code to open the project"-> application   0.963
```

So the 0.35 threshold **does not protect against input the agent cannot act on**, and
must not be described as if it does. Confidence answers *"which of my five classes"*,
not *"can I do this at all"* — as it must, with no `out_of_scope` class in the label
set. This is the gap noted twice above, now with a number on it.

It sharpens what a 0.995 router actually is: excellent at routing, **blind to its own
scope**. The agent will confidently begin tasks it cannot finish, and the fix is a
sixth class, not a better threshold.

### The out-of-distribution signal, which is weaker but real

The 67 in-scope rows are OSWorld/WAA sentences — nothing like the authored templates —
so they are the closest available test of the thing the 68% clause-overlap caveat says
is untested. Agreement with the rule label: **39/67 = 0.582** (WAA 9/10, OSWorld
30/57).

That number understates the router and should not be quoted bare. The dominant pattern
among the 28 disagreements is the **rule** following the corpus's `app` metadata while
the **router** follows the actual sentence:

| instruction | rule | router |
|---|---|---|
| "Create a local folder called Promotions and create a filter to auto-move inbox emails" | `browser` (Thunderbird) | `file_explorer` |
| "Open File Explorer and navigate to the Documents folder" | `file_explorer` | `application` |
| "Help me convert Meeting-Agenda.docx to pdf and upload to the folder" | `browser` | `file_explorer` |

The second is the unsettled `url_vs_app` convention — 3 of v2's 10 errors, still
unsettled, and not a model error. `research/out_of_scope_preds.csv` is written sorted
to serve as the reviewer's queue. **No accuracy is claimed for these rows:**
`correct_tool` is empty for all 488.

## Argument extraction: precision 1.000

Re-measured on the new split. Coverage 0.558 → **0.608**, precision 0.998 → **1.000**
(1352/1352 scored). Both remaining errors were real and are fixed:

- A path kept a trailing `?`. `.strip(".?!")` ran on the whole regex match, which for
  `"what is inside D:\Kush\...\temp? now"` ends in `"now"` — so it stripped nothing,
  and the token-truncation step then kept `"...\temp?"` with the question mark welded
  to the final token. Now stripped again *after* truncation, punctuation only.
- `"thankks"` was not recognised as filler. `thanks` → `thank+s`, a general tolerance
  for the doubled letter the typo augmenter produces. Written generally rather than as
  a literal `"thankks"` alternative: a survey of every trailing word across all three
  splits found no other misspelt filler occurring even three times, so there is no list
  to enumerate.

Precision is the gate the whole fast path rests on — a slow correct step beats a fast
wrong one — so 1.000 on 1352 extractions matters more here than the coverage figure.

## Independent verification of v3 — and a correction about what "reproducible" means

Two different checks, which say different things and were briefly conflated.

**1. Determinism (same device, same seed).** The v3 kernel was pushed twice by
accident, so it ran twice on Kaggle T4s. The two runs are **identical on all 21
report fields**. That is determinism at a fixed seed, not seed robustness — the same
distinction recorded for v2.

**2. Cross-device reproduction (CPU fp32 vs CUDA, different torch builds).**
`research/run_eval_local.py` executed `cell5_eval_v4.py` **unmodified** against the
downloaded `models/laya-router-cat-v3`, on this laptop's CPU-only torch 2.14.1+cpu,
and diffed the result against the `report_v4.json` the GPU run emitted. 1529 s.

- **All 21 report fields identical.**
- **All 408 predictions identical** — 0 rows changed class.
- **182 of 408 confidences differ**, by up to **0.021**.

The last line is the correction. The summary fields matched because no *prediction*
changed, not because the arithmetic is bit-exact; floating-point differences between a
CUDA kernel and a CPU one are expected and show up in the confidences. So "the GPU
numbers reproduce on CPU" is true of the predictions and the report, and **not** of
the per-row confidences.

That drift has a consequence worth stating, because it validates a choice made for a
different reason. The abstention band measured on each device:

| | highest error | lowest correct | band width |
|---|---|---|---|
| Kaggle (CUDA) | 0.2123 | 0.5140 | 0.3017 |
| local (CPU) | 0.2121 | 0.5168 | 0.3047 |

The band that holds on **both** is `(0.2123, 0.5140)`. `CONFIDENCE_THRESHOLD = 0.35`
sits 0.138 above its floor and 0.164 below its ceiling — margins an order of magnitude
larger than the 0.021 device drift, so the gate behaves identically on either device.

laya's own in-sample calibration fitted **0.5118**, which sits 0.002 *below* the lowest
correct prediction. That value would flip rows from accepted to rejected on a device
change. Picking the band's **middle** rather than an observed edge is what makes 0.35
robust to this, and that is now a measured reason rather than a stylistic preference.

## The 6-way head: refusal works, but its gate does not transfer

The refusal blind spot recorded above ("The 0.995 router cannot tell when it
should refuse") is fixed as a *classification* problem. `cat6oos` adds a sixth
class, `out_of_scope`, capped at 1/6 of TRAIN so the class prior cannot drive
over-refusal. Kernel `kushhhhhh16/laya-cat6oos-v1`, same recipe as v3 (laya
0.4.6, 4 epochs, rlcd, seed 0):

| metric | v3 (5-way) | cat6oos (6-way) |
|---|---|---|
| in-scope accuracy | 0.9951 | **1.0000** |
| false refusals on the 408 in-scope rows | n/a | **0 / 408** |
| out-of-scope recall (n=84) | 0.000 by construction | **0.9881** |
| ... at depth 0 (n=62) | — | 1.0000 |
| ... at depth 1+ (n=22) | — | 0.9545 (21/22) |
| confidence separation | 0.4270 | **0.0616** |

Adding the sixth class did not cost in-scope accuracy — it *gained* two rows,
and refused nothing it should have answered. That is the result I was least
confident of going in, because a refusal class usually buys its recall with
false refusals.

**The gate does not come along.** v3's separation of 0.427 is what made
`CONFIDENCE_THRESHOLD = 0.35` a real gate. Here mean confidence is 0.9606 when
right and 0.8990 when wrong — a separation of 0.0616, which is within 3x of the
0.021 cross-device drift already measured. The single miss sits at 0.899, above
anything a usable threshold could sit below. So on this checkpoint the
confidence number is **not** an abstention signal, and the 0.35 gate must not be
carried over to it. That is a strictly worse position than v3 on the one axis v3
had just won.

Two things follow, and they are not optional before this checkpoint ships:

1. `nodes.py::categorize_request_node` has no branch for `out_of_scope`.
   Predicting it today would fall through to tool selection with a category no
   tool belongs to. A refusal path has to exist first.
2. The gate needs refitting from this checkpoint's own error distribution, and
   with separation at 0.0616 it may simply not admit one — in which case the SLM
   fallback has to be triggered by something other than confidence.

Caveat that travels with the 0.9881: `out_of_scope` labels are the harvester's
**rule**, not human gold, and 84 bench rows means one error moves recall by
0.012. The 67 in-scope-looking external rows in `research/out_of_scope_preds.csv`
are still queued for human review.

## The positional defect is not fixed — it moved

v3's headline fix was `open_url` as a continuation: 0.000 -> 0.900. The dry run
then disagreed with the planner twice, and chasing one of those turned up a
defect of the same family one position over.

With **two** clauses the router continues correctly. With **three** it jumps to
the last clause and ignores the middle one:

| goal | after | router | correct |
|---|---|---|---|
| search X **then open youtube** | search | `browser` 0.764 | yes |
| search X **then open youtube** and take a screenshot | search | `interaction` 0.923 | no |
| search X then open youtube **and take a screenshot** | search, open_url | `interaction` 0.945 | yes |

My first reading was that the router cannot track position in a 3+ clause goal.
That is wrong, and `research/probe_clausecount.py` shows why: bench has 54
middle-position rows (13.2%) and the whole bench has only 2 errors, so middle
positions are overwhelmingly correct. The axis is not position alone — it is
**tool x position**. Per-tool position counts:

| tool | train single/first/MIDDLE/last | bench MIDDLE |
|---|---|---|
| `open_url` | 29 / 10 / **2** / 29 | **0** |
| `research_topic` | 73 / 24 / **0** / **0** | **0** |
| `take_screenshot` | 15 / 49 / 34 / 6 | 9 |
| `type_text` | 36 / 0 / 38 / 22 | 9 |
| `open_app` | 46 / 48 / 43 / 22 | 6 |

A controlled probe over four arms, all 3-clause, all probed at depth 1:

| arm | | |
|---|---|---|
| A — middle clause needs `open_url` (2 train / 0 bench rows) | **1/5** | |
| B — middle clause is a tool with 20-44 mid-goal train rows | 5/5 | |
| C — the same arm-A goals, probed at the last position | 2/2 | |
| D — the 2-clause version of the arm-A goals | 3/3 | v3's fix holds |

So the v3 retrain fixed `open_url` **as a final step** and left `open_url`
**as a middle step** at 2 training rows. The bench cannot see it: zero rows.

**These errors are confidently wrong, which makes them worse than the kind the
gate catches.** The four arm-A failures scored 0.846, 0.923, 0.945 and 0.959 —
all far above the 0.35 gate, so they are answered wrong rather than escalated.
The one arm-A case that passed scored 0.348, *below* the gate, so it would have
gone to the SLM anyway and is not evidence the router got it right.

This is the correct general lesson from v2 and v3 together, and it is sharper
than what I wrote the first time. The model is not learning "what does this goal
need next". It is learning, per tool, "where in a goal does this tool appear".
Any tool whose training rows cluster at one position is wrong at the others, and
no aggregate metric on a bench built from the same composer will show it, because
the bench inherits the same clustering. `probe_continuation.py` catches the
opener/continuation split; it does not catch middle-vs-last, which is why this
survived. The instrument has to enumerate **tool x position**, not either alone.

## The control: v3 on the new bench scores 0.111 where it scored 0.900

Scoring checkpoint v3 on the NEW bench, with the eval cell run byte-for-byte as
it runs on Kaggle (`research/run_eval_local.py`), holds the model fixed and
changes only the data. That separates the two things a v4-vs-v3 comparison
would otherwise confound.

| slice | v3 on old bench (408) | v3 on new bench (504) |
|---|---|---|
| overall | 0.995 | 0.980 |
| overall macro-F1 | 0.996 | 0.979 |
| empty-`DONE:` | 0.996 | 1.000 |
| STEP | 0.992 | 0.944 |
| STEP macro-F1 | 0.987 | 0.797 |
| GAP | 1.000 (n=127) | 0.942 (n=171) |
| SAME | 0.966 | 1.000 (n=45) |
| **`open_url` continuation** | **0.900 (9/10)** | **0.111 (1/9, 8 errors)** |

The last row is the result. Same weights, same code; the only thing that
changed is that the bench now contains mid-goal `open_url` rows and before it
contained none. v3's 0.900 was an average over ten rows that were all FINAL
steps, and it was reported as evidence that the continuation defect was fixed.
On rows where `open_url` sits in the middle of the goal, the same checkpoint
gets 1 of 9.

Opener vs continuation on the new bench, same checkpoint:

| gold class | opener | continuation |
|---|---|---|
| application | 1.000 (n=75) | 0.975 (n=40) |
| browser | 1.000 (n=56) | **0.814 (n=43)** |
| file_explorer | 1.000 (n=64) | 0.962 (n=26) |
| interaction | 1.000 (n=31) | 1.000 (n=80) |
| research | 1.000 (n=62) | 1.000 (n=27) |

Every class is perfect as an opener. Only `browser` is weak as a continuation,
and `open_url` is where it is weak. The errors are confident -- a sample, all
`pred=file_explorer`:

```
conf=0.95  find notepad through the start menu and then open https://github.com, ...
conf=0.94  use windows search to start notepad, followed by go to https://github.com
conf=0.92  open calculator using the start menu and then take me to https://en.wiki...
conf=0.90  open notepad using the start menu and then take me to https://github.com
conf=0.84  hit the windows key and open notepad, once that is done https://github.com
```

Three things worth taking from this, beyond the specific bug.

**A slice average can hide a total failure inside a passing number.** 0.900 and
0.111 are the same checkpoint on the same tool in the same nominal slice. The
difference is entirely which positions the bench happened to sample. "Fixed,
0.000 -> 0.900" was a true measurement and a false conclusion.

**The bench is part of the claim, not the backdrop.** v3's bench was generated
by the same composer as v3's training data, so it inherited the clustering and
could not be surprised by it. Any headline from a bench built that way is an
upper bound, and the honest reading of 0.995 was always "0.995 on the shapes
this composer makes often".

**The failure is confident, so no gate catches it.** 0.84-0.95 is far above the
0.35 gate fitted in "Finding 1 is resolved". These rows are answered wrong, not
escalated to the SLM. A confidence gate protects against uncertainty, and this
model is not uncertain -- it is reliably wrong about a shape it was barely
trained on. That is the failure mode abstention cannot cover, and it is why
`research/probe_clausecount.py` and the `tool x position` eval slice exist.

v4 trains on the same bench, so its number on that `open_url` continuation row
is directly comparable to 0.111. Control saved at
`research/control/report_v3_on_new_bench.json`.

## v4: the retrain did not fix it, and the reason was already in the data

Checkpoint v4 trained on the mid-position build and scored, on the same 504-row
bench as the v3 control:

| slice | v3 on new bench | v4 on new bench |
|---|---|---|
| overall | 0.9802 | **0.9762** |
| overall macro-F1 | 0.9791 | 0.9754 |
| empty-`DONE:` | 1.000 | 1.000 |
| STEP | 0.944 | 0.933 |
| GAP | 0.9415 | 0.9415 |
| SAME | 1.000 | 0.9556 |
| position: single | 1.0000 | 0.9951 |
| position: first | 1.0000 | 1.0000 |
| position: **middle** | 0.8958 | **0.8854** |
| position: last | 1.0000 | 1.0000 |
| **`open_url` mid-goal** | **0.00 (n=8)** | **0.00 (n=8)** |

v4 is marginally WORSE than v3 everywhere and the defect it was built to fix is
untouched: 0 of 8, the same 8 rows.

The composer changes did what they claimed -- mid-goal `open_url` went from 2
train rows to 24, and the bench grew a middle slice it did not have. The fix
still missed, because the 8 failing bench rows are not "mid-goal `open_url`" in
general. They are one specific transition:

| `open_url` preceded by | train | eval | bench |
|---|---|---|---|
| `open_application_gui` | **0** | 8 | **8** |
| `open_app` | 9 | 0 | 0 |
| `open_application_cmd` | 0 | 0 | 0 |
| `search_browser` | 16 | 0 | 1 |
| `research_topic` | 12 | 0 | 0 |
| (goal opener) | 60 | 12 | 7 |

Every one of the 8 errors is `open_application_gui -> open_url`, and training
had zero examples of it. The sibling transition `open_app -> open_url` had 9
training rows and 0 bench rows -- the mirror image. So the bench was asking a
question the training data never answered, and the answer it wanted was
recoverable only by generalising across the launch_method axis, which is
precisely the axis the bench's own minimal pairs exist to test.

**Why the stratification did not catch this.** `split_families` stratifies on
the family's rarest CROSS-CLASS transition. All three launch methods are
`(application, browser)`, so `open_application_gui -> open_url` and
`open_app -> open_url` share one stratum, and a 70/15/15 draw inside it
separated them completely. Every statistic the build printed was clean:
family_overlap 0, identical_text_overlap 0, depth shares matched, class mix
balanced. The stratification operates on class pairs; the model's failure
operates on tool pairs. Nothing in between was checked.

This is the third time in this project that the same shape of bug has produced
a confident wrong answer, and it is worth stating as a rule rather than a
third anecdote:

> A bench slice can only measure what the training split also contains. Before
> reading any slice as a model result, check that the slice is represented on
> both sides. Otherwise the number measures the split, not the model.

`build_dataset.py` now enforces that as an invariant rather than a hope: after
the draw, any TOOL transition present in bench with zero train support causes
whole bench families to be moved into train until the support exists, and a
warning is printed for anything that cannot be repaired. On the current build
it moves 5 families and leaves no unsupported transition.

The repair has a cost that has to be stated: `open_application_gui -> open_url`
is carried by only TWO goal families, so making it trainable moved both to
train and the bench slice went to 0. The transition is now learnable and
unmeasurable, which is better than unlearnable and measured, but it is not the
end state. The end state needs more families carrying that transition so both
sides can hold some, and that is a composer change, not a split change.

## Speed: a sixth lever measured and rejected, and a retraction

`probe_prompt_cost.py` showed prompt eval is 47% of a planner call at a linear
7.4 ms/token, which made narrowing the per-step tool set look like the one
untouched half of the budget. A 3-goal run put 13 tools at 24.59 s against 48.24 s
for all 34, both 3/3 correct, and I reported that as a 49% speed lead.

**That was my own bug.** The probe read the router's per-class scores from
`scores`/`choice_scores`; the actual key is `probabilities`. Finding neither, it
fell back to the single top choice, so the top-2 arm sent the SAME tool set as
top-1, Ollama matched the byte-identical prompt in its KV cache, prompt eval came
back as 0.12 s, and the arm looked fast. The number measured a duplicate request.

`probe_twocat.py` now raises instead of falling back, refuses to run if two arms
would produce the same tool set, and flags any arm whose prompt evaluates too
fast for its token count. Re-run over 10 goals with a correctness gate:

| arm | tools | prompt | decode | wall median | correct | capped |
|---|---|---|---|---|---|---|
| all 34 | 34.0 | 9.51 s | 8.52 s | 18.21 s | **8/10** | 1 |
| top-1 category | 8.0 | 9.00 s | 8.98 s | 26.07 s (+43.2%) | 6/10 | 4 |
| top-2 categories | 13.2 | 13.61 s | 9.42 s | 22.14 s (+21.6%) | 7/10 | 1 |

Both narrowing arms are slower AND less correct, so the lever is rejected. The
baseline's 18.21 s median matches the ~17 s recorded earlier, which is the check
that this run is comparable at all -- the 48 s figures in the 3-goal run were a
cold model and should not be compared to anything.

The `capped` column is the mechanism, and it is the same one that killed
`hierarchical`: given too few tools the model deliberates to the 512-token cap
and returns NO tool call. Four of ten at top-1. A missed call escalates and pays
a second planner round, so an arm that drops calls is not faster even when its
own wall time is lower.

**An observation that needs its own measurement.** Sending 13 tools cost MORE
prompt time (13.61 s) than sending 34 (9.51 s), despite roughly half the tokens.
At 7.4 ms/token the 34-tool prompt (~2853 tokens) should cost ~21 s and it cost
9.5 s. The consistent explanation is that the full 34-tool block is byte-identical
on every call and is partially reused, while a per-step subset changes on every
call and never is -- which would contradict `probe_prefix.py`'s conclusion that a
stable prefix buys nothing because Ollama requires an exact match. One of those
two results is wrong and I have not yet determined which. Recorded as an open
question, not a finding.

If the prefix explanation holds it inverts the design: the constant 34-tool
payload is not the cost to remove, it is the thing making the prompt cheap, and
any router that varies the tool list per step would make the system slower. That
is worth settling before anyone optimises in either direction.

Running total: six speed levers measured, six rejected. Not calling the SLM at
all -- the Laya fast path -- remains the only candidate, and it is blocked on the
tool head.

## Why all six speed levers failed: prompt cost is fixed, not per-token

`probe_prefix2.py` was written to resolve a contradiction between two of my own
measurements. It resolved it and invalidated the framing I had been using.

| arm | tokens | prompt | ms/token |
|---|---|---|---|
| A identical prompt, call 1 | 2849 | 8.60 s | 3.02 |
| A identical prompt, calls 2-5 | 2849 | **0.13 s** | 0.05 |
| B same 34 tools, new user text, calls 2-5 | 2848 | 9.41 s | 3.33 |
| C a different tool subset each call | **980** | **9.30 s** | 9.49 |

Three conclusions, in order of importance.

**1. Prompt cost is a fixed overhead, not a per-token charge.** C sends 980
tokens and B sends 2848 -- 2.9x more -- and they cost the same, 9.30 s against
9.41 s. Cutting the tool payload by two thirds buys 0.1 s. This retracts the
headline of the previous section: "prompt eval is 47% of the call at a linear
7.4 ms/token" is wrong. The 7.4 ms/token figure came from dividing one arm's
total by its token count in a run where the model was cold and the arms differed
in more than size, and a per-token rate derived that way predicts nothing. The
honest model is `prompt ~= 9 s + epsilon*tokens` with epsilon small enough to
ignore at these sizes.

This one fact explains all six rejected levers at once, which is why it belongs
above them rather than beside them. Every lever tried to make the planner call
CHEAPER -- fewer tools, shorter prompt, suppressed thinking, prefill, stop
sequences, narrower categories. The call has a floor of roughly 9 s prompt plus
8 s decode regardless of what it is handed, and squeezing the inputs cannot
reach it. Worse, two of the levers made it slower, because a model given too few
tools deliberates to the 512-token cap and returns no call at all.

**2. Exact-match reuse is real and total; prefix reuse does not exist.** The
identical prompt repeated costs 0.13 s after the first call, a 98% saving. The
same 34-tool prefix with different user text costs full price every time. So
`probe_prefix.py`'s original conclusion stands and the twocat anomaly was NOT
caching -- it was the fixed overhead above, plus the large run-to-run variance
visible in arm C (2.42 s to 16.32 s at similar token counts).

Arm B's own call 1 reads 0.13 s, which is a cache hit on arm A's last prompt --
same goal, same tools. That is an artifact of running the arms in one process,
which is exactly why the verdict is computed from calls 2+ and why
`probe_twocat.py` now carries a cache detector.

**3. The only remaining lever is not calling the planner.** Nothing about the
call's cost is addressable from the outside. That is the whole case for the Laya
fast path, and it is now the only candidate rather than the most promising one.
The arithmetic: one forward pass of the category head is ~1.3 s on CPU against
~17 s for a planner round, so a fast path that handles even half of steps is
worth more than every input-side optimisation combined.

Which makes the tool head the critical path for speed, and it does not exist --
`laya-tool-head-v1` was deleted along with the v5 kernel after both sat queued
for hours behind an apparently exhausted GPU quota. Speed is therefore blocked
on a training run, not on a measurement.

## v5: the defect is fixed, confirmed by the one instrument that cannot drift

Trained on Kaggle by the owner after the queue stalled. Two independent
measurements agree, which matters because the generated bench alone has now
been wrong about this three times.

**The frozen regression set** -- the exact 10 rows v3 got wrong, committed and
never regenerated, leakage-checked at every scoring (0 exact matches in train,
max similarity 0.856):

| checkpoint | frozen set |
|---|---|
| v3 | 0/10 (by construction) |
| **v5** | **10/10**, confidence 0.912-0.987 |

**The generated bench** (677 rows) agrees:

| slice | v3 | v4 | v5 |
|---|---|---|---|
| overall | 0.9802 | 0.9762 | **0.9852** |
| macro-F1 | 0.9791 | 0.9754 | 0.9862 |
| STEP | 0.944 | 0.933 | 0.9862 |
| STEP macro-F1 | 0.797 | 0.789 | 0.9884 |
| position: middle | 0.8958 | 0.8854 | **0.9858** |
| `open_url` mid-goal | 0/8 | 0/8 | **19/19** |
| tools failing mid-goal | 2 | 2 | **none** |

The v3/v4 column is on the 504-row bench and v5 on the 677-row one, so those
are not strictly comparable -- which is exactly why the frozen set exists and
why it, not this table, is the claim.

What fixed it was not more data. It was two structural repairs: a split that
asserts every TOOL transition in bench has train support, and a floor of 3 kept
chains per gap edge so a transition yields enough families to appear on both
sides. `open_application_gui -> open_url` went from 0 train rows to 12.

### The gate got worse, and it is now a judgement call rather than a band

v3's 0.35 threshold sat in a band containing no rows at all -- errors at
0.087/0.212, lowest correct at 0.514 -- so it was safe by construction. v5 has
no such band. Its errors run 0.567-0.981 and its lowest correct row is 0.527,
so right and wrong overlap:

| threshold | errors caught | correct deferred |
|---|---|---|
| 0.35 (v3's value) | **0/10** | 0 |
| 0.60 | 3/10 | 3 (0.4%) |
| **0.95** | **7/10** | 11 (1.6%) |
| 0.98 | 9/10 | 83 (12.4%) |

`CONFIDENCE_THRESHOLD` is raised to **0.95** and v5 wired as the preferred
checkpoint. The reasoning is an asymmetry, not a ratio: a deferral costs one
planner round (~17 s) while an un-caught error is an action on the user's
desktop, and some of these tools delete files or send mail. 1.6% more latency
to avoid 7 of 10 wrong actions is worth it; 12.4% is not.

Stated plainly because it is easy to miss under a better headline: **on this
axis v5 is worse than v3.** A gate chosen inside an overlap is a cost
judgement; a gate chosen inside an empty band is a guarantee. Refit it the
moment a checkpoint has real separation again.

### One original failure survives

Live `peek_category` on the five real-world cases: 4 fixed, 1 not.

```
list files then open notepad          -> application 0.990  OK
notepad via start menu then github    -> browser     0.990  OK   (was the 0/8 family)
search weather then open youtube      -> browser     0.972  OK
notepad via cmd then github           -> application 0.982  OK
search laptops then youtube then
  take a screenshot                   -> interaction 0.969  MISMATCH, want browser
```

The survivor is the dry-run disagreement that started this whole investigation.
Two clauses work; three clauses with a trailing screenshot still jump to the
last clause. It is `search_browser -> open_url`, which has 15 train rows but
only **1** bench row -- so the bench cannot see it, same shape of blind spot as
before, one transition over. And it is now MORE confident than v3 was on it
(0.969 against 0.923), so the raised gate does not catch it either.

v5's own 10 errors are frozen as `research/regression/v5_errors_677.csv` for the
next checkpoint. None involve `open_url`. They are mostly short single-clause
requests and typo variants (`"Open the conteext menu"`, `"open it with two quick
clicks"`), plus `"open chrome and go to github.com"` labelled `application` and
predicted `browser` at 0.98 -- which is the unsettled `url_vs_app` convention
rather than a model error, and should be resolved as a labelling decision.

## The fast path is not a risky shortcut: the head beats the planner it replaces

Every earlier discussion of the fast path treated the tool head as a dangerous
optimisation to be fenced in by gates -- "it would commit 24 wrong actions out
of 677 steps". That framing compares it to a perfect oracle. It does not
replace an oracle; it replaces the LFM2.5-2.6B planner, which errs too.

`probe_head_vs_planner.py` puts the same GOAL/DONE states to both, through the
production `build_policy_messages()`, on a plain random sample of the bench:

| | correct | per step |
|---|---|---|
| tool head | **67/70 (0.957)** | 1.40 s (measured) |
| planner | **38/70 (0.543)** | 28.9 s |

Discordant pairs: head right on 30, planner right on 1, exact two-sided
**p = 0.0000**. An earlier enriched 40-row run gave head 11 / planner 5, which
looked decisive and carried p = 0.2101 -- recorded here because the lesson is
that at these sample sizes the direction is cheap and the significance is not.

**The confound, stated because the numbers will not show it.** The gold labels
come from the composer that generated the head's own training data, so the head
knows the labelling convention and the planner has never seen it. Decomposing
the planner's 32 errors:

| | n |
|---|---|
| returned NO CALL -- deliberated to the 512-token cap | 10 |
| defensible alternative on an axis this project has not settled | 7 |
| picked an unrelated tool, unambiguously wrong | 15 |

Credit the planner all 7 convention rows and it reaches 45/70 = 0.643 against
0.957. The gap narrows and does not close, and 25 of its errors are failures on
any reading. The 10 no-call rows are the same 512-cap behaviour that killed
every tool-narrowing lever.

### What this changes

The gate stops being a safety mechanism and becomes a tuning knob. The question
was "is the head safe enough to let past the planner"; the measured answer is
that the planner is the less reliable of the two on this bench, so a gate that
defers to it trades accuracy away as well as time. That also explains why the
head's weak confidence separation (0.1697, worst wrong row at 0.9921) is less
alarming than it looked: a gate cannot be the safety argument if the fallback
is worse than the thing it is guarding.

The arithmetic for speed: a measured 1.40 s against 28.85 s is 20.6x on the steps the
fast path handles, and it was handling 97.5% of bench steps at the 0.90
threshold. That is the first measured speed win in this project, after six
rejected levers, and it comes from not making the call rather than from making
it cheaper -- exactly what `probe_prefix2.py` predicted when it showed the call
has a fixed ~9 s + ~8 s floor.

Two things it does NOT establish. The bench is composed goals, not live desktop
runs, so `research/live_run.py` against the recorded baseline (plan 83% of wall
clock, 26-31 s/step) is still the honest end-to-end check. And the head has home
advantage on labelling, so the right next measurement is a human adjudication of
the disagreements rather than another automated sweep.

## The confidence gate was answering the wrong question

> **SUPERSEDED.** The coverage figures in this section were counted by gold label, not simulated through the gate chain, and the conclusion does not hold. Real chain coverage is 34.0%, and gate 0 blocked 22 correct rows while preventing 0 errors. See "Gate 0 was 22-for-0 against" below. Kept for the record.

`FAST_PATH_CONFIDENCE` was 0.90, a number with nothing behind it. The only
fitted gate in the repo is `research/gate_fit.json`, and it is the *category*
head's, over 408 rows with 2 errors, carrying its own caveat: "fitted on 2
errors; a default, not a calibrated value."

Having the paired head/planner data made it possible to fit the threshold
against something real. The composite system is: confidence above T, trust the
head; below T, pay for the planner. Over the 70 paired rows:

| T | accuracy | deferrals | s/step |
|---|---|---|---|
| 0.00 | **0.957** | 0 | 0.40 |
| 0.50–0.70 | 0.943 | 1 | 0.64 |
| 0.80–0.98 | 0.957 | 2 | 0.95 |
| 0.99 | 0.900 | 14 | 5.45 |
| 1.01 (always planner) | 0.543 | 70 | 28.86 |

**The accuracy-optimal threshold is 0.0 — never defer.** Nothing beats it, and
the reason is structural rather than a quirk of this sample. For a gate to pay
off it must sit *above* the rows where the head is wrong and the planner right,
and *below* the rows where the head is right and the planner wrong. Here:

- rescuable rows: **1**, at confidence 0.7954
- rows a firing gate breaks: **30**, the lowest at confidence 0.1002

A gate would have to be above 0.7954 and below 0.1002 simultaneously. The sets
overlap, so no threshold exists. Crediting the planner every defensible
labelling-convention row (8 of them, taking it to 0.657) leaves the gate
3-rescuable against 24-broken — still impossible, now needing to be above
0.9892 and below 0.1002. **The conclusion does not depend on how the convention
rows are scored.**

Worth noting against my own earlier framing: 2 of the head's 3 errors are
`list_research` → `research_topic`, itself an unsettled axis. The generosity
cuts both ways.

### What a confidence number cannot express

Being wrong costs different amounts for different tools. A wrong `open_url`
costs a browser tab. A wrong `organize_files` moves a directory. A wrong
`press_hotkey` does whatever the focused window does with that chord — its
effect is not bounded by the tool at all.

So gate 0 declines two classes outright, at any confidence:

| class | tools |
|---|---|
| irreversible | `send_email` `delete_item` `move_file` `rename_file` `organize_files` `create_event` |
| injection | `type_text` `press_key` `press_hotkey` `click` `double_click` `right_click` `move_mouse` |

`arg_extract.DEFER` already declined most of these, for its own unrelated
reason — a second path is not inferable from one sentence. Auditing what the
fast path could actually reach turned up four it did **not** decline:
`organize_files`, `type_text`, `press_key`, `press_hotkey`. Their arguments are
perfectly extractable; extractability was never the question. They are 12.0% of
the bench (81/677), leaving **68.2% on the fast path**.

The concrete case that makes this more than tidiness: the head's only
injection-class error on the paired sample was `press_hotkey` → `press_key` at
confidence **0.7954** — caught today only because 0.90 happens to sit above it.
That is luck, and the accuracy-optimal threshold would have spent it.

Head accuracy by class on the paired sample:

| class | rows | head accuracy |
|---|---|---|
| irreversible | 2 | 1.000 |
| injection | 11 | 0.909 |
| reversible | 57 | 0.965 |

**Two rows is not evidence.** That sample licenses no claim that the head is
safe on irreversible tools, and that absence is a reason for gate 0 rather than
against it.

### Honest accounting of what this is

This is a policy choice dressed in measurement, and the measurement only
supports half of it. The data says the confidence gate cannot work. It does
*not* say gate 0 is the right replacement — that rests on an argument about
blast radius which no bench of composed goals can settle, because the bench
never actually moves a file. What the data does say is that gate 0 costs 12.0%
of steps, which is the price of the argument.

`research/test_gate0.py` pins the behaviour: all 13 unbounded tools declined at
confidence 1.0, still declined with `FAST_PATH_CONFIDENCE` forced to 0.0 (gate
0 must precede gate 1 or lowering the threshold would expose them), five
reversible tools still reaching the fast path, and `STATS` reconciling so
`report()` cannot print a tidy lie.

### Still unmeasured

The 20.6x is per covered step on composed bench goals. End-to-end against the
recorded live baseline (plan 83% of wall clock, 26–31 s/step) has not been run,
because it needs the tool-head checkpoint on this machine. Until that runs,
the speed claim is "measured per step, not measured per task."

## Correcting the 0.4 s figure: the speedup is 20.6x, not 70x

The tool head's per-step cost had never been measured. `probe_head_vs_planner.py`
reads head predictions from the Kaggle CSV and never runs the head, so the
"~0.4 s/step" it printed was a hardcoded string standing in for a measurement
that did not exist. It propagated into RESULTS.md, `planner.py` and
`fast_path.py` as a "~70x" speedup.

Measured on this machine, warm, over 39 calls through `fast_path.next_action()`
with the real checkpoint loaded:

| | s/step |
|---|---|
| tool head alone, warm | 1.28 |
| full gated fast-path step | **1.400** (median 1.338, p90 1.691) |
| planner | 28.85 |

**20.6x, not 70x.** Two reasons the estimate was optimistic: a step that
reaches gate 3 runs the category head as well, so it is two ModernBERT-large
passes and not one; and ModernBERT-large fp32 on CPU is simply not a 0.4 s
model. Every affected line is corrected, and `probe_head_vs_planner.py` now
carries `HEAD_SECS = 1.40` with its provenance instead of a literal.

20.6x is still the first real speed win in this project. But it changes what
the fast path is worth end-to-end, and the honest figure to quote is 1.4 s, not
sub-second.

### The checkpoint transfers

Before trusting any Kaggle-measured number on this machine: 50 stratified bench
rows re-scored locally on CPU gave **50/50 identical choices** and all 50
confidences within 0.02 of the GPU run. `questions.json`'s criteria list is
byte-identical in order to `tool_train.csv`'s order of first appearance, which
matters because laya maps criteria to prefix slots by index.

## The full bench agrees with the 70 paired rows, and adds one argument for gate 0

> **SUPERSEDED.** The coverage figures in this section were counted by gold label, not simulated through the gate chain, and the conclusion does not hold. Real chain coverage is 34.0%, and gate 0 blocked 22 correct rows while preventing 0 errors. See "Gate 0 was 22-for-0 against" below. Kept for the record.

Running the gate analysis over all 677 bench rows rather than the 70 paired
ones:

| | rows | head accuracy |
|---|---|---|
| reversible (fast-path eligible) | 518 | **0.9614** |
| gated by consequence | 159 | **0.8994** |

**The head is 6 points worse on exactly the class gate 0 declines.** That was
not the reason for gate 0 — the reason was blast radius — but it is an
independent argument for it: the keyboard and mouse tools are both the most
dangerous to get wrong and the hardest to tell apart. `press_key` vs
`press_hotkey` vs `type_text` are three ways to describe typing.

Two coverage numbers, which mean different things and should not be confused:

- **23.5%** of bench steps fall in the gated classes
- **12.0%** is gate 0's *incremental* cost, because `arg_extract.DEFER` already
  declined the rest for its own reasons

### The confidence gate is inert, not just unhelpful

Over the 518 reversible rows, with the planner baseline at its measured 0.543:

| T | accuracy | deferrals |
|---|---|---|
| 0.00 | 0.9614 | 0.0% |
| 0.90 | 0.9617 | 0.8% |
| 0.98 | **0.9628** | 1.0% |
| 0.99 | 0.9237 | 13.3% |

The accuracy-optimal threshold on the full bench is 0.980 — but it is worth
**+0.0014**, which is less than one row in 518. At the shipped 0.90 the net
expected change is **+0.2 correct actions out of 518 steps**. The threshold
choice is inside the noise.

Why: **18 of the 20 reversible-class errors sit above confidence 0.976**, and
the median error confidence is 0.989. The head is confidently wrong when it is
wrong. There is no low-confidence tail to catch.

So `FAST_PATH_CONFIDENCE` stays at 0.90 — not because 0.90 is fitted, but
because the full bench says no value in [0, 0.98] is distinguishable from any
other, and 0.90 is the conservative end of that range. Recording that as "the
threshold does not matter" is more useful than moving it to 0.980 and implying
three digits of precision that +0.0014 cannot support.

Coverage with gate 0 and T=0.90, before `arg_extract` and gate 3:
**514/677 = 75.9%** of bench steps.

## Gate 0 was 22-for-0 against, and I shipped it before measuring it

The section above argues for gating on blast radius instead of confidence, and
quotes "12.0% incremental cost, 68.2% still on the fast path". Both numbers are
wrong, and the conclusion they support does not hold. Correcting it here rather
than editing it away, because the mistake is instructive.

**The coverage numbers were computed at the wrong layer.** 12.0% and 68.2% came
from counting bench rows by gold label. That ignores gates 1, 2 and 3, which
already decline most rows for their own reasons. Simulating the *whole chain*
over all 677 rows:

| | rows | coverage | accuracy |
|---|---|---|---|
| gates 1+2+3 alone | 230 | **34.0%** | 0.9913 |
| after gate 0 | 208 | **30.7%** | 0.9904 |

So real fast-path coverage is 34.0%, not 75.9% or 68.2% — those figures were
measured before `arg_extract` and the category cross-check, which between them
decline about half the rows that clear the confidence gate.

**Gate 0 blocked 22 rows and every one of them was correct:**

| predicted tool | blocked | of which wrong |
|---|---|---|
| `organize_files` | 16 | 0 |
| `type_text` | 3 | 0 |
| `press_hotkey` | 2 | 0 |
| `press_key` | 1 | 0 |

Zero errors prevented, 22 correct actions sent to a 28.85 s planner instead of
a 1.4 s head.

### The reasoning error, which is the part worth keeping

Gate 0 commits the exact mistake I had just finished diagnosing in the
confidence gate. Declining returns `None`, and `None` means "use the planner".
The planner measured **0.543** against this head's **0.957**. So gate 0 does
not prevent a risky action — it hands the decision to a less reliable decider.

**A gate bounds blast radius only if its fallback is safer than the thing it
guards.** Nothing in this system currently is. I wrote that sentence about the
confidence gate and then built gate 0 without applying it.

And the fast path does not create the exposure in the first place.
`organize_files`, `delete_item` and `send_email` were already fired unattended
by the planner before this module existed. `grep -rn "confirm" src/` finds
nothing: **there is no confirmation path anywhere in the agent, on either
route.** That is the actual safety hole, and it is larger than anything the
fast path introduced. Gate 0 was addressing a 3.3% slice of a problem that
exists on 100% of the planner's steps too.

Gate 0 is therefore **off by default**, behind
`FAST_PATH_GATE_CONSEQUENCE=1`, with `research/test_gate0.py` pinning its
behaviour for anyone who turns it on. The `IRREVERSIBLE` / `INJECTION`
classification stays exported, because it is the basis for the confirmation
work that would actually fix this.

### Two findings that do survive

**`arg_extract` already refuses the dangerous case.** Of 64 keyboard-class
bench rows it declines 58 (90.6%). The 6 it answers have the keystroke written
literally in the user's own clause — "press ctrl shift escape" →
`{'keys': ['ctrl','shift','escape']}`. Inventing a chord, which is the
unbounded case, is already refused. A hand-written gate on top of that was
redundant.

**Keyboard steps come from clause decomposition, not clause text**, which is
why the head is 6 points worse on them (0.8994 vs 0.9614) and why a
deterministic rule cannot help. A goal like "use windows search to start
notepad" expands to press `win` → type `notepad` → press `enter`, and contains
no keyboard verb at all. `clause_for_step` consequently returns a *different*
clause for these rows: gold `press_hotkey` with clause "run notepad via cmd".
I tested a syntactic rule on the class anyway — 0.600 precision at 23.4%
coverage against the head's 0.9062. Negative result, recorded: one clause maps
to several steps, so no amount of reading the clause recovers which step this
is.

### What I should have done

Measured the chain before changing it. The 70-row paired sample was enough to
kill the confidence gate but far too small to evaluate a replacement: it held
2 irreversible rows, and I noted that at the time, then built a gate on them
anyway.

## System-level speed: 1.46x end-to-end, not 20.6x

20.6x is the ratio on a step the fast path *takes*. It is not the speedup of
the system, and quoting it as one would be the same category of error as the
0.4 s figure. Two things it omits:

1. **Only 34.0% of bench steps are covered** (simulated through the full gate
   chain, gate 0 off).
2. **A declining step is not free.** It pays a tool-head forward pass (~1.28 s)
   and then calls the planner anyway. 66% of steps now cost *more* than they
   did before.

Measured inputs, from the live `--dry` baseline and the warm latency run:

| | s |
|---|---|
| planner cost per step (Arm A, 8 steps) | 52.99 |
| step the fast path takes | 1.40 |
| step the fast path declines (added cost) | 1.28 |

So per-step cost is `c*1.40 + (1-c)*(1.28 + 52.99)`:

| coverage | s/step | speedup | |
|---|---|---|---|
| 0.000 | 54.27 | 0.98x | fast path on but never firing — a net loss |
| 0.307 | 38.04 | 1.39x | bench coverage with gate 0 **on** |
| **0.340** | **36.29** | **1.46x** | bench coverage, gate 0 off |
| 0.500 | 27.84 | 1.90x | |
| 1.000 | 1.40 | 37.85x | every step covered |

**Break-even coverage is 2.4%.** Above that the fast path wins; below it, the
head pass costs more than it saves. At 34.0% it is comfortably net-positive but
nowhere near the per-step ratio.

This also prices gate 0 properly: turning it on moves coverage from 34.0% to
30.7%, which is 1.46x → 1.39x. That is the real cost of the blast-radius
argument — about 5% of the speed win, for zero measured errors prevented.

### So: is speed improved?

Yes, and the honest figure is **~1.46x on bench-representative workloads**,
from 52.99 s/step to 36.29 s/step. Every earlier number in this document that
implies more than that is per-covered-step and should be read as such.

The ceiling is coverage, not latency. Getting from 34% to 50% coverage is worth
more (1.46x → 1.90x) than making the head twice as fast (which would move
1.46x to about 1.49x, since the head is a rounding error against a 53 s
planner). The levers on coverage are `arg_extract`'s 0.608 answer rate and the
category cross-check, not the head.

## Coverage is the ceiling, and `arg_extract` is 63.5% of the loss

If end-to-end speed is capped by coverage rather than latency, the question is
where the uncovered 66% goes. Simulating the chain over all 677 bench rows
(gate 0 off, threshold 0.90):

| outcome | rows | share |
|---|---|---|
| gate 2: extractor declined | 307 | **45.3%** |
| **TAKEN** | 230 | **34.0%** |
| gate 2: tool in `arg_extract.DEFER` | 123 | 18.2% |
| gate 1: confidence < 0.90 | 17 | 2.5% |
| gate 3: category head disagreed | 0 | 0.0% |

**`arg_extract` accounts for 430 of the 447 uncovered rows — 63.5% of the
bench.** The confidence gate, which this document spent a lot of effort on,
costs 2.5%. Gate 3 rejected nothing at all on this bench.

That is a clear ranking of where the remaining speed lives. If `arg_extract`
answered for even half the rows it currently declines, coverage goes
34.0% → 65.7%, i.e. **1.46x → 2.71x** end-to-end.

### The declines are not about argument regexes

The tools it declines most are the safe, common ones:

| tool | declined |
|---|---|
| `open_app` | 59 |
| `research_topic` | 58 |
| `open_url` | 39 |
| `list_directory` | 34 |
| `type_text` | 25 |
| `open_application_cmd` | 20 |
| `search_browser` | 19 |

`open_app` has a working extractor and "open notepad" is not a hard string to
parse. It declines because **`clause_for_step` hands it the wrong clause** —
the same root cause found in the keyboard class, where gold `press_hotkey`
arrived with the clause "run notepad via cmd". On a multi-clause goal, one
clause expands to several steps, so a function that maps step → clause by
counting cannot stay aligned once any clause produces more than one action.

So the real lever is **clause alignment, not argument extraction**. Writing
more regexes would not move this; `arg_extract` is declining correctly, given
wrong input. It deserves credit here rather than blame: its 1.000 measured
precision is exactly why these rows turn into deferrals instead of actions
taken against the wrong clause.

This also means the fast path is currently strongest on single-clause goals and
weakest on the multi-step goals that motivated the whole project — which is
worth stating plainly, because every coverage number above is an average over
a bench whose composition this project chose.

### Live run, contaminated — recorded with its flaw

The first A/B (`research/live_fastpath_ab.log`) is not trustworthy and is kept
only for the fast-path decision trace. CPU-heavy probes of mine ran *during*
arm A and not during arm B, inflating A and flattering B:

| | steps | wall | s/step |
|---|---|---|---|
| A, planner only | 8 | 447.1 s | 55.9 |
| B, fast path | 9 | 393.6 s | 43.7 |

Also unequal step counts (goal 3 took 4 steps in B, 3 in A), and `plan` time
includes the terminal `goal_complete` call, which is not counted as a step — so
per-*call* cost is 423.9/11 = 38.5 s, not the 52.99 s per *step* used earlier.
A clean alternating run is in `research/run_ab_clean.sh`.

What the run does establish, because it does not depend on timing: the fast
path took **4 of ~12** planner opportunities on live goals — ~33%, matching the
bench's 34.0% closely. And every gate fired at least once in anger:
`arg_extract` declined twice, the confidence gate four times, and gate 3 once
(`type_text` as interaction against the category head's `application` at
0.986).
