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
