# Router dataset & evaluation — methodology record

**Status:** 2026-12-06. Dataset built and validated; **fine-tune run and scored** — bench macro-F1 0.380 → 0.943, confidence gate 0/257 → 242/257. Full results, caveats and remaining gaps in [RESULTS.md](RESULTS.md). The baseline in §1 below is unchanged and is still the comparison point.
**Scope:** System B (autoregressive, LFM2.5-2.6B planner + Laya router), 33 tools in
5 categories.

This is a working record, written so sections can be lifted into a report. Every
number here was measured locally; anything unmeasured is marked as an estimate. Where
an earlier claim turned out to be wrong it is left in with the correction, because the
corrections are part of the evidence.

---

## 1. What the system actually does today (measured, not assumed)

Before claiming any improvement there has to be a baseline. Measured on
`research/dataset/out/cat_bench.csv` — 257 held-out rows the fine-tune will never see
— with `research/dataset/eval_baseline.py`:

| arm | input | label space | accuracy | macro-F1 |
|---|---|---|---|---|
| `as_shipped` | request only | brain.py's 4 criteria | **0.288** | **0.152** |
| `request` | request only | all 5 categories | 0.370 | 0.262 |
| `state` | full rendered state | all 5 categories | **0.506** | **0.380** |

Four findings, all verifiable from the code:

**1. `file_explorer` cannot be routed to at all.**
`CATEGORY_CRITERIA` in `src/agent/router/brain.py` has four keys — `research`,
`browser`, `application`, `interaction`. The `categorize` conditional edge in
`src/agent/graph.py` has four destinations; there is no `file_explorer_node`.
`src/agent/router/parser.py` emits those same four or `unknown`. So **65 of 257 bench
rows (25%) have a gold label the shipped router cannot name**, which is why
`as_shipped` macro-F1 is 0.152. File goals work today only because the planner names
the tool directly and bypasses categorisation.

**2. The confidence gate never opens.** `CONFIDENCE_THRESHOLD = 0.72`. Measured
Laya confidence over 257 rows: **mean 0.18–0.25, max observed 0.740**. The gate clears
**once in 257 rows** (0.4%); in both 5-category arms, **zero** times. Below the gate
`brain.py` discards Laya's answer and calls the SLM. So ~800 MB of weights influence
no decision. Laya also emits a load-time warning that the checkpoint "ships invalid
temperatures or values outside [0.5, 5]", i.e. its confidence is uncalibrated by its
own admission.

**3. Routing is keyword-first by construction.** `categorize_request_node` calls Laya
**only** when the 139-line keyword parser returns `unknown`. The honest description of
the current system is *a keyword parser with a neural fallback whose answer is thrown
away*.

**4. State conditioning is worth +13.6 points accuracy and +0.118 macro-F1 zero-shot,
with no training** (`request` → `state`). More robustly, on minimal pairs — both sides
correct — **0.211 → 0.609**, and axes fully correct **0/7 → 3/7**.

### Where the baseline is weak, stated plainly
The `state` arm predicts `application` for **170 of 257 rows** (66%): recall 0.96 but
precision 0.39. Three of five categories are near-dead — `research` 0.03,
`interaction` 0.13, `browser` 0.18. **Quote macro-F1 0.380, not accuracy 0.506.**
`search_vs_research`, the most common real misroute in the logged runs, scores
**0.00 in both arms**.

> **A retracted claim, kept as a caution.** The DIR (minimal-pair) slice initially
> read 0.72 and was briefly reported as a strength. It is not: 67% of bench DIR rows
> are `file_explorer` or `application`, the two classes the model over-predicts, and
> class mix alone predicts ~0.57. Pair accuracy was added precisely because it cannot
> be gamed this way. Compare BFCL, where the models topping Irrelevance Detection at
> 100% rank 105th and 108th overall — never calling anything wins that column.

---

## 2. The task reformulation

`categorize_with_laya(request)` passes only the original request. For a multi-step
goal the routing question is then ill-posed: *"read the latest email then create a
calendar event"* has no single correct category, and the same request maps to
different correct tools depending on what has already run.

The dataset therefore conditions every decision on the **state**:

```
GOAL: <the user's goal>
DONE:
  1. get_unread_emails -> OK
NEXT:
```

`src/agent/router/state_format.py` renders this, and **both training and inference
must use it**. Training on one format and serving another transfers nothing.
Wiring `brain.py` to `render_state` is still open (§7).

Four label views are emitted per split so each decision is scored separately:

| view | task | why separate |
|---|---|---|
| `cat_*` | 5-way category, steps only | directly comparable to the zero-shot baseline |
| `tool_*` | 33-way tool, given state + category | the second decision |
| `done_*` | binary continue/stop | the two error directions cost differently: a false *stop* abandons the goal, a false *continue* wastes a step |
| `cat6_*` | 6-way: 5 categories + `goal_complete` | the deployable head — one forward pass, which is what the loop needs on CPU |

---

## 3. How the dataset is built

Pipeline, in order. All under `research/dataset/`.

| File | Role |
|---|---|
| `registry_map.py` | Derives `TOOL_CATEGORY` from the **live** `TOOLS_REGISTRY`. No fallback table. |
| `extract_goals.py` | Walks 207 real runs → `goals_observed.json`. Produces **no labels**. |
| `gold_sequences.py` | Hand-authored label table, 60 entries + validator. |
| `seeds.py` | 100+ authored goals covering the 12 tools with zero run coverage. |
| `paraphrase_bank.py` | 202 authored phrasings over 33 intents — vocabulary diversity. |
| `hard_negatives.py` | 59 minimal pairs on 18 axes — the defence against keyword matching. |
| `augment.py` | Combines the above + seeded surface transforms → `out/augmented.json`. |
| `build_dataset.py` | State rendering, placeholder expansion, family assignment, splits, leakage assertions, CSV emit. |
| `eval_baseline.py` | Three-arm zero-shot measurement (§1). |
| `verify_against_registry.py` | Cross-checks the tool map against both repos. |

### 3.1 Labels are hand-authored, and here is why

The obvious shortcut — treat `verified: true` in the run logs as a correctness label —
**is wrong, and would have silently corrupted everything.** `verified` reflects whether
a tool's *own* verifier passed, not whether the tool was the right choice.
Deterministically-verified tools show 100% verified rates (`list_directory` 17/17,
`research_topic` 8/8, `organize_files` 4/4), and **28 of 357 verified steps use a
category the goal never asked for**. So the runs supply realism — real phrasings, real
failure states, real typos — and nothing else.

### 3.2 Vocabulary diversity: authored, not generated

`lfm2.5-2.6b` was probed as a paraphrase generator and rejected on evidence. Asked to
reword *"open notepad"* it returned *"Unveil the notepad"*, *"Navigate to the
notepad"*, *"Unlock the notepad"* — thesaurus substitutions no user types — at
**18–93 s per goal**, because the model spends its budget in a `thinking` field and
returns empty `content` (4,606 characters of reasoning for 95 characters of output).
Training on that would teach vocabulary no real user produces.

This matches published findings: LM-generated augmentation has higher *relabelling
potential* than edit-based augmentation — generated examples often need a **different**
label than their seed. Hence `PROTECTED` in `augment.py`: ~70 label-critical words
(`research`, `inbox`, `only`, `ctrl`, `youtube`, …) that transforms never touch,
because corrupting one changes the correct answer rather than the surface form.

Bank design rules, enforced by `paraphrase_bank.audit()`:
- no head verb covers more than ~⅓ of an intent's phrasings;
- every intent has at least one verbless form (`<DIR> is a mess`);
- no intent borrows another category's label-critical vocabulary.

### 3.3 Minimal pairs are the important half

Paraphrases alone can be satisfied by memorising a *bigger* keyword list — nothing in
that data ever punishes keying on one word. Minimal pairs do:

| | → |
|---|---|
| `search for cheap flights to goa` | `search_browser` |
| `search for budget.xlsx on the d drive` | `search_files` |
| `push f5` | `press_key` |
| `push ctrl f5` | `press_hotkey` |
| `check my inbox` | `get_unread_emails` |
| `check whats inside <DIR>` | `list_directory` |

18 axes, 13 marked `TIGHT` (shared wording is the point; overlap enforced) and 5
`contrast` (adjacent namespaces or a read/write distinction, where the sentences
legitimately differ). Validity is tested by whether a pair is **anchored** — shares its
verb or its object — not by raw Jaccard: `check my inbox` vs `check whats inside <DIR>`
is the exact confusion that broke the agent on 2026-12-05 yet scores only 0.17 because
three-token sentences cannot overlap much.

Every axis traces to either a real logged misroute or a convention the owner set on
2026-12-06 (`open youtube` → `open_url` because no YouTube app is installed;
`press_key` is one key, `press_hotkey` is several at once).

### 3.4 Families: the leakage rule

Rows are grouped into **families**; families are split whole. The rule took three
iterations to get right, and the failures are instructive:

1. *Family per entry* — too loose. Placeholder expansion put `open notepad` in three
   families at once, leaking it across splits.
2. *Family per intent* — too strict. It left `application` with 3 families total, so no
   representative slice could be held out; bench ended up with 5 application rows.
3. **Family per authored phrasing** (final). Surface variants of one phrasing stay
   together — splitting `tidy up <DIR>` from `can you tidy up <DIR> please` would let
   eval be passed by memorisation. But `tidy up <DIR>` in train and `declutter <DIR>`
   in eval is **not** leakage: it is the question the dataset exists to answer.

Two further rules on top:
- **One sentence, one family — enforced by *merging*, not discarding.** Dropping a
  duplicate silently removes one side of a minimal pair.
- **Pairs sharing a sentence merge.** `open youtube` belongs to two pairs; with
  per-pair families the losing pair was split across train and bench, i.e. *tested
  without ever being trained*. `_merge_shared_pairs` in `augment.py` fixes this.

`build_dataset.py` asserts `family_overlap == 0` and `identical_text_overlap == 0` and
exits non-zero otherwise.

### 3.5 Class balance via expansion budget, not duplication

Placeholder expansion is not class-neutral: `<DIR>`/`<FILE>` goals are almost all
`file_explorer`, so a flat ×3 took that class from 37% to **52%** of train.
`balanced_variants()` now measures rows-per-category at one variant and spends the
expansion budget where it is needed — buying balance with real path diversity rather
than duplicate rows. Result: max class **29%**, min 13%.

### 3.6 Guards that exist because something got through once

- **Unsubstituted placeholders.** 148 rows once shipped containing literal `<APP>`,
  `<TOPIC>`, `<QUERY>`, `<TEXT>` — the bank introduced placeholders the substitution
  table didn't know. The build now fails loudly on any `<UPPERCASE>` token reaching a
  CSV.
- **`<APP>` holds only locally-installed apps.** Putting `youtube` there would make
  `open <APP>` → `open_app` contradict the `url_vs_app` pair, and the dataset would be
  unlearnable at that point.
- **Contradiction check after expansion.** Identical sentence with different gold is
  fatal, not a warning. No weighting or split fixes a contradictory label.
- **`open_folder` existed only in System A.** Found only because the owner asked
  whether the tool directory had been checked. Five entries were labelled with a tool
  System B could not call. Fixed by porting the tool *and* by deriving
  `TOOL_CATEGORY` from the live registry so a hand-written map can never drift again.

---

## 4. Evaluation framing: CheckList

Every row carries a `test_type`, emitted to `out/meta_<split>.csv` (the training CSVs
stay strictly two-column for Laya's `rows_from_csv`). Three types are from Ribeiro et
al.'s CheckList; two are ours.

| type | meaning | source | bench n |
|---|---|---|---|
| **MFT** | minimum functionality — a simple example of one capability | gold + seeds | 34 |
| **INV** | invariance — label-**preserving** rewording | paraphrase bank | 49 (+108 variants) |
| **DIR** | directional — perturbation that **changes** the label | minimal pairs | 17 (+36 variants) |
| REC | recovery — state shows a failed call; next tool must differ | recovery rows | 13 |
| TERM | termination — all gold steps done; answer is stop | terminal rows | 226 |

This is what makes a single accuracy number interpretable. **A model strong on MFT and
weak on INV/DIR has memorised vocabulary, not meaning** — and reporting one average
over all five hides exactly the failure the project is about.

Citations: Ribeiro et al., *Beyond Accuracy: Behavioral Testing of NLP Models with
CheckList*, ACL 2020 (best paper) — the MFT/INV/DIR taxonomy. Gardner et al.,
*Evaluating Models' Local Decision Boundaries via Contrast Sets*, Findings of EMNLP
2020 — the direct precedent for `hard_negatives.py`; they report model performance
dropping up to 25% on manually perturbed test instances. Banking77 (Casanueva et al.)
— the canonical precedent for fine-grained labels inside a single domain.

---

## 5. Current dataset statistics

```
families          400   (train 280 / eval 60 / bench 60)
cat_*  rows      1045 / 237 / 257
done_* rows      1897 / 425 / 483
leakage          family_overlap 0, identical_text_overlap 0
tools covered    33/33, all callable in System B
minimal pairs    59/59 co-located in a single split (36 verified by exact text,
                 23 templated and verified after substitution)
```

Category balance (step rows):

| split | browser | file_explorer | interaction | research | application |
|---|---|---|---|---|---|
| train | 302 | 239 | 227 | 140 | 137 |
| bench | 45 | 65 | 46 | 31 | **70** |

`bench` has no class below the 30-row reporting floor. `eval` has `application` at 24,
recorded in the manifest as `underpowered_classes` — **per-class figures must come from
bench**, never from eval alone. Only 7 of 18 minimal-pair axes land in bench, so
pair-accuracy means are over those 7.

Inputs: 202 authored phrasings + 118 minimal-pair sides → 888 augmented entries
(558 bank, 330 negative), 257 augmented families, all sentences distinct.

---

## 6. External data

Full provenance, licences and verified counts: **`research/external/SOURCES.md`**.
Raw files in `research/external/raw/` (git-ignored, ~90 MB).

The gap being closed: our phrasings are authored by us. The answer is corpora written
by other people.

- **WindowsAgentArena (154, MIT) + OSWorld (417, Apache-2.0)** → 488 unique
  instructions after dedupe. The only human-written, Windows-desktop, end-user-voiced
  instructions that exist. `harvest_desktop.py` pre-labels them; `out/review_desktop.csv`
  awaits human correction.
- **HWU64 (25,716, CC BY 4.0)** — 697 independent crowdworkers, mean 376 wordings per
  intent, each written from a prose description of the intent. The strongest available
  answer to "your paraphrases are your own". Covers email / calendar / research only.
- **CLINC-OOS (1,200 OOS, CC BY 3.0)** — abstention benchmark. Laya already ships
  `fit_abstention_thresholds`.
- **AgentNet (9,439 clean Windows, MIT)** — scale, but LLM-polished instructions;
  cannot support an "externally authored" claim unqualified.

**The honest limit: 86% of the 488 harvested desktop instructions have no tool in our
registry** — tagging photos, zip archives, desktop shortcuts, folder permissions,
hidden files, restore-from-recycle-bin, browser privacy settings, VS Code, GIMP,
LibreOffice. That is not a labelling bug; it was checked by hand. Two consequences,
one bad and one good: the in-scope external set is small (~67 rows), and the 421
out-of-scope instructions are a **Windows abstention set that no public corpus
provides**.

---

## 7. Novelty position — what is and is not defensible

Checked against the literature on 2026-12-06. **State-conditioned routing is not a
novel contribution.** This was verified from fetched full text, not abstracts:

- **Agentic Abstention** (Luo, Wen & Wang; UW/Leeds/AI2; NeurIPS 2026,
  arXiv:2606.28733) formalises this exact decision problem as a POMDP: action space
  `{ANSWER, ABSTAIN, ACT}`, history-dependent policy `π(aₜ | hₜ)` with
  `hₜ = (x, o₁, a₁, …, oₜ)`, plus a 28k-instruction benchmark and a *timely abstention
  recall* metric.
- **StateAlign** (IBM, arXiv:2611.16304) calls it "state-aware decision-making" and
  defines task state as available information, tool capabilities and task progress.
- **NIOCIS** (arXiv:2610.25985) is architecturally near-identical to our design:
  non-generative encoder, one forward pass, calibrated distribution over options,
  conditioned on execution logs, `stop` inside the option space, 10 ms vs 2.2 s per
  LLM hop. Its headline is **32.2%** next-hop match on 3,875 held-out decisions, and
  its strongest ablation is that **per-node candidate restriction beats a flat catalog
  by +3.5 points**.
- **ACE-Router** (arXiv:2601.08276) claims "history-aware routing" in its title.

### What survives
1. **The desktop surface is empty.** Every state-conditioned benchmark is web,
   terminal, customer service, mobile or synthetic. **Nothing is Windows.**
2. **Termination ≠ abstention.** "Goal already complete → stop" and "goal infeasible →
   don't act" are different decisions. Agentic Abstention conflates them; *When May an
   Agent Stop?* (arXiv:2608.23623) does termination without selection; NIOCIS folds
   `stop` in with no dedicated metric. No benchmark scores both *alongside* next-tool
   selection — our `done_*` view does.
3. **Irrelevance at >0 turns is unstudied.** BFCL *deliberately removed* irrelevance
   from its multi-turn categories; all 1,124 of its irrelevance items are stateless.
4. **Closed inventory with a category hierarchy** — 5 × 33 studies NIOCIS's own best
   result more cleanly than their open-ended catalog.
5. **Tool-call success vs task success as two numbers.** Only NESTFUL reports both
   (Full Sequence Accuracy vs Win Rate) and only offline.

**Recommended claim:** the artifact and the measurement — a Windows-desktop,
closed-inventory, per-step router that scores selection, termination and abstention as
three separate decisions and reports call-level against goal-level success. Cite
Agentic Abstention and StateAlign as foundation and NIOCIS as architectural precedent.
An artifact claim is far harder to pre-empt than a framing claim, and
*"we invented state-conditioned routing"* would not survive a reviewer running one
search.

### Metric to adopt
ContextPollute-Bench (arXiv:2608.06057, WeChat/Tencent — verified from full text; it
found history pollution flips **32.1%** of otherwise-correct decisions) uses
`BTA = ½·TCR + ½·(1 − OCR)`, balancing call recall against over-calling. Prefer it to
reporting stop-accuracy, which the degenerate always-stop policy wins.

---

## 8. Open items

1. **Wire `brain.py` to `render_state`.** Training and inference formats must match or
   none of this transfers. *Highest priority — everything else depends on it.*
2. **Review `research/external/out/review_desktop.csv`** (488 rows, most-doubtful
   first; 226 are low/medium confidence and carry most of the value).
3. ~~**Run the fine-tune.**~~ **Done** 2026-12-06, 120 s on one T4. macro-F1
   **0.943** vs 0.380 baseline; see [RESULTS.md](RESULTS.md). Still outstanding from
   this item: **per-axis minimal-pair accuracy was not computed** (baseline 0.609,
   3/7 axes fully correct) — this is the ungameable metric and the most
   important missing number. `research/kaggle_cell7_followup.py` computes it.
4. **Recalibrate.** `fit_temperature_map` and `fit_abstention_thresholds`.
   `MIN_TYPE_N = 10` is reachable; `MIN_BUCKET_N = 2000` is not. The run's own fit
   returned **0.313** at `target_error=0.10` (vs the shipped 0.72), but the fitted
   temperature hit the **[0.5, 5] clamp**, so confidences are improved rather than
   calibrated. Re-fit on held-out bench, not the 104-item in-sample slice.
4b. **Diagnose MFT 0.82.** MFT is the easiest slice and came out weakest, with INV at
   1.00 — the inverse of the memorised-vocabulary signature. Most likely the two
   unresolved conventions in item 6 below, not the model. Read the 6 failing rows.
4c. **Train the 6-class head** (`cat6_train.csv`). Only the 5-class head exists, so
   there is no `out_of_scope` abstention class in the trained artifact yet.
5. **Add state-conditioned irrelevance rows** — the §7.3 gap. CLINC-OOS supplies the
   material.
6. Two unresolved conventions: whether bare `research X` also needs `read_research`;
   `open_app` vs `open_application_cmd`/`_gui` for a bare "open word".

### Reproduce
```bash
python research/dataset/augment.py          # phrasings + pairs -> augmented.json
python research/dataset/build_dataset.py    # -> out/*.csv + manifest.json
python research/external/harvest_desktop.py # -> out/review_desktop.csv
./venv/Scripts/python.exe research/dataset/eval_baseline.py --split bench
```
Seed `20261206` throughout. `build_dataset.py` and `augment.py` exit non-zero on any
leakage, contradiction or unknown-tool condition, so a clean exit is itself a check.
