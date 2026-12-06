# Third-party corpora — provenance, licences, verified counts

Everything in `raw/` came from the URLs below on **2026-12-06**. `raw/` is
git-ignored (~90 MB of other people's data under four different licences), so this
file is the record that lets it be rebuilt exactly.

Counts marked **verified** were recomputed from the downloaded files, not taken from
the dataset card. Where a card and the data disagree, the data wins and the
disagreement is noted — those disagreements are themselves worth knowing.

| Directory | Corpus | Licence | Size | sha256 (first 16) |
|---|---|---|---|---|
| `agentnet/` | AgentNet / OpenCUA metadata | MIT | 18 MB | `9bb101e8373cd8cd` |
| `hwu64/` | HWU64 / NLU-Evaluation-Data | CC BY 4.0 | 5.6 MB | `5f6dbf6d38fc1112` |
| `clinc150/` | CLINC150 / CLINC-OOS (`data_full`) | CC BY 3.0 | 2.4 MB | `36923c3705a59e08` |
| `banking77/` | Banking77 (train+test parquet) | CC BY 4.0 | 380 KB | `8dc89b87a188509c`, `1f40f777c33f0edf` |
| `windowsagentarena/` | WindowsAgentArena | **MIT** | 5.5 MB | (repo tree) |
| `osworld/` | OSWorld v1 | **Apache-2.0** | 13 MB | (repo tree) |
| `agentstudio/` | AgentStudio | **AGPL-3.0 — see warning** | 8.3 MB | (repo tree) |
| `omniact/` | OmniACT (task texts only) | MIT | 19 MB | (repo tree) |
| `slurp/` | SLURP text annotations | CC BY 4.0 (text) | 18 MB | (repo tree) |
| `webarena/` | WebArena configs | Apache-2.0 | 864 KB | (repo tree) |

> **AGPL warning.** `agentstudio/` is AGPL-3.0, the most restrictive licence here.
> Its 43 filesystem/Gmail/Calendar `single_api` tasks are the only externally
> authored, *semantically labelled* goal→API pairs that exist for this tool surface,
> which makes them tempting. Do not vendor those files into the repo or a release
> without checking the licence question with whoever owns it. Reading them as a
> reference is fine; redistributing derived files may not be.

> **OmniACT.** The original download is a 248 MB `data.zip`; it was deleted after
> extraction because the 9,802 task texts (19 MB) are all that is useful. Re-download
> from Hugging Face if the raw zip is ever needed.

---

## What is actually being used, and for what

| Corpus | Role | Why |
|---|---|---|
| **WindowsAgentArena** (154) | primary external held-out set | Only corpus whose instructions are human-written *and* Windows desktop *and* in a real end-user voice. MIT. |
| **OSWorld** (417) | primary external held-out set | Forum-sourced provenance (superuser, quora, stackoverflow, YouTube). Apache-2.0. |
| **HWU64** (25,716) | paraphrase-robustness evidence | 697 independent crowdworkers, mean 376 wordings per intent. Answers "your paraphrases are your own" directly. |
| **CLINC-OOS** (1,200 OOS) | abstention benchmark | The standard benchmark for "no tool applies". Laya already ships `fit_abstention_thresholds`. |
| **Banking77** | methodology citation only | Canonical precedent for fine-grained labels inside one domain — the published justification for `hard_negatives.py`. Not trained on. |
| **AgentNet** (12,364 Windows) | scale, with a caveat | MIT and large, but instructions were LLM-polished. Cannot support an "externally authored" claim unqualified. |
| SLURP | **not used** — kept only to reproduce the overlap measurement | Derived from HWU64. |
| OmniACT, WebArena, AgentStudio | reference | Granularity, templating, and licence problems respectively. |

---

## Verified counts (recomputed locally, not from dataset cards)

### HWU64 — `raw/hwu64/hwu_orig.csv`
- **25,716 rows**, semicolon-delimited, **18 scenarios**, **68 `scenario_intent` pairs**,
  **697 distinct `userid`** (crowdworkers). *Verified.*
- Unique wordings per intent: **mean 376.3, median 257, min 6, max 1,440.** *Verified.*
- Why it matters: the CSV carries a `question` column holding the prompt the worker
  was shown, e.g. *"Write what you would tell your PDA in the following scenario: to
  set an alarm."* Workers were given the intent in prose and wrote their own command.
  That is per-intent paraphrase generation by 697 people — structurally the opposite
  of hand-authored phrasings, and the prompt text can be quoted as proof.
- Note: the repo is called "HWU64" but the released file has **68** intent pairs; 64
  was the curated subset used in the paper's NLU-service comparison.
- The canonical HF repo `nlu_evaluation_data` returns **HTTP 401** (removed in HF's
  loading-script purge). Use the GitHub CSV.

### SLURP — overlap with HWU64
- 16,496 unique normalised sentences; **12,546 (76.1%) appear verbatim in HWU64.**
  *Verified locally.*
- The surveying agent reported 90.9% under a looser normalisation. Either figure
  supports the same decision: **HWU64 ⊃ SLURP → MASSIVE (en-US) are one corpus.**
  Using two of them as independent evidence would be a methodological error.
  MASSIVE's only unique value is its 51 non-English localisations.

### CLINC150 — `raw/clinc150/clinc150.json`
- Splits: train 15,000 / val 3,000 / test 4,500 / oos_train 100 / oos_val 100 /
  **oos_test 1,000**. **150 in-scope intents**, exactly 150 wordings each. *Verified.*
- **1,200 unique out-of-scope utterances.** *Verified.*
- **Zero** of the 150 intents match `mail|file|folder|launch|click|screenshot|window`.
  *Verified.* CLINC has no email intent at all, no file operations, no app launching.
- The OOS items are deliberately plausible, not noise — verified samples include
  *"can you dim the brightness of my screen"* (superficially `interaction`-shaped) and
  *"how much has the dow changed today"* (superficially `research`-shaped). That makes
  it a real test of the 0.72 confidence gate rather than a free win.

### AgentNet — `raw/agentnet/meta.jsonl`
- **22,532 rows**; `system`: **Windows 12,364**, Darwin 5,168, Ubuntu 5,000. *Verified.*
- Windows `task_description_alignment`: High 9,446 / Medium 2,548 / Low 295 /
  Not Aligned 74. `task_description_ambiguity`: None 5,894 / Low 4,584 / Medium 1,665
  / High 221. *Verified.*
- After filtering Windows ∧ High alignment ∧ ambiguity ∈ {None, Low}: **9,439 rows,
  9,286 unique instructions.** *Verified.*
- **Caveat that must travel with any use of this corpus:** the CoT-synthesis pipeline
  includes a `claude-3-7-sonnet` summariser that "refines vague user-written goals
  into more precise and aligned task objectives". The instructions are therefore
  human-written-**then-LLM-polished**. Register is noticeably more spec-like than
  WAA's.
- Keyword buckets over the 9,439 clean instructions (overlapping): application 2,825
  · research/web 2,592 · file 739 · email 511 · calendar 422; 4,972 (52.7%) touch the
  tool surface by keyword. *Verified.* But reading samples shows heavy Office content
  (*"sort the table in ascending order ... in excel"*), so the genuinely routable
  figure is well below that.
- Action labels are **coordinate-level PyAutoGUI** — useless for semantic routing.

### WindowsAgentArena + OSWorld — harvested by `harvest_desktop.py`
- **WAA 154** tasks, **OSWorld 417** (368 Linux + 49 `examples_windows`). *Verified.*
- WAA ships a parallel `examples_noctxt/` directory — the same 154 tasks with context
  stripped. A loose directory match reads every WAA instruction twice and reports 308.
  `SHADOW_DIRS` in the harvester excludes it.
- After exact dedupe across both corpora: **488 unique instructions** (83 exact
  duplicates removed; ~2/3 of WAA was adapted from OSWorld, so an OSWorld row
  matching a WAA row is the Linux original). 23 near-duplicates flagged, not dropped.

---

## The gap that is not fillable by downloading anything

**No public dataset pairs natural-language instructions with semantic tool calls over
this tool surface.** Every OS-automation corpus labels actions at coordinate level
(`pyautogui.click(1732.5, 196.0)`). The only semantic-API exceptions are:

- **GUI-360** (MIT, 1.2M samples) — Word/Excel/PowerPoint only; tasks touching Edge,
  File Explorer or system settings were *explicitly filtered out*. Also LLM-rewritten.
- **AgentStudio** `single_api` — 43 tasks, right shape, AGPL-3.0.
- **AndroidControl** — has a genuinely semantic `open_app(app_name)` action, but it is
  mobile.

So the goal→tool mapping is unavoidably our own work. It cannot be cited — and it is
also the thing no one has built for Windows.

---

## Rejected, and why (so the decision is not re-litigated)

| Corpus | Reason |
|---|---|
| **MASSIVE / SLURP** | Same corpus as HWU64 (76.1% verbatim overlap measured). Double-counting. |
| **SNIPS 2017** | 7 intents, zero file/app/email/calendar/keyboard coverage. CC0, ~2,000 wordings per intent — usable only as a narrow web-search robustness probe. |
| **SNIPS built-in** | 328 utterances total. Too small. Licence conflict between sources. |
| **OmniACT** | Human-written with 4–7 paraphrases each, but **widget-level**: median 7 words, 64% are a single `pyautogui` line. *"Collapse side panel"*, *"Minimize the window using icon"*. A goal router never sees this input. ~200–400 rows usable for low-level mouse/keyboard tools only. |
| **AitW** | Instructions partly LLM-generated and the paper does not say which subset, so human and synthetic cannot be separated. |
| **AndroidWorld** | 116 tasks, each a single f-string template. "Unlimited variation" means unlimited *parameter values*, not phrasings. |
| **WebArena** | 812 instances from only 241 unique templates. Mock self-hosted sites. |
| **GUI-360** | LLM-rewritten instructions; Office-only; File Explorer explicitly excluded. |
| **OS-Atlas / ScreenSpot / WinSpot** | Element-level referring expressions with bounding-box labels, largely auto-extracted from a11y trees. |
| **GUI-World** | Video-understanding QA, partly LLM-generated. |
| **PC Agent-E** | 312 instructions, partly LLM-generated, 1.5 GB of screenshots. |
| **Mind2Web** | CC BY 4.0, genuinely crowdsourced, but 100% web navigation — 0% file/app/email/calendar. ~200–400 rows usable for the web-research tool alone. |

---

## Sources

HWU64: [GitHub](https://github.com/xliuhw/NLU-Evaluation-Data) ·
[paper](https://arxiv.org/abs/1903.05566) — file:
`AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv`
CLINC150: [HF `clinc/clinc_oos`](https://huggingface.co/datasets/clinc/clinc_oos) ·
[GitHub](https://github.com/clinc/oos-eval) ·
[paper](https://aclanthology.org/D19-1131/)
Banking77: [HF `PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) ·
[paper](https://arxiv.org/abs/2003.04807) — the `legacy-datasets/banking77` path is
deprecated and slated for deletion
AgentNet: [HF `xlangai/AgentNet`](https://huggingface.co/datasets/xlangai/AgentNet) ·
[OpenCUA paper](https://arxiv.org/abs/2508.09123)
WindowsAgentArena: [GitHub](https://github.com/microsoft/WindowsAgentArena) ·
[paper](https://arxiv.org/abs/2409.08264)
OSWorld: [GitHub](https://github.com/xlang-ai/OSWorld) ·
[paper](https://arxiv.org/abs/2404.07972)
SLURP: [GitHub](https://github.com/pswietojanski/slurp) ·
[paper](https://arxiv.org/abs/2011.13205)
MASSIVE: [HF `AmazonScience/massive`](https://huggingface.co/datasets/AmazonScience/massive)
AgentStudio: [GitHub](https://github.com/SkyworkAI/agent-studio) ·
[paper](https://arxiv.org/abs/2403.17918)
OmniACT: [HF `Writer/omniact`](https://huggingface.co/datasets/Writer/omniact) ·
[paper](https://arxiv.org/abs/2402.17553)
