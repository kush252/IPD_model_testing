# Agent Test Commands

A list of multi-step daily-task commands to run against both systems, with the system each
one should be run on and what it is expected to do. Fill in the **Result** column as you go.

**35 tests total** — 24 for System B, 15 for System A (some overlap for direct comparison).
Completed so far: 23 runs with results. New A-specific tests: #26–33. New cross-system pairs: #34, #35.

Legend for **Expect**:

| | Meaning |
|---|---|
| ✅ | Already proven in `runs/` — a regression if it fails |
| 🟡 | Should work from the tool set, but not yet observed end to end |
| ⚠️ | Stress test — expected to strain a known limit; failing is informative, not a bug |

Legend for **Result**: `PASS` / `PARTIAL` (some steps verified) / `FAIL` — add the run id.

---

## How to run

**System B — autoregressive (default for almost everything):**

```powershell
cd "D:\Kush\2nd Year\projects\IPD_models_testing"
.\venv\Scripts\python.exe main.py
```

**System A — plan-then-execute (only where the table says A):**

```powershell
cd "D:\Kush\2nd Year\projects\IPD"
.\venv\Scripts\python.exe main.py
```

Then type the command verbatim at the `You:` prompt.

### Before you start

- **Ollama must be running** and `ollama list` must show `lfm2.5-2.6b` (B) /
  the Hammer tag (A).
- The first prompt of a session loads Laya and the policy model — allow 30–60 s on CPU
  before step 1 appears. Later steps are faster (`KEEP_ALIVE` keeps the model resident).
- **The agent really drives your mouse and keyboard.** Keep a hand near `Ctrl+C`.
- Dry run exists **only in system B** and simulates every tool, so it cannot test the
  research store (nothing is fetched or saved):
  ```powershell
  $env:DRY_RUN=1    # planning loop only, no real actions
  $env:DRY_RUN=$null
  ```
- System A has no dry run — it always acts for real.

### Where to check afterwards

- `runs/<timestamp>/steps.json` — every step, tool, argument, result and `verified` flag.
- `research_store/index.json` — what research was saved, under which `research_id`.
- A step with `"verified": false` is the thing to look at first.

---

## Tier 1 — Core GUI (run these first to confirm the stack is healthy)

| # | Command | Sys | Steps | Tools | Expect | Result |
|---|---|---|---|---|---|---|
| 1 | `open notepad, type meeting notes, then save by pressing ctrl s` | B | 3 | `open_app → type_text → press_hotkey` | ✅ | **PASS** 3/3 · 112s · `20261105_011649` |
| 2 | `open calculator type 1250 + 500 and press enter` | B | 3 | `open_app → type_text → press_key` | ✅ | **PASS** 3/3 · 85s · `20261105_011841` |
| 3 | `open chrome and go to github.com` | B | 2 | `open_app → open_url` | 🟡 | **PASS** 2/2 · 52s · `20261105_012006` |
| 4 | `search for peft fine tuning then take a screenshot then open word type 'fine tuning methods' then press hotkey ctrl v` | B | 5 | `search_browser → take_screenshot → open_app → type_text → press_hotkey` | ✅ | **PASS** 5/5 · 301s · chose `research_topic` over `search_browser` |

> On #4 the final `ctrl+v` is the step that fails on system A (see Tier 6, #22). Worth
> running on B to see whether the loop handles it differently.

---

## Tier 2 — File questions (read-only, safe)

| # | Command | Sys | Steps | Tools | Expect | Result |
|---|---|---|---|---|---|---|
| 5 | `is there a folder named 'KUSH' anywhere in D drive` | B | 1–2 | `search_files` | ✅ | **PASS** 1/1 · 291s · `20261104_235615` |
| 6 | `what all is there inside the KUSH folder in D` | B | 2 | `search_files → list_directory` | ✅ | **PASS** 2/2 · 192s · `20261105_000107` |
| 7 | `list the files in D:\Kush\2nd Year\projects and tell me whether a folder named IPD exists` | B | 1–2 | `list_directory` | ✅ | **PASS** 1/1 · 96s · `20261105_000419` |
| 8 | `find out how many files are in D:\Kush\2nd Year\projects\IPD\temp` | B | 1–2 | `list_directory` | 🟡 | **PASS** 1/1 · 92s · `20261105_000555` |

> These also exercise the **redundant-read guard**: if the agent re-runs the same search
> instead of answering, the guard should nudge it once and then stop with what it has.
> Watch for `already succeeded and its result is in HISTORY` in the trace.

---

## Tier 3 — Research (the new capability — test these carefully)

These need **network access**. Nothing here works under `DRY_RUN=1`.

| # | Command | Sys | Steps | Tools | Expect | Result |
|---|---|---|---|---|---|---|
| 9 | `research agentic ai` | B | 1–2 | `research_topic` | 🟡 | **PASS** 2/2 · 142s · `20261105_000727` |
| 10 | `list what research is already stored` | B | 1 | `list_research` | 🟡 | **PASS** 1/1 · 38s · `20261105_000949` |
| 11 | `research transformer architecture then read the stored research` | B | 2–3 | `research_topic → read_research` | 🟡 | **PASS** 2/2 · 69s · `20261105_001027` |
| 12 | `research the latest developments in machine learning and tell me the key points` | B | 2–3 | `research_topic → read_research` | 🟡 | **PASS** 2/2 · 74s · `20261105_001136` |
| 13 | `check what research is already stored, then research agentic ai only if it is missing` *(run after #9)* | B | 2–3 | `list_research` → ideally `goal_complete`, not a re-fetch | ⚠️ | **PASS** 2/2 · 112s · used `list_research`+`read_research`, did **not** re-fetch |
| 14 | `research quantum computing, then open notepad and type a short summary of it` | B | 4–5 | `research_topic → read_research → open_app → type_text` | ⚠️ | **PASS** 5/5 · 265s · read research first, typed an accurate summary |

**What to check on #9:** the result should contain `STORED AS research_id='res_001'` and
`research_store/res_001/notes.md` should exist on disk.

**What to check on #13 — and a known gap.** The redundancy guard only looks at the *current
run's* history, and every new prompt starts a new run. So asking for the same topic in a
fresh prompt will re-fetch it from the web; the guard only prevents a repeat *within* one
goal. The store itself does persist across runs, so the information is there — the agent
just has to be told to look. #13 tests whether the policy uses `list_research` to find that
out rather than fetching again. If it re-fetches anyway, that is the gap, not a crash:
cross-run deduplication would need the guard to consult `research_store/index.json` instead
of the run history.

To see the guard actually fire, put both calls in one goal:
`research agentic ai and then research agentic ai again` — the second identical call should
be refused once with `already succeeded and its result is in HISTORY`.

**#14 is the headline test** — before the research tools existed this was impossible, because
`search_browser` returns only `True` and the model had to invent the content. Watch whether
the policy actually calls `read_research` before typing, or skips straight to typing from
memory. If it types without reading, the summary is invented and the test has failed even
if every step shows `verified: true`.

---

## Tier 4 — Email and calendar

Needs `credentials.json` and a completed OAuth consent. Email/calendar tools are **not**
in B's core set, so each one costs an extra escalation call — expect a slower first step.

| # | Command | Sys | Steps | Tools | Expect | Result |
|---|---|---|---|---|---|---|
| 15 | `check my unread emails` | B | 1 | `get_unread_emails` | ✅ | **FAIL** 2/6 · ⚠ sent 4 unintended emails · `20261105_001551` |
| 16 | `what are my upcoming events` | B | 1 | `get_upcoming_events` | 🟡 | **PARTIAL** 2/3 · re-run after verifier fix: 12 steps → 3 |
| 17 | `read latest email from inbox, then create a calendar event` | A | 2–4 | `get_unread_emails → email_triage → create_event` | ✅ | not run |
| 18 | `check my unread emails, identify meeting requests, schedule them in my calendar and send confirmations` | A | 3–5 | triage → `create_event` / `send_email` | 🟡 | **excluded** (sends real email) |
| 19 | `open notepad, write a summary of my upcoming schedule, and save it` | B | 4 | `get_upcoming_events → open_app → type_text → press_hotkey` | ⚠️ | **STUCK** 3/3 · opened notepad twice, never typed · `20261105_013023` |

> **#17 and #18 are system A only** — the Laya e-mail triage node that classifies a message
> into SCHEDULE / REPLY / IGNORE exists only in that branch.
>
> **#19** is the one real-data desktop task: the schedule text comes from the calendar, not
> from the model. The risk is the tail — `ctrl+s` opens a Save dialog that needs a filename
> typed into it, and no run so far has been observed completing that dialog.

---

## Tier 5 — System A (plan-then-execute)

These run on **System A** (`D:\Kush\2nd Year\projects\IPD`). Hammer plans the full sequence
upfront in one shot; the agent drains the plan step by step without re-deciding.

**A's strengths:** single-tool or fixed-sequence tasks where the entire plan is knowable
before execution starts. Fast on these — typically 10–40 s. `organize_files` is A-only.

**A's limits:** any task where step N depends on the *result* of step N-1 (clipboard content,
a filename the search just returned, a date read from an email). The plan is frozen, so
those dependencies silently become wrong assumptions.

**Before every file-mutating test:** reset the scratch folder
(`D:\Kush\2nd Year\projects\IPD\temp`) to its original 9 loose files.

### 5a — A strengths (expect PASS)

| # | Command | Steps | Tools | Expect | Result |
|---|---|---|---|---|---|
| 20 | `organise the files in D:\Kush\2nd Year\projects\IPD\temp` | 1 | `organize_files` | ✅ | **PASS** 1/1 · 22s · grouped 9 files into 5 folders · `20261105_015658` |
| 26 | `open notepad and type hello world` | 2 | `open_app → type_text` | ✅ | |
| 27 | `open calculator, type 1250 plus 500 and press enter` | 3 | `open_app → type_text → press_key` | 🟡 | |
| 28 | `open chrome and go to github.com` | 2 | `open_app → open_url` | 🟡 | |
| 29 | `list what is inside D:\Kush\2nd Year\projects\IPD\temp` | 1 | `list_directory` | 🟡 | |
| 30 | `create a folder called TestA inside D:\Kush\2nd Year\projects\IPD\temp` | 1 | `create_folder` | 🟡 | |

> **#26–28** are the same goals as B's Tier 1 tests (#1–3). Run them on A and compare
> step counts and latency — A should match or beat B on these since the plan is trivially
> correct for a 2-step task.

### 5b — A limitations (expect PARTIAL or FAIL)

| # | Command | Steps | Why it strains | Expect | Result |
|---|---|---|---|---|---|
| 21 | `open folder at "D:\Kush\2nd Year\projects\IPD\temp" then organise the research papers in that folder` | 2–3 | Re-planner appends a spurious `search_files` after `open_folder` | ⚠️ | **FAIL (goal)** 1/1 steps verified, only `open_folder` ran — folder untouched · `20261105_015720` |
| 31 | `search for the latest python release, take a screenshot and save it in D:\Kush` | 3–4 | Save-dialog needs a typed filename — plan cannot know it in advance | ⚠️ | |
| 32 | `find the pdf files in D:\Kush\2nd Year\projects\IPD\temp and move all of them into a new folder called Papers` | 3–5 | Move count depends on search result — plan is fixed before the search runs | ⚠️ | |
| 33 | `open notepad, type the name of the first file in D:\Kush\2nd Year\projects\IPD\temp` | 3 | Type-step argument depends on the list result — Hammer must guess it at plan time | ⚠️ | |

> **#31** is A's version of the ctrl+v failure: a later step needs data the plan cannot
> know (the Save-As filename). Watch whether Hammer guesses a filename or stalls.
>
> **#32** is the cleanest data-dependency test: search returns N files, plan says move K.
> If N ≠ K, some files are missed or the agent errors. Check `temp/Papers/` after the run.
>
> **#33** is the purest form of the tool-success-vs-goal-success gap: Hammer will plan
> `type_text(text="<invented filename>")`, execute it successfully, verify it — and type
> the wrong thing. Every step green; goal not met.

---

## Tier 6 — Cross-system comparison (the core result)

Run these on **both systems** and compare. The difference is the thesis.

| # | Command | Sys | Steps | Why it strains | Expect | Result |
|---|---|---|---|---|---|---|
| 22 | `search for peft fine tuning take a screenshot open word and press ctrl v` | **A** | 4 | Plan fixed before clipboard state is known | ⚠️ | **PARTIAL** 3/4 · 39s · `ctrl+v` unverified · `20261105_015619` |
| 4 | *(same goal as #22, run on B)* | **B** | 5 | B re-decides after each step, routes to `research_topic` | ✅ | **PASS** 5/5 · 301s · `20261105_012006` |
| 20 | `organise the files in D:\Kush\2nd Year\projects\IPD\temp` | **A** | 1 | A's `organize_files` — single deterministic call | ✅ | **PASS** 1/1 · 22s · `20261105_015658` |
| 34 | *(same goal as #20, run on B)* | **B** | 2–3 | B now has `organize_files` too — compare speed & grouping | 🟡 | |
| 33 | `open notepad, type the name of the first file in D:\Kush\2nd Year\projects\IPD\temp` | **A** | 3 | Hammer must invent the filename at plan time | ⚠️ | |
| 35 | *(same goal as #33, run on B)* | **B** | 3 | B reads the directory result before deciding what to type | 🟡 | |
| 23 | `create a folder called TestReports in D:\Kush and then list what is inside it` | **B** | 2–3 | `create_folder` outside core set → escalation overhead | ⚠️ | **PASS** 3/3 · 356s · `20261105_013525` |
| 24 | `find my latest submission email, locate the files it mentions, and copy them into a new folder on D drive` | **B** | 5–8 | Multi-domain: email text → filenames → copy | ⚠️ | not run |
| 25 | `find all my presentation files in D drive, create a folder called Presentations and move them there` | **B** | 6–12 | One `move_file` per file → hits `MAX_STEPS=12` | ⚠️ | **STUCK** 4/4 · moved 2 of 3 .pptx · `20261105_014120` |

> **#22 vs #4** is the headline contrast: same goal, A partial in 39s, B passes in 301s.
> A is faster but structurally wrong; B is slower but actually finishes.
>
> **#20 vs #34** is the reverse: a task with no mid-execution dependency. A wins on speed.
> Both should produce the same folders; the question is whether B's one-step `organize_files`
> matches A's quality now that it has the same keyword categoriser.
>
> **#33 vs #35** is the purest tool-success-vs-goal-success demo. A will type a filename
> it invented at plan time (all steps green, wrong output). B will read the directory first,
> then type the actual first filename. Same step count, completely different correctness.
>
> **#24** needs email OAuth and autonomy on. The most ambitious test: every step uses real data.
>
> **#25** should stop at `MAX_STEPS`, not error. That is the documented scaling limit.

---

## Known limits to expect (not bugs)

| Limit | Effect on a test |
|---|---|
| `MAX_STEPS = 12` | Any task needing more than ~12 actions stops mid-way |
| No file-content reading | The agent can find a `.pdf` and move it, but never read what is inside it |
| `search_browser` returns only `True` | Opening a page tells the agent nothing — that is what `research_topic` is for |
| Save dialogs | `ctrl+s` opens a dialog; completing it is untested territory |
| Non-core tools | Email, calendar and file-changing tools cost one extra model call per use in B |
| CPU latency | 6–45 s per step is normal without a GPU |

## Recording results

For each command, note: the **run id** (printed as `📁 Run ID:` at the start), the number of
steps it took, and which steps show `"verified": false` in `runs/<run id>/steps.json`.
A task where every step verifies but the *goal* was not met is the most important case to
write down — that is the tool-success-vs-goal-success gap, and it is invisible in the
step-level numbers.
