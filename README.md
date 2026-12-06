# Autonomous Desktop Agent (Laya + LFM2.5)

An autonomous agent that controls a Windows desktop — opening apps, searching the web,
typing, and driving the mouse/keyboard — to complete multi-step goals stated in plain
English.

It runs a **true autoregressive loop**: at every step the policy model receives the
goal plus the history of what has happened (each action and its result) and emits
**exactly one** next action. No upfront plan is generated or replayed, so the agent
re-decides from the real state after every action and can recover from failures.

```
goal ──▶ observe history ──▶ policy picks ONE action ──▶ execute ──▶ verify ──▶ loop
                     ▲                                                    │
                     └──────────────── until goal_complete ◀──────────────┘
```

| Component | Model | Role |
|---|---|---|
| Policy ("what do I do next?") | **LFM2.5-2.6B** via Ollama | Picks one tool call per step |
| Router / verifier (System-1) | **Laya** (torch) | Fast categorization + step verification |
| Legacy batch planner (optional) | Hammer2.1-1.5B via Ollama | Old "plan-then-execute" mode, for comparison |

---

## 1. Requirements

| | Minimum | Notes |
|---|---|---|
| OS | **Windows 10/11** | Tools use Windows app-launching and `pyautogui` input control |
| Python | **3.11+** (3.13 tested) | |
| RAM | **8 GB** (16 GB recommended) | Laya ≈2.3 GB + policy model ≈2 GB loaded together |
| Disk | **~6 GB** | ~2 GB model + ~1.2 GB Python packages + ~2.3 GB Laya weights |
| Ollama | latest | Runs the policy model locally |
| GPU | optional | Auto-detected — see [GPU acceleration](#5-gpu-acceleration) |

> **Why Windows?** The interaction and application tools drive the real mouse/keyboard
> and launch apps via Windows search. The planning loop itself is OS-agnostic, but the
> tools are not.

---

## 2. Setup

### 2.1 Clone and create a virtual environment

```powershell
git clone <your-repo-url> IPD_models_testing
cd IPD_models_testing

python -m venv venv
.\venv\Scripts\Activate.ps1          # PowerShell
# .\venv\Scripts\activate.bat        # cmd
# source venv/Scripts/activate       # Git Bash

pip install -r requirements.txt
```

`requirements.txt` is intentionally **unpinned** (no `==` versions) so it resolves
cleanly across machines and Python versions. `torch` and `transformers` arrive
automatically as dependencies of `laya`.

> Always run the project with this venv's interpreter (`.\venv\Scripts\python.exe`).
> Installing into the global Python is not needed.

### 2.2 Install Ollama

Download and install from <https://ollama.com/download>, then confirm the daemon runs:

```powershell
ollama --version
ollama list
```

### 2.3 Get the policy model (LFM2.5-2.6B)

The agent looks for an Ollama model named **`lfm2.5-2.6b`** by default.

**Option A — pull from Hugging Face (simplest):**

```powershell
ollama pull hf.co/LiquidAI/LFM2.5-2.6B-GGUF:Q4_K_M
# give it the short name the config expects:
ollama cp hf.co/LiquidAI/LFM2.5-2.6B-GGUF:Q4_K_M lfm2.5-2.6b
```

**Option B — manual download** (use this if `ollama pull` cannot reach `hf.co`,
e.g. DNS blocked, corporate network, or a firewalled sandbox):

```powershell
mkdir models
curl -L -o models\LFM2.5-2.6B-Q4_K_M.gguf `
  "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/main/LFM2.5-2.6B-Q4_K_M.gguf"

"FROM ./LFM2.5-2.6B-Q4_K_M.gguf" | Out-File -Encoding ascii models\Modelfile.lfm
ollama create lfm2.5-2.6b -f models\Modelfile.lfm
```

After `ollama create`, Ollama holds its own copy of the weights, so the downloaded
`.gguf` in `models/` can be deleted to reclaim ~1.6 GB.

Verify:

```powershell
ollama list        # should show lfm2.5-2.6b
```

### 2.4 Optional — legacy batch planner model

Only needed if you want to A/B against the old plan-then-execute mode
(`PLANNING_MODE=full_plan`):

```powershell
ollama pull hf.co/keisuke-miyako/Hammer2.1-1.5b-gguf-q4_k_m:Q4_K_M
```

### 2.5 Optional — Google credentials (email & calendar tools)

Needed **only** for the Gmail/Calendar tools (`get_unread_emails`, `send_email`,
`create_event`, …). Skip for pure GUI automation.

1. In [Google Cloud Console](https://console.cloud.google.com/), create a project.
2. Enable the **Gmail API** and **Google Calendar API**.
3. Create an **OAuth client ID** of type *Desktop app*.
4. Download the JSON and save it as `credentials.json` in the project root.
5. On first run a browser opens for consent; `token.json` is then written automatically.

> `credentials.json` and `token.json` are in `.gitignore` and are **never** committed.
> Every device needs its own copy — these are personal secrets.

---

## 3. Running

```powershell
.\venv\Scripts\python.exe main.py
```

Then type a goal at the prompt:

```
You: open notepad, type meeting notes, then save by pressing ctrl s
You: search the web for the weather in Mumbai, then open github.com
```

Type `exit` or `quit` to stop.

### Dry run (no real mouse/keyboard) — recommended first

Simulates every tool result so you can watch the planning loop without the agent
actually taking over your desktop:

```powershell
$env:DRY_RUN=1
.\venv\Scripts\python.exe main.py
$env:DRY_RUN=$null                 # turn it back off
```

> ⚠️ Outside dry-run the agent **really** moves your mouse, types, and opens apps.
> Keep a hand near the keyboard; `Ctrl+C` stops it.

Each run is logged to `runs/<timestamp>/` with `goal.txt` and `steps.json`
(every action, its arguments, result, and verification outcome).

---

## 4. Configuration

Everything is environment-overridable — see [`src/agent/config.py`](src/agent/config.py).

```powershell
$env:TOOL_SELECTION="flat"; .\venv\Scripts\python.exe main.py
```

| Variable | Default | What it does |
|---|---|---|
| `PLANNING_MODE` | `autoregressive` | `autoregressive` (one action per step) or `full_plan` (legacy batch) |
| `POLICY_MODEL` | `lfm2.5-2.6b` | Ollama tag of the policy model |
| `FULL_PLAN_MODEL` | Hammer2.1 tag | Model used by `full_plan` mode |
| `TOOL_SELECTION` | `core` | `core` = lean fixed tool set (fast); `flat` = all tools; `hierarchical` = Laya-routed (**not recommended**, see below) |
| `POLICY_CORE_TOOLS` | 21 tools + `goal_complete` (GUI, read-only file lookup, organiser, read-only mail/calendar, research) | Comma-separated tool names for `core` mode. A tool missing here is only reachable via the slower full-set escalation |
| `ALLOW_FILE_DELETE` | `0` | `1` lets the agent permanently delete files (`delete_item`). **Blocked by default** — deletion is irreversible |
| `RESEARCH_STORE` | `research_store/` | Where `research_topic` saves fetched page text for later re-reading |
| `HISTORY_RESULT_CHARS` | `600` | Max characters of each past result shown to the policy (keeps long file listings from bloating the prompt) |
| `MAX_STEPS` | `12` | Hard cap on loop length |
| `HISTORY_WINDOW` | `8` | How many past steps the policy sees |
| `NUM_PREDICT` | `512` | Generation cap per step (bounds runaway reasoning) |
| `NUM_PREDICT_RETRY` | `896` | Larger budget used only on an escalation retry |
| `POLICY_TEMPERATURE` | `0.0` | Deterministic by default |
| `KEEP_ALIVE` | `30m` | Keeps the model in RAM between steps (avoids slow cold loads) |
| `LAYA_DEVICE` | *(empty = auto)* | Force Laya's device: `cpu`, `cuda`, `cuda:1`, `mps` |
| `DRY_RUN` | `0` | `1` simulates tool execution |

### Tool scope caveat

`core` mode sends 21 tools plus `goal_complete`: apps, web, keyboard, mouse,
screenshot, the read-only file lookups `search_files` and `list_directory`, the
one-shot organiser `organize_files` and `open_folder`, the **read-only** mail and
calendar tools `get_unread_emails` and `get_upcoming_events`, and the three research
tools (`research_topic`, `read_research`, `list_research`).

Deliberately **not** in it: `send_email` and `create_event` (they act outside this
machine, so they stay behind the escalation step) and the file-*changing* tools
(`move_file`, `copy_file`, `rename_file`, `create_folder`, `delete_item`). If the policy needs a missing tool it automatically
escalates to the full tool set (costing one extra model call), but for tasks that
routinely need them, either add the names to `POLICY_CORE_TOOLS` or run with
`TOOL_SELECTION=flat`.

**File tools:** their results are returned to the policy as readable text starting with
`OK:` or `ERROR:`. `search_files` states the answer outright: it lists exact-name matches
first (case-insensitive, matching Windows semantics) and labels everything else as
"name only contains ...", showing at most 8 of those. Without this, a search for `KUSH`
returns every `Kush_resume.pdf` too, and the model spends hundreds of tokens deciding
whether `Kush` counts as `KUSH`. Other listings are capped at 20 entries.

`search_files` stops at 100 matches, and a search of a whole drive can take over a
minute because it walks every directory. `delete_item` is disabled unless you set
`ALLOW_FILE_DELETE=1`.

**Research tools — web content the agent can actually read.** `search_browser` only
*opens* a page and returns `True`; nothing the page says ever reaches the model. That
made every "research X and write it up" goal impossible: the policy had to invent the
content. The `research` category closes that gap.

| Tool | What it does |
|---|---|
| `research_topic(query, max_sources=3)` | Searches the web, reads the top pages, **saves their text to disk**, returns a short digest + a `research_id` |
| `read_research(research_id, start=0, max_chars=1500)` | Reads the saved text back, one window at a time. Never touches the network |
| `list_research(query="")` | Lists what is already stored, by this run or any earlier one |

The store is the point. A 2.6B policy cannot hold several thousand words in context, and
`HISTORY_RESULT_CHARS` truncates every past result anyway — so the model is never asked
to remember the material. `research_topic` returns only a digest, and says in the result
string where the rest lives:

```
OK: researched 'agentic ai' — 2 source(s) read and SAVED.
STORED AS research_id='res_001'  (24905 characters on disk).
You do NOT need to remember this text. To read it later, call:
    read_research(research_id='res_001')
```

Those two facts lead the result deliberately, because later prompts truncate it. Ids are
short and sequential (`res_001`) rather than timestamps, since a small model has to copy
them back accurately; `read_research` also accepts the topic text as a fallback.

The store lives in `research_store/` (gitignored, override with `RESEARCH_STORE`) and
**persists across runs**, so a later session can `list_research` and re-read what an
earlier one gathered. All three tools are in `POLICY_CORE_TOOLS`, and all three are in
the planner's read-only set, so the redundancy guard stops the agent re-fetching a topic
it already has.

Implementation uses only `urllib` and `html.parser` from the standard library — no new
dependency, no API key. Search goes through DuckDuckGo's lite endpoint; pages are capped
at 400 KB fetched and 20 000 characters stored per source, with a short delay between
fetches.

`hierarchical` mode exists but is **not** recommended: Laya was designed to classify a
single explicit request, and cannot reliably predict the *next* step's category mid-task,
so it can send the wrong tools and stall a multi-step goal.

---

## 5. GPU acceleration

**GPU use is automatic — there is nothing to switch on in the code.** Both runtimes
detect hardware themselves:

- **Policy model (LFM2.5) → Ollama.** Ollama detects CUDA/ROCm/Metal and offloads
  layers on its own. Confirm what it chose:

  ```powershell
  ollama ps      # PROCESSOR column shows "100% GPU" or "100% CPU"
  ```

- **Laya (router/verifier) → torch.** With `LAYA_DEVICE` unset, Laya picks
  `cuda → mps → xpu → cpu` and falls back to CPU if the requested device is missing.
  On startup it prints which device it used.

### ⚠️ The one thing you must do for GPU

`pip install -r requirements.txt` installs a **CPU-only** torch wheel (e.g.
`2.14.1+cpu`), which can *never* see a GPU. On a machine with an NVIDIA GPU, replace it
with a CUDA build:

```powershell
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Verify:

```powershell
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# want: 2.x.x+cu124  12.4  True      (NOT '+cpu' / None / False)
```

Match the `cu###` tag to your driver — see <https://pytorch.org/get-started/locally/>.
Ollama does **not** depend on this; it ships its own GPU runtime.

### Expected performance

| | Per step |
|---|---|
| CPU only (12 cores) | ~15–45 s |
| With a CUDA GPU | typically several times faster |

Per-step time is prompt processing + generation. On CPU, prefill runs ~50 tok/s and
generation ~13 tok/s, so both the tool-schema size and the model's reasoning length
matter — hence `TOOL_SELECTION=core` and the `NUM_PREDICT` cap.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `OSError: The paging file is too small` | Not enough RAM/commit for Laya + the model. Close heavy apps, or increase the Windows page file (System → Advanced → Performance → Virtual memory). |
| `ollama pull` fails: `lookup hf.co: no such host` / timeout | Network blocks Hugging Face. Use **Option B** in §2.3 (manual download + `ollama create`). |
| `UnicodeEncodeError: 'charmap' codec can't encode '→'` | Console isn't UTF-8. `main.py` handles this; if you hit it in your own script, add `sys.stdout.reconfigure(encoding="utf-8")`. |
| Agent stops after one step, says task complete | Fixed — but if it recurs, a needed tool is probably absent from `POLICY_CORE_TOOLS`. The log now prints `⚠️ Stopping: could not determine a next action`. Try `TOOL_SELECTION=flat`. |
| Every step takes 50–60 s | Expected on CPU with a large prompt. Keep `TOOL_SELECTION=core`, keep `KEEP_ALIVE` set, and see §5 for GPU. |
| `Warning: 'laya' package not found` | `pip install laya` inside the venv; routing falls back to the SLM otherwise. |
| Model not found / wrong name | `ollama list` and make sure a model matches `POLICY_MODEL` (default `lfm2.5-2.6b`). |

---

## 7. Project layout

```
main.py                     Interactive entry point (REPL loop)
requirements.txt            Unpinned Python dependencies
src/
  agent/
    config.py               All tunables (env-overridable)
    graph.py                LangGraph wiring of the loop
    nodes.py                Graph nodes: plan, execute, save, verify
    planner.py              Policy: generate_next_action() + legacy full-plan
    verifier.py             Step verification (shares Laya with brain.py)
    state.py                AgentState schema
    memory/storage.py       Per-run persistence (runs/<timestamp>/steps.json)
    router/
      brain.py              Laya router (single shared instance)
      parser.py             Rule-based request parsing
      slm_fallback.py       SLM fallback when Laya is unsure
  tools/
    registry.py             Tool catalogue + JSON schemas
    research/               Web research: fetch -> extract -> save to disk -> re-read
    application/ browser/ interaction/ file_explorer/
runs/                       Per-run logs (gitignored)
research_store/             Saved web research, keyed by research_id (gitignored)
DOCS/                       Background research & design notes
tests/                      Model probes and experiments
```

---

## 8. Further reading

Design notes and research live in [`DOCS/`](DOCS/):

- [`SLM_Agent_Models_README.md`](DOCS/SLM_Agent_Models_README.md) — evaluation guide for
  the candidate small tool-calling models and the target architecture.
- [`laya_agentic_routing_guide.md`](DOCS/laya_agentic_routing_guide.md) — how Laya is used
  for routing, confidence thresholds, and criteria design.
- [`laya_autoregressive_plan.md`](DOCS/laya_autoregressive_plan.md) — the original plan for
  the autoregressive rewrite, including the vision-policy (Holo2) design that is **not**
  yet implemented.
