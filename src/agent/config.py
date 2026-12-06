"""
Central agent configuration.

Values can be overridden with environment variables so you can A/B test models
and planning strategies without touching code, e.g.:

    set PLANNING_MODE=full_plan
    set POLICY_MODEL=smollm3-3b
"""
import os


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


# ── Planning strategy ────────────────────────────────────────────────────────
# "autoregressive" : regenerate ONE action every step from goal + history (new)
# "full_plan"      : legacy Hammer batch planner (generate many, drain one-by-one)
PLANNING_MODE = _env("PLANNING_MODE", "autoregressive")

# ── Models (Ollama tags) ─────────────────────────────────────────────────────
# Policy model used in autoregressive mode. LFM2.5 won the probe: only model that
# returns native structured tool_calls AND handled completion + failure recovery.
POLICY_MODEL = _env("POLICY_MODEL", "lfm2.5-2.6b")

# Legacy full_plan planner model (Hammer function-caller).
FULL_PLAN_MODEL = _env(
    "FULL_PLAN_MODEL",
    "hf.co/keisuke-miyako/Hammer2.1-1.5b-gguf-q4_k_m:Q4_K_M",
)

# ── Loop / inference tuning ──────────────────────────────────────────────────
MAX_STEPS = int(_env("MAX_STEPS", "12"))          # hard safety cap on loop length
HISTORY_WINDOW = int(_env("HISTORY_WINDOW", "8"))  # recent steps shown to the policy
NUM_PREDICT = int(_env("NUM_PREDICT", "512"))      # cap generation: enough for one call, bounds runaway thinking
# Larger budget used only on an escalation retry, when the capped attempt produced
# no usable tool call (i.e. the model may have been truncated mid-reasoning).
NUM_PREDICT_RETRY = int(_env("NUM_PREDICT_RETRY", "896"))
POLICY_TEMPERATURE = float(_env("POLICY_TEMPERATURE", "0.0"))

# Keep the policy model resident in RAM between steps so we pay the (large) cold
# load once per session instead of once per step. Ollama accepts a duration string.
KEEP_ALIVE = _env("KEEP_ALIVE", "30m")

# TOOL_SELECTION: how the policy's tool list is built each step.
#   "core"         — send a fixed, lean set of common GUI tools every step
#                    (small prompt, stable prefix, all common tools always present).
#                    Best speed/correctness trade-off on CPU. DEFAULT.
#   "flat"         — send all registry tools every step (original behavior; biggest prompt).
#   "hierarchical" — Laya picks a category (layer 1), then the SLM gets only that
#                    category's tools (layer 2). Smaller prompt BUT Laya can't reliably
#                    predict the next-step category in an autoregressive loop, so this
#                    can send the wrong tools and break multi-step tasks. Not recommended.
TOOL_SELECTION = _env("TOOL_SELECTION", "core")

# The lean set used by "core" mode. Must cover the agent's full GUI capability —
# a tool missing here means the policy simply cannot perform that step.
# Override with a comma-separated env var if your tasks need more (e.g. email/files).
POLICY_CORE_TOOLS = [
    t.strip() for t in _env(
        "POLICY_CORE_TOOLS",
        "open_app,open_application_gui,open_url,search_browser,"
        "type_text,press_key,press_hotkey,"
        "click,double_click,right_click,move_mouse,take_screenshot,"
        "get_unread_emails,get_upcoming_events,"  # Gmail / Calendar read (read-only, no send)
        "search_files,list_directory,"      # read-only file lookups
        "organize_files,open_folder,"       # one-shot organiser + show a folder (both ported from A)
        "research_topic,read_research,list_research,"   # web content -> disk -> re-read
        "goal_complete",
    ).split(",") if t.strip()
]

# Mutating file tools (move/copy/rename/create/delete) are deliberately NOT in the
# core set: they stay reachable through the full-tool escalation, so they only enter
# the prompt when the task actually needs them.

# delete_item permanently removes files and cannot be undone. A 2.6B model choosing
# paths on its own is a real risk, so it is blocked unless explicitly enabled:
#   $env:ALLOW_FILE_DELETE=1
ALLOW_FILE_DELETE = _env("ALLOW_FILE_DELETE", "0") not in ("0", "", "false", "False")

# Max characters of each past step's result shown to the policy. File listings and
# searches can be long; an unbounded result would bloat every later prompt, which on
# CPU is the exact cost the lean tool set exists to avoid.
HISTORY_RESULT_CHARS = int(_env("HISTORY_RESULT_CHARS", "600"))

# Laya confidence below this → fall back to sending ALL tools (protects multi-domain
# correctness when category routing is uncertain).
TOOL_ROUTING_CONFIDENCE = float(_env("TOOL_ROUTING_CONFIDENCE", "0.55"))

# ── GPU / device ─────────────────────────────────────────────────────────────
# Device for Laya (the torch-based router/verifier). Leave EMPTY for automatic
# detection, which is what you normally want: Laya picks cuda -> mps -> xpu -> cpu
# and falls back to CPU if the requested device is unavailable.
# Set explicitly ("cpu", "cuda", "cuda:1", "mps") only to override.
#
# NOTE: auto-detection can only find a GPU if torch was installed as a CUDA build.
# A "+cpu" wheel (e.g. 2.14.1+cpu) never sees a GPU. See DOCS/ setup notes.
#
# The policy model (LFM2.5) runs in OLLAMA, which does its own GPU detection and
# layer offloading — nothing here affects it. Check with: ollama ps
LAYA_DEVICE = _env("LAYA_DEVICE", "") or None

# DRY_RUN: when true, execute_tool_node simulates tool results instead of really
# opening apps / driving the mouse & keyboard. Lets you test the planning loop
# safely. Enable with: set DRY_RUN=1
DRY_RUN = _env("DRY_RUN", "0") not in ("0", "", "false", "False")
