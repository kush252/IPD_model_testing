"""
Brain — Routing engine for the autonomous agent.
Architecture:
  Laya (System-1, fast) → confidence check → SLM fallback (qwen2.5:1.5b via Ollama) if low confidence
"""

import json
import os

# --- Confidence threshold ---
# Below this value, Laya's decision is considered unreliable and the SLM fallback is used.
#
# 0.35, re-fitted for checkpoint v3. On the two previous checkpoints there was
# nothing to fit:
#
#   untrained  separation 0.059 (mean conf 0.842 right / 0.783 wrong) -- no signal
#   v2         0.976 accuracy but 6 of its 10 errors were at confidence 0.90-0.94.
#              A gate cannot catch a confidently wrong row, and the sweep returned
#              0.00 because at 0.976 every threshold clears a 10% error bar. 0.72
#              was a guess with a reason, not a fit.
#
# v3 is the first checkpoint where the number is measurable. On the 408-row bench
# (research/fit_gate.py, research/gate_fit.json):
#
#   mean confidence when right 0.945, when wrong 0.149 -> separation 0.795
#   its 2 errors sit at 0.0867 and 0.2123
#   the lowest CORRECT prediction sits at 0.5140
#
# so (0.2123, 0.5140) is an EMPTY band and every threshold inside it behaves
# identically: 99.5% coverage, zero errors accepted, zero correct rows rejected.
# 0.35 is near the middle of that band, so it has margin on both sides rather
# than sitting on an observed value.
#
# This is faster as well as more accurate. 0.72 fell above the lowest correct
# confidence, so it pushed ~2.2% of rows -- all of them right -- into the SLM
# fallback, which is the slowest thing in the loop.
#
# HONEST LIMIT: fitted on 2 errors, so 2 points. Leave-one-out catches 1 of 2.
# It is a defensible default, NOT a calibrated value, and the band's width is
# doing the work rather than its centre. The external review set
# (research/external/out/review_desktop.csv, 488 unreviewed rows) is what would
# turn it into a fit. Abstention still has no out_of_scope CLASS to fall back to.
#
# TWO VALUES, because 0.35 is a property of checkpoint v3 and not of the module.
# The band it sits in was measured on v3's predictions; the stock Router has a
# completely different confidence distribution (mean 0.842 when right, 0.783
# when wrong -- separation 0.059), and applying 0.35 to it would be a gate four
# times looser than the one it was given, fitted on a model it has never seen.
# The chosen value is reconciled with FINETUNED after the checkpoint load below.
# 0.35 was fitted on v3, whose errors sat at 0.087/0.212 with the lowest
# correct row at 0.514 -- a clean empty band. v5 has no such band. Its 10
# errors on the 677-row bench run 0.567 to 0.981 and its lowest CORRECT row is
# 0.527, so right and wrong overlap and no threshold separates them. Measured
# tradeoff on that bench:
#
#     thresh   errors caught   correct deferred
#     0.35          0/10         0            <- inert, catches nothing
#     0.60          3/10         3  (0.4%)
#     0.95          7/10        11  (1.6%)
#     0.98          9/10        83  (12.4%)
#
# 0.95 is chosen because the two outcomes are not symmetric: a deferral costs
# one planner round (~17 s) while an un-caught error is an action taken on the
# user's desktop, and some of those tools delete files or send mail. Paying
# 1.6% more latency to avoid 7 of 10 wrong actions is the right side of that
# trade; 0.98 is not, at 12.4%.
#
# This is a worse gate than v3's in the one sense that matters: v3's threshold
# sat in a band containing NO rows, so it was safe by construction. v5's sits
# inside the overlap and is a judgement call on costs. It should be refitted
# the moment there is a checkpoint with real separation again.
_THRESHOLD_FINETUNED = 0.95
_THRESHOLD_STOCK = 0.72
_THRESHOLD_ENV = os.environ.get("CONFIDENCE_THRESHOLD")
CONFIDENCE_THRESHOLD = (float(_THRESHOLD_ENV) if _THRESHOLD_ENV
                        else _THRESHOLD_FINETUNED)

# --- Which weights ---------------------------------------------------------
# The fine-tuned checkpoint is a different model from the stock Router in three
# ways that all have to be honoured together or the output is silently wrong:
#
#   1. question id is "label", not "category"
#   2. `criteria` is a LIST of bare label names in training-CSV order, not a dict
#      of prose. laya derives labels by order of appearance in the training csv,
#      so the order is part of the model, not a presentation choice.
#   3. the input is render_state(goal, history), not the raw request string.
#      Even a first step is "GOAL: x\nDONE: (nothing yet)\nNEXT:", not a sentence.
#
# So the spec is read from the checkpoint rather than restated here. Restating it
# is how it drifts.
# models/laya-router-cat-v3 is checkpoint v3. It replaces fine_tune_output/ (v2)
# as the default because on the SAME 408-row bench, with the same training
# recipe and only the data changed:
#
#                        v2      v3
#   overall acc         0.907   0.995
#   STEP acc            0.776   0.992
#   GAP acc             0.795   1.000
#   open_url as a
#     continuation      0/10    9/10     <- v2 got every one of them wrong
#   per-axis pooled     0.919   1.000  (5/5 axes vs 4/5)
#
# v2 remains on disk at fine_tune_output/ and is still the published
# kushhhhhh16/laya-router-cat-v2, so the comparison stays reproducible:
#   ROUTER_CHECKPOINT=fine_tune_output ./venv/Scripts/python.exe ...
#
# Falls back to v2 if v3 was never downloaded, so a fresh clone still runs.
_CKPT_DEFAULTS = ["models/laya-router-cat-v5",
                  "models/laya-router-cat-v3", "fine_tune_output"]
_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..")
ROUTER_CHECKPOINT = os.environ.get("ROUTER_CHECKPOINT") or next(
    (os.path.join(_REPO, p) for p in _CKPT_DEFAULTS
     if os.path.exists(os.path.join(_REPO, p, "questions.json"))),
    os.path.join(_REPO, _CKPT_DEFAULTS[-1]))
USE_FINETUNED = os.environ.get("USE_FINETUNED", "1") not in ("0", "", "false", "False")

laya_router = None
FINETUNED = False
LAYA_QUESTIONS = None

try:
    import torch
    import laya as _laya
    from laya import Router
    from src.agent import config

    _ckpt = os.path.abspath(ROUTER_CHECKPOINT)
    _spec = os.path.join(_ckpt, "questions.json")

    if USE_FINETUNED and os.path.isdir(_ckpt) and os.path.exists(_spec):
        laya_router = _laya.load(_ckpt, device=config.LAYA_DEVICE or (
            "cuda" if torch.cuda.is_available() else "cpu"))
        LAYA_QUESTIONS = json.load(open(_spec, encoding="utf-8"))
        FINETUNED = True
        print(f"[Laya] fine-tuned checkpoint: {_ckpt}")
        print(f"[Laya] categories: {LAYA_QUESTIONS['label']['criteria']}")
    else:
        if USE_FINETUNED:
            print(f"[Laya] no checkpoint at {_ckpt} -> stock Router "
                  "(state conditioning OFF)")
        laya_router = Router(preload=True, device=config.LAYA_DEVICE)

    _dev = getattr(getattr(laya_router, "device", None), "type", config.LAYA_DEVICE or "auto")
    if torch.cuda.is_available():
        print(f"[Laya] GPU detected ({torch.cuda.get_device_name(0)}) -> device={_dev}")
    else:
        print(f"[Laya] No CUDA GPU visible (torch {torch.__version__}) -> running on CPU")
except ImportError:
    laya_router = None
    print("Warning: 'laya' package not found. Routing will use SLM fallback only.")

# Now that it is known WHICH weights loaded, pick the threshold they were fitted
# for. An explicit CONFIDENCE_THRESHOLD in the environment always wins.
if _THRESHOLD_ENV is None and not FINETUNED:
    CONFIDENCE_THRESHOLD = _THRESHOLD_STOCK
    print("[Brain] stock Router -> CONFIDENCE_THRESHOLD %.2f "
          "(0.35 was fitted on checkpoint v3 and does not transfer)"
          % CONFIDENCE_THRESHOLD)

from src.tools.registry import get_top_level_categories, get_category_tools
from src.agent.router.slm_fallback import slm_categorize, slm_select_tool
from src.agent.router.state_format import render_state

# ---------------------------------------------------------------------------
# Rich Laya criteria (guide Section 8: explicit descriptions + examples + contrasts)
# ---------------------------------------------------------------------------

CATEGORY_CRITERIA = {
    "research": (
        "Requests to find information about a topic and actually USE what is found \u2014 "
        "researching something, gathering information, reading up on a subject, summarising "
        "it, or preparing a report or briefing from it. These tools fetch the page text, save "
        "it to disk and return it to the agent, so the agent can act on the content. "
        "Examples: 'research agentic AI', 'find the latest developments in machine learning', "
        "'read up on transformers', 'prepare a summary of X', 'find out about Y', "
        "'what has already been researched'. "
        "Use this INSTEAD of 'browser' whenever the information must be read and used by the "
        "agent, rather than merely displayed on screen for the human to read."
    ),

    "browser": (
        "Requests that need the internet — searching for information, looking something up, "
        "finding facts, opening a website, visiting a URL, or asking questions about the world. "
        "Examples: 'what is X', 'how many Y', 'search for Z', 'where is X', 'open youtube.com', "
        "'find information about X'. NOT for opening desktop apps or controlling the mouse/keyboard. "
        "NOT for researching a topic whose content the agent itself must read and use \u2014 "
        "that is 'research'. This category only OPENS a page for the human to look at."
    ),
    "application": (
        "Requests to launch or open a locally installed desktop application on this computer. "
        "Examples: 'open WhatsApp', 'launch Spotify', 'start Notepad', 'open VS Code', 'run Chrome'. "
        "The key signal is an app name following a launch verb. "
        "NOT for internet searches or keyboard/mouse actions."
    ),
    "interaction": (
        "Requests to physically control the keyboard or mouse — pressing keys, clicking, typing text, "
        "moving the cursor, scrolling, using key combinations, or switching windows. "
        "Examples: 'press enter', 'press alt tab', 'click here', 'move the mouse', 'type hello', "
        "'press ctrl+c', 'scroll down', 'switch the app', 'hold shift'. "
        "NOT for opening apps or searching the internet."
    ),
    "file_explorer": (
        "Requests to work with files and folders on this computer \u2014 finding, listing, "
        "moving, copying, renaming, deleting, organising, or opening a folder to look "
        "inside it. "
        "Examples: 'what files are in D:\\\\temp', 'find report.pdf', 'move X to Y', "
        "'rename this file', 'organise my downloads', 'show me that folder', "
        "'delete the old logs', 'how big is this file'. "
        "The key signal is a path, a filename, or a folder being the thing acted on. "
        "NOT for launching the File Explorer application itself with no folder in mind "
        "\u2014 that is 'application'."
    ),
}

TOOL_CRITERIA = {
    "research": {
        "research_topic": (
            "Use when a topic must be looked up on the internet for the first time. It fetches "
            "the pages, saves their text to disk, and returns a digest plus a research_id. "
            "Examples: 'research agentic AI', 'find the latest developments in X'."
        ),
        "read_research": (
            "Use when information was already gathered by research_topic and now needs to be "
            "read back, using the research_id from that earlier result. Does not use the internet."
        ),
        "list_research": (
            "Use to find out what has already been researched and saved on disk, before "
            "fetching a topic again. Does not use the internet."
        )
    },

    "browser": {
        "open_url": (
            "Use when the target is an exact website address or URL to navigate to directly. "
            "Examples: 'go to github.com', 'open https://google.com', 'visit reddit.com'. "
            "The input must be a URL, not a question or phrase."
        ),
        "search_browser": (
            "Use when the target is a question, a topic, or any phrase that needs to be searched online. "
            "Examples: 'what is machine learning', 'weather in Mumbai', 'best restaurants near me'. "
            "Use this for anything that is not already a full URL."
        )
    },
    "application": {
        "open_app": (
            "The primary and preferred method to open any application. Uses Windows Search to find and launch it. "
            "Works for all apps including WhatsApp, Spotify, Notepad, VS Code, Chrome, etc."
        ),
        "open_application_gui": (
            "Same as open_app but explicitly simulates Windows key press and typing. "
            "Use only if open_app is unavailable."
        ),
        "open_application_cmd": (
            "Opens an application through the command line. Only use for apps with known CLI commands "
            "like 'code' for VS Code or 'notepad'. NOT for mobile/store apps like WhatsApp."
        )
    },
    "interaction": {
        "type_text": (
            "Types out a string of text character by character as if typed on a keyboard. "
            "Examples: 'type hello world', 'write this message'."
        ),
        "press_key": (
            "Presses a single keyboard key. "
            "Examples: 'press enter', 'press escape', 'press tab', 'press space', 'press backspace'."
        ),
        "press_hotkey": (
            "Presses a combination of keys held simultaneously. "
            "Examples: 'press ctrl+c', 'press alt+tab', 'press ctrl+alt+delete', 'switch app'. "
            "Use for any multi-key shortcut."
        ),
        "move_mouse": (
            "Moves the mouse cursor to a specific (x, y) position on screen. "
            "Examples: 'move the mouse', 'move cursor to position'."
        ),
        "click": (
            "Performs a mouse click. Can be left or right click at a coordinate. "
            "Examples: 'click here', 'left click', 'click on the button'."
        ),
        "double_click": (
            "Performs a double-click at a position. "
            "Examples: 'double click', 'open file by double clicking'."
        ),
        "right_click": (
            "Performs a right-click to open context menus. "
            "Examples: 'right click', 'open context menu'."
        ),
        "get_mouse_position": (
            "Returns the current coordinates of the mouse cursor. "
            "Examples: 'where is the mouse', 'get cursor position'."
        )
    }
}


# ---------------------------------------------------------------------------
# Public routing functions
# ---------------------------------------------------------------------------

def router_is_finetuned() -> bool:
    """True when the state-conditioned checkpoint is loaded.

    Callers use this to decide whether passing goal+history is worth anything,
    and whether to keep deterministic short-circuits that exist only because the
    stock router was unreliable.
    """
    return FINETUNED


def peek_category(goal: str, history=None, request: str = None):
    """The router's own opinion, with NO SLM fallback. Returns (choice, confidence).

    Separate from categorize_with_laya on purpose. That function is allowed to hand
    a low-confidence case to the SLM, which is right when something is about to be
    executed on the answer. A cross-check wants the router's unaided judgement --
    routing through the fallback would compare the planner against the SLM instead
    of against the model being evaluated.

    Returns (None, 0.0) if no router is loaded or the call fails. A measurement
    must never be able to break a run.
    """
    if not laya_router:
        return None, 0.0
    try:
        if FINETUNED:
            text = render_state(goal, history)
            questions, qid = LAYA_QUESTIONS, "label"
        else:
            text = request or goal
            questions = {"category": {"type": "choice",
                                      "instructions": "You are routing a user request "
                                                      "to the correct system. Choose the "
                                                      "single best category for this "
                                                      "request.",
                                      "criteria": CATEGORY_CRITERIA}}
            qid = "category"
        answer = laya_router.predict(text, questions)["answers"][qid]
        return answer["choice"], float(answer.get("confidence", 1.0))
    except Exception as exc:
        print(f"[Router] peek failed: {exc}")
        return None, 0.0

def categorize_with_laya(request: str, goal: str = None, history=None) -> str:
    """
    Routes to one of: browser / application / interaction / research / file_explorer.

    Fast path: Laya (non-autoregressive, single forward pass).
    Fallback:  qwen2.5:1.5b via Ollama if Laya's confidence < CONFIDENCE_THRESHOLD.

    Args:
        request: the sub-request for this step. Used as the goal if `goal` is None,
            and as the whole input when running on the stock Router.
        goal: the user's ORIGINAL request. With the fine-tuned checkpoint this is
            what belongs in GOAL:, not the current step — the model's job is to
            decide what comes next given the goal and what is already done, so
            passing the step would ask it a question it was not trained on.
        history: steps already executed, oldest first (the dicts in steps.json).

    `goal`/`history` are ignored on the stock Router, which was never trained on
    the state format. Both are keyword-optional so existing single-argument calls
    keep working.
    """
    if not laya_router:
        # No Laya — go straight to SLM
        print("[Brain] Laya unavailable → SLM fallback")
        return slm_categorize(request, CATEGORY_CRITERIA)

    if FINETUNED:
        # The checkpoint's own spec. Do not rebuild it from CATEGORY_CRITERIA:
        # the label ORDER is part of the trained model.
        questions = LAYA_QUESTIONS
        qid = "label"
        text = render_state(goal or request, history)
    else:
        questions = {
            "category": {
                "type": "choice",
                "instructions": (
                    "You are routing a user request to the correct system. "
                    "Choose the single best category for this request."
                ),
                "criteria": CATEGORY_CRITERIA
            }
        }
        qid = "category"
        text = request

    result = laya_router.predict(text, questions)
    answer = result["answers"][qid]
    choice = answer["choice"]
    confidence = answer.get("confidence", 1.0)

    print(f"[Laya] category='{choice}' confidence={confidence:.3f}")

    if confidence >= CONFIDENCE_THRESHOLD:
        return choice

    # Low confidence — hand off to SLM
    print(f"[Brain] Low confidence ({confidence:.3f} < {CONFIDENCE_THRESHOLD}) → SLM fallback")
    slm_choice = slm_categorize(request, CATEGORY_CRITERIA)
    print(f"[SLM] category='{slm_choice}'")
    return slm_choice


def select_tool_with_laya(request: str, category: str) -> str:
    """
    Selects the exact tool within a category.
    
    Fast path: Laya.
    Fallback:  qwen2.5:1.5b via Ollama if confidence < CONFIDENCE_THRESHOLD.
    """
    tools = TOOL_CRITERIA.get(category, {})
    if not tools:
        tools = get_category_tools(category)

    if not laya_router:
        print("[Brain] Laya unavailable → SLM fallback for tool selection")
        return slm_select_tool(request, category, tools)

    # The fine-tuned checkpoint has ONE head, fitted to the 5-way category question
    # in its questions.json. tool_train.csv exists but no run has trained a tool
    # head yet. Asking this checkpoint a tool question would still return a choice
    # -- it is a choice head over text -- but the answer would be off-distribution
    # and look exactly like a real one. Use the SLM until the head is trained.
    if FINETUNED:
        print("[Brain] tool head not fine-tuned → SLM for tool selection")
        return slm_select_tool(request, category, tools)

    questions = {
        "tool": {
            "type": "choice",
            "instructions": (
                f"Choose the single best tool from the '{category}' category to handle this request."
            ),
            "criteria": tools
        }
    }

    result = laya_router.predict(request, questions)
    answer = result["answers"]["tool"]
    choice = answer["choice"]
    confidence = answer.get("confidence", 1.0)

    print(f"[Laya] tool='{choice}' confidence={confidence:.3f}")

    if confidence >= CONFIDENCE_THRESHOLD:
        return choice

    print(f"[Brain] Low confidence ({confidence:.3f} < {CONFIDENCE_THRESHOLD}) → SLM fallback for tool")
    slm_choice = slm_select_tool(request, category, tools)
    print(f"[SLM] tool='{slm_choice}'")
    return slm_choice
