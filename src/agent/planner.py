"""
Planner.

Two strategies live here (selected by config.PLANNING_MODE):

  • autoregressive  — generate_next_action(): the policy model (LFM2.5 by default)
    is called EVERY step with the goal + the on-disk history of results, and it
    emits exactly ONE tool call. The screen/world state is re-observed (via the
    saved step results) before every call. This is the true closed loop.

  • full_plan       — generate_full_plan(): the legacy Hammer path that emits a
    batch of calls which plan_node then drains one-by-one. Kept for A/B compare.

Both leverage the model's native tool-calling; Ollama normalizes tool calls into
message.tool_calls. For models that only emit calls as text (e.g. Hammer), we
fall back to parsing the content.
"""
import ast
import json
import ollama

from src.agent import config
from src.tools.registry import get_slm_tool_schemas

# Legacy name kept for imports elsewhere; points at the full_plan model.
OLLAMA_MODEL = config.FULL_PLAN_MODEL
GOAL_COMPLETE_SIGNAL = "GOAL_COMPLETE"

# Explicit OpenAI-compatible tool definitions for ALL user-defined tools.
HAMMER_TOOLS = get_slm_tool_schemas()
_REGISTRY_TOOL_NAMES = {t["function"]["name"] for t in HAMMER_TOOLS}

AUTOREGRESSIVE_SYSTEM = (
    "You are an autonomous agent that controls a Windows computer by calling tools. "
    "You are given a GOAL and the HISTORY of steps already executed, each with its "
    "result and whether it succeeded or failed. "
    "Decide the SINGLE next action and call EXACTLY ONE tool for it. "
    "Do NOT explain, plan, or reason out loud — respond with ONLY the tool call. "
    "Keep tool arguments minimal and literal: use exactly what the GOAL says, do not "
    "invent or expand text. "
    "Work through the GOAL's sub-steps IN THE ORDER GIVEN. Choose the FIRST sub-step "
    "that does not already appear in HISTORY as SUCCESS — never skip ahead past a "
    "sub-step that has not been done yet. "
    "Never repeat a step that already succeeded. "
    "If the GOAL is a question, the results in HISTORY are your evidence: once HISTORY "
    "contains enough to answer it, call goal_complete immediately — do not re-run or "
    "double-check a step that succeeded. "
    "File and folder names on Windows are case-insensitive, so 'KUSH' and 'Kush' are "
    "the same name. "
    "The results in HISTORY are the source of truth — if the last step failed, "
    "recover by trying a different approach rather than repeating it. "
    "When the GOAL is already fully satisfied by the history, call goal_complete. "
    "IMPORTANT — 'inbox', 'email', 'mail' always means Gmail, not a local folder. "
    "Use get_unread_emails to read emails; never search the filesystem for them. "
    "IMPORTANT — research tools (research_topic, read_research, list_research) are ONLY "
    "for goals that explicitly ask to research, look up, or gather information on a topic. "
    "Do NOT call research tools for file organisation, GUI, or any task that does not "
    "mention researching something. "
    "For organising files in a folder, prefer organize_files over multiple create_folder "
    "+ move_file calls — it does everything in one step."
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared: map a model's function call -> a natural-language step + raw call
# ─────────────────────────────────────────────────────────────────────────────

def _map_to_step(f_name: str, f_args: dict) -> str:
    """Map a single function call to a natural language step string."""
    if f_name == "goal_complete":
        return GOAL_COMPLETE_SIGNAL
    elif f_name == "open_url":
        return f"open url {f_args.get('url', '')}"
    elif f_name == "search_browser":
        return f"search for {f_args.get('query', '')}"
    elif f_name in ("open_app", "open_application_gui", "open_application_cmd"):
        return f"open {f_args.get('app_name', '')}"
    elif f_name == "type_text":
        return f"type {f_args.get('text', '')}"
    elif f_name == "press_key":
        return f"press {f_args.get('key', '')}"
    elif f_name == "press_hotkey":
        return f"press hotkey {f_args.get('hotkey', '')}"
    elif f_name == "move_mouse":
        return f"move mouse to {f_args.get('x', 0)}, {f_args.get('y', 0)}"
    elif f_name == "click":
        return "click"
    elif f_name == "double_click":
        return "double click"
    elif f_name == "right_click":
        return "right click"
    elif f_name == "get_mouse_position":
        return "get mouse position"
    elif f_name == "take_screenshot":
        return "take screenshot"
    elif f_name == "get_unread_emails":
        return f"get {f_args.get('max_results', 5)} unread emails"
    elif f_name == "send_email":
        return f"send email to {f_args.get('to', '')}"
    elif f_name == "wait_for_new_email":
        return "wait for new email"
    elif f_name == "get_upcoming_events":
        return f"get {f_args.get('max_results', 10)} upcoming events"
    elif f_name == "create_event":
        return f"create event '{f_args.get('summary', '')}'"
    elif f_name == "search_files":
        return f"search for '{f_args.get('name', '')}' in {f_args.get('directory', '')}"
    elif f_name == "research_topic":
        return f"research {f_args.get('query', '')}"
    elif f_name == "read_research":
        return f"read stored research {f_args.get('research_id', '')}"
    elif f_name == "list_research":
        return "list stored research"
    elif f_name == "list_directory":
        return f"list directory {f_args.get('directory', '')}"
    # Any other tool that really exists in the registry (file move/copy/rename/etc.)
    # gets a generic description. Only names NOT in the registry (hallucinated calls)
    # fall through to the sentinel, which _to_action treats as unusable.
    if f_name in _REGISTRY_TOOL_NAMES:
        arg_text = ", ".join(f"{k}={v!r}" for k, v in (f_args or {}).items())
        return f"{f_name}({arg_text})"
    return GOAL_COMPLETE_SIGNAL


def _to_action(f_name: str, f_args: dict):
    """Build the action dict the graph consumes, or None for goal_complete."""
    desc = _map_to_step(f_name, f_args).strip()
    if not desc or desc == GOAL_COMPLETE_SIGNAL:
        return None
    return {"desc": desc, "tool_name": f_name, "tool_args": f_args or {}}


def _extract_tool_calls(msg) -> list:
    """
    Return a list of (name, args) from an Ollama message.
    Prefers structured tool_calls; falls back to parsing a JSON/pythonic blob in
    content for models that emit calls as text (Hammer, SmolLM3).
    """
    calls = []
    tool_calls = msg.get("tool_calls") if hasattr(msg, "get") else getattr(msg, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            func = call.get("function", {}) if hasattr(call, "get") else call.function
            name = func.get("name") if hasattr(func, "get") else func.name
            args = func.get("arguments", {}) if hasattr(func, "get") else func.arguments
            if name:
                calls.append((name, dict(args or {})))
        if calls:
            return calls

    content = (msg.get("content") if hasattr(msg, "get") else getattr(msg, "content", "")) or ""
    content = content.strip()

    # a) JSON list of {"function": {...}} or {"name":..., "arguments":...}
    if "[{" in content and "}]" in content:
        frag = content[content.find("[{"): content.rfind("}]") + 2]
        try:
            parsed = ast.literal_eval(frag)
            for item in parsed:
                f = item.get("function", item)
                if f.get("name"):
                    calls.append((f.get("name"), dict(f.get("arguments", {}) or {})))
            if calls:
                return calls
        except Exception:
            pass

    # b) single <tool_call>{...}</tool_call> (SmolLM3 xml_tools)
    if "<tool_call>" in content:
        frag = content.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        try:
            obj = json.loads(frag)
            if obj.get("name"):
                calls.append((obj["name"], dict(obj.get("arguments", {}) or {})))
        except Exception:
            pass

    return calls


# ─────────────────────────────────────────────────────────────────────────────
# Autoregressive: ONE action per call, re-observing history each time
# ─────────────────────────────────────────────────────────────────────────────

def _format_history_for_policy(run_folder: str) -> str:
    from src.agent.memory.storage import get_recent_steps
    recent = get_recent_steps(run_folder, n=config.HISTORY_WINDOW) if run_folder else []
    if not recent:
        return "(no steps executed yet)"
    lines = []
    cap = config.HISTORY_RESULT_CHARS
    for s in recent:
        status = "SUCCESS" if s.get("verified") else "FAILED"
        result = str(s["result"])
        if len(result) > cap:
            result = result[:cap] + f"... [truncated, {len(result) - cap} more chars]"
        lines.append(
            f"Step {s['step_num']}: {s['step']}\n  status: {status}\n  result: {result}"
        )
    return "\n".join(lines)


def _pick_category_laya(goal: str, run_folder: str):
    """
    Layer 1 of hierarchical tool selection: use Laya (fast, single forward pass)
    to pick the category of the NEXT action. Returns a category name, or None to
    signal 'send all tools' (Laya unavailable or not confident enough).
    """
    try:
        from src.agent.router.brain import (laya_router, CATEGORY_CRITERIA,
                                            router_is_finetuned, peek_category)
    except Exception:
        return None
    if not laya_router:
        return None

    # This asks exactly what the fine-tuned checkpoint was trained on: given the
    # goal and what is already done, which category comes next. So when that
    # checkpoint is loaded, ask it in the format it was trained on -- the
    # GOAL:/DONE:/NEXT: text from render_state, bare label names, question id
    # "label" -- via peek_category.
    #
    # The prose-criteria branch below is for the stock Router only. Running it
    # against the fine-tuned head would be exactly the silent mismatch the rest
    # of this wiring was fixed to avoid: it would still return a category, and
    # it would look just like a real answer.
    if router_is_finetuned():
        try:
            from src.agent.memory.storage import get_all_steps
            steps = get_all_steps(run_folder) if run_folder else []
        except Exception:
            steps = []
        choice, conf = peek_category(goal, steps)
        if choice is None:
            return None
        print(f"[ToolRouter/Laya-ft] next-category='{choice}' confidence={conf:.2f}")
        if conf >= config.TOOL_ROUTING_CONFIDENCE:
            return choice
        print("[ToolRouter] low confidence -> sending ALL tools")
        return None

    history = _format_history_for_policy(run_folder)
    text = (f"Goal: {goal}\nProgress so far:\n{history}\n"
            f"What type of action should be performed NEXT to advance the goal?")
    criteria = dict(CATEGORY_CRITERIA)
    criteria.setdefault(
        "file_explorer",
        "Managing local files/folders: search, move, copy, rename, list, delete files, create folders.",
    )
    questions = {"category": {
        "type": "choice",
        "instructions": "Choose the category of the single NEXT action needed to progress the goal.",
        "criteria": criteria,
    }}
    try:
        res = laya_router.predict(text, questions)
        ans = res["answers"]["category"]
        choice, conf = ans["choice"], ans.get("confidence", 1.0)
        print(f"[ToolRouter/Laya] next-category='{choice}' confidence={conf:.2f}")
        if conf >= config.TOOL_ROUTING_CONFIDENCE:
            return choice
        print("[ToolRouter] low confidence -> sending ALL tools")
    except Exception as e:
        print(f"[ToolRouter] Laya error ({e}) -> sending ALL tools")
    return None


def _select_tools_for_step(goal: str, run_folder: str) -> list:
    """Build the tool list for this step: 'core' (lean fixed set), 'flat' (all), or
    'hierarchical' (Laya-routed, not recommended)."""
    mode = config.TOOL_SELECTION
    if mode == "flat":
        return HAMMER_TOOLS
    if mode == "core":
        from src.tools.registry import get_tool_schemas_by_names
        tools = get_tool_schemas_by_names(config.POLICY_CORE_TOOLS)
        return tools or HAMMER_TOOLS
    # hierarchical
    category = _pick_category_laya(goal, run_folder)
    if not category:
        return HAMMER_TOOLS
    from src.tools.registry import get_tool_schemas_for_categories
    tools = get_tool_schemas_for_categories([category])
    if not tools or len(tools) <= 1:   # only goal_complete -> unusable, fall back
        return HAMMER_TOOLS
    print(f"[ToolRouter] category='{category}' -> {len(tools)}/{len(HAMMER_TOOLS)} tools sent")
    return tools


def build_policy_messages(goal: str, history: str, note: str = "") -> list:
    """The exact chat messages sent to the policy. Kept in one place so tests/probes
    exercise the production prompt instead of a hand-copied one. `note` is an optional
    extra instruction appended after the question (used to correct a redundant call)."""
    content = (f"GOAL: {goal}\n\nHISTORY:\n{history}\n\n"
               "What is the single next tool call? "
               "(If the GOAL is already satisfied, call goal_complete.)")
    if note:
        content += f"\n\nNOTE: {note}"
    return [
        {"role": "system", "content": AUTOREGRESSIVE_SYSTEM},
        {"role": "user", "content": content},
    ]


# Calls that only READ state. Re-running one with the same arguments, when nothing has
# changed since, cannot return anything new.
_READ_ONLY_TOOLS = {"search_files", "list_directory", "get_all_file_names", "get_file_metadata",
                    "research_topic", "read_research", "list_research"}


def _call_key(tool: str, args: dict) -> tuple:
    """Comparable identity of a call. Windows paths are case-insensitive and a trailing
    slash is insignificant, so normalise string values before comparing."""
    norm = tuple(sorted(
        (k, v.strip().rstrip("\\/").lower() if isinstance(v, str) else v)
        for k, v in (args or {}).items()
    ))
    return tool, norm


def _is_redundant_read(action: dict, run_folder: str) -> bool:
    """True if `action` is a read-only call identical to one that already SUCCEEDED, with
    no state-changing step since (so re-running could not return anything new)."""
    if not run_folder or action["tool_name"] not in _READ_ONLY_TOOLS:
        return False
    from src.agent.memory.storage import get_all_steps
    key = _call_key(action["tool_name"], action["tool_args"])
    for step in reversed(get_all_steps(run_folder)):
        if step.get("tool") not in _READ_ONLY_TOOLS:
            return False          # something may have changed since: a repeat is legitimate
        if step.get("verified") and _call_key(step["tool"], step.get("args")) == key:
            return True
    return False


# generate_next_action status codes
STATUS_ACTION = "action"      # got a concrete next action
STATUS_COMPLETE = "complete"  # model EXPLICITLY called goal_complete
STATUS_STUCK = "stuck"        # could not get a usable call, even after escalation


def _ask_policy(model, messages, tools, num_predict):
    """
    One policy call. Returns (calls, done_reason) where calls is a list of
    (name, args). done_reason == "length" means the model was cut off mid-reasoning.
    """
    try:
        response = ollama.chat(
            model=model,
            messages=messages,
            tools=tools,
            keep_alive=config.KEEP_ALIVE,
            options={"temperature": config.POLICY_TEMPERATURE, "num_predict": num_predict},
        )
    except Exception as e:
        print(f"[Policy] Error calling Ollama ({model}): {e}")
        return [], None
    msg = response.get("message", {}) if hasattr(response, "get") else response.message
    done_reason = getattr(response, "done_reason", None)
    return _extract_tool_calls(msg), done_reason


def generate_next_action(goal: str, run_folder: str = "", model: str = None):
    """
    Ask the policy model for the SINGLE next action given goal + history.

    Returns (status, action):
      (STATUS_ACTION,   {desc, tool_name, tool_args})
      (STATUS_COMPLETE, None)  -- model explicitly called goal_complete
      (STATUS_STUCK,    None)  -- no usable call even after escalation

    IMPORTANT: "no tool call" is NOT treated as success. It usually means the
    needed tool wasn't in the sent subset, or reasoning was truncated — so we
    escalate (full tool set, then a larger token budget) before giving up.
    """
    model = model or config.POLICY_MODEL

    # ── Fast path: skip the generative planner when Laya can answer safely ──
    # Planning is 83% of wall clock, and the cost is a FIXED floor per call
    # (~9 s prompt + ~8 s decode) rather than anything proportional to the
    # input -- six separate attempts to shrink the prompt all failed because of
    # that. So not making the call is the whole of the remaining speed story.
    #
    # A Laya tool head plus deterministic argument extraction produces the
    # action in a MEASURED 1.40 s warm against the planner's measured 28.85 s,
    # i.e. 20.6x on the steps it covers. (An earlier note here said ~0.4 s and
    # ~70x; that 0.4 s was never measured and ignored gate 3's second encoder
    # pass. See RESULTS.md, "Correcting the 0.4 s figure".) It returns None unless four gates agree (blast radius,
    # confidence, argument extraction, category cross-check), so the planner
    # still handles the rest.
    #
    # It is NOT a lossy shortcut: on 70 identical GOAL/DONE states the head
    # scored 0.957 and this planner 0.543 (discordant 30 vs 1, p = 0.0000),
    # so the covered steps get faster AND more accurate. The head does have
    # home advantage on labelling convention -- see research/RESULTS.md.
    # See src/agent/router/fast_path.py.
    try:
        from src.agent.router import fast_path
        from src.agent.memory.storage import get_all_steps
        steps = get_all_steps(run_folder) if run_folder else []
        quick = fast_path.next_action(goal, steps)
        if quick is not None:
            return STATUS_ACTION, quick
    except Exception as exc:
        print(f"[FastPath] unavailable ({exc}) -> planner")

    history = _format_history_for_policy(run_folder)
    messages = build_policy_messages(goal, history)
    nudged = False   # have we already told the model its last proposal was redundant?

    # Escalation ladder: selected subset -> all tools -> all tools + bigger budget.
    attempts = []
    selected = _select_tools_for_step(goal, run_folder)
    attempts.append((selected, config.NUM_PREDICT, f"{len(selected)} selected tools"))
    if len(selected) != len(HAMMER_TOOLS):
        attempts.append((HAMMER_TOOLS, config.NUM_PREDICT, f"ALL {len(HAMMER_TOOLS)} tools"))
    attempts.append((HAMMER_TOOLS, config.NUM_PREDICT_RETRY,
                     f"ALL tools + {config.NUM_PREDICT_RETRY} tokens"))

    i = 0
    while i < len(attempts):
        tools, num_predict, label = attempts[i]
        calls, done_reason = _ask_policy(model, messages, tools, num_predict)
        if not calls:
            # Truncated mid-reasoning? Don't waste a retry at the same budget —
            # jump straight to the largest-budget attempt.
            if done_reason == "length" and num_predict < config.NUM_PREDICT_RETRY:
                print(f"[Policy] Reasoning truncated at {num_predict} tokens "
                      f"-> retrying with {config.NUM_PREDICT_RETRY}")
                i = len(attempts) - 1
                continue
            print(f"[Policy] No usable tool call using {label} -> escalating…")
            i += 1
            continue

        # TRUE autoregression: execute exactly ONE action. Ignore any extras.
        name, args = calls[0]
        if len(calls) > 1:
            print(f"[Policy] Model emitted {len(calls)} calls; keeping only the first ('{name}').")

        if name == "goal_complete":
            print("[Policy] Model signaled goal_complete.")
            return STATUS_COMPLETE, None

        action = _to_action(name, args)
        if action is None:
            print(f"[Policy] Unmappable call '{name}' -> escalating…")
            i += 1
            continue

        # A read-only call that already succeeded can't tell us anything new. Rather than
        # run it again (a drive-wide search costs minutes), tell the model once. If it
        # still insists, the information it needs is already gathered, so stop.
        if _is_redundant_read(action, run_folder):
            if not nudged:
                nudged = True
                print(f"[Policy] '{action['desc']}' already succeeded and its result is in "
                      f"HISTORY -> asking the model to finish or choose a different step.")
                messages = build_policy_messages(goal, history, note=(
                    f"you proposed '{action['desc']}', but that exact call already "
                    f"succeeded and its result is in HISTORY above. Do not repeat it. "
                    f"If HISTORY already answers the GOAL, call goal_complete; otherwise "
                    f"choose a DIFFERENT step that has not been done yet."))
                # One bounded retry (selected tools, big budget) instead of re-climbing
                # the whole escalation ladder: a model that keeps re-checking a finished
                # read would otherwise burn several minutes deliberating.
                attempts = [(selected, config.NUM_PREDICT_RETRY, "redundancy retry")]
                i = 0
                continue
            print("[Policy] Model repeated a read-only call whose result it already has; "
                  "stopping with the information gathered.")
            return STATUS_COMPLETE, None

        print(f"[Policy] Next action: {name}({args}) -> \"{action['desc']}\"")
        return STATUS_ACTION, action

    if nudged:
        # The model DID propose a valid action (a read it already had), so the tool exists
        # and the data is gathered; it just can't name a new step. That is not the
        # "missing tool" failure below - stop with what we have.
        print("[Policy] The model could not name a new step after a redundant read-only "
              "proposal; stopping with the information already gathered.")
        return STATUS_COMPLETE, None

    print("[Policy] STUCK: no usable tool call after escalation. "
          "The task is NOT complete — check that the needed tool is in the registry.")
    return STATUS_STUCK, None


# ─────────────────────────────────────────────────────────────────────────────
# Legacy full_plan path (Hammer batch). Kept for A/B comparison.
# ─────────────────────────────────────────────────────────────────────────────

def generate_full_plan(goal: str, run_folder: str = "") -> list:
    """Ask the full_plan model for a batch of function calls. Returns a list of dicts."""
    messages = [
        {"role": "system", "content": "You are a helpful robotic assistant that solves goals by calling tools."}
    ]

    if run_folder:
        from src.agent.memory.storage import get_recent_steps
        recent_steps = get_recent_steps(run_folder, n=10)
        if recent_steps:
            history_lines = []
            for s in recent_steps:
                status = "SUCCESS" if s.get("verified") else "FAILED"
                history_lines.append(f"Step {s['step_num']}: {s['step']}\nStatus: {status}\nResult: {s['result']}")
            history_text = "\n\n".join(history_lines)
            messages.append({
                "role": "user",
                "content": f"Goal: {goal}\n\nYou have already executed the following steps:\n{history_text}\n\nCRITICAL INSTRUCTION: Do NOT repeat the steps you have already executed! Based on the results above, output only the NEXT new step(s) required to complete the goal."
            })
            return _call_ollama(messages)

    messages.append({"role": "user", "content": f"Please complete this goal: {goal}"})
    return _call_ollama(messages)


def _call_ollama(messages):
    """Call the full_plan model and parse all calls into a list of action dicts."""
    try:
        response = ollama.chat(
            model=config.FULL_PLAN_MODEL,
            messages=messages,
            tools=HAMMER_TOOLS,
            options={"temperature": 0.0, "num_predict": 1024},
        )
    except Exception as e:
        print(f"[Planner] Error calling Ollama: {e}")
        return []

    msg = response.get("message", {}) if hasattr(response, "get") else response.message
    generated_actions = []
    for name, args in _extract_tool_calls(msg):
        act = _to_action(name, args)
        if act:
            generated_actions.append(act)

    if not generated_actions:
        print("[Planner] Could not find any valid function calls in the model's output.")
    return generated_actions
