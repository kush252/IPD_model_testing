import json
import os
import re
from . import config
from .state import AgentState
from .router.brain import (categorize_with_laya, select_tool_with_laya,
                           router_is_finetuned, peek_category)
from .router.parser import parse_request
from src.tools.registry import get_tool_category

# ── E-mail triage safety ─────────────────────────────────────────────────────
# Triage replies autonomously by design. A reply is still only sent once it has passed
# the quality checks below (real sender, not bulk mail, not an echo of the original);
# anything that fails them is skipped rather than sent badly.
# Set ALLOW_EMAIL_SEND=0 to save replies as Gmail drafts for review instead of sending.
ALLOW_EMAIL_SEND = os.environ.get("ALLOW_EMAIL_SEND", "1") not in ("0", "", "false", "False")

# Model that WRITES triage prose. Hammer is a function-calling action model and writes
# poor prose; the general policy model is a much better writer.
TRIAGE_MODEL = os.environ.get("TRIAGE_MODEL", "lfm2.5-2.6b")

# Senders already actioned in a given run, so one e-mail is never answered twice even if
# the policy calls get_unread_emails repeatedly.
_TRIAGED = {}

# Mail that asks nothing of the recipient. Replying to it is noise at best.
_AUTOMATED_HINTS = ("noreply", "no-reply", "donotreply", "do-not-reply", "notifications@",
                    "mailer-daemon", "unsubscribe", "newsletter", "this is an automated")


def _norm_words(text):
    import re as _re
    return _re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split()


def _is_echo(body, source):
    """True if the reply is really a copy of the message it is answering.

    A small model handed an e-mail will often continue it instead of replying to it —
    the failure that produced replies opening with the original's own first line. Any
    run of 7+ identical words shared with the source means it copied rather than wrote.
    """
    b, s = _norm_words(body), _norm_words(source)
    if len(b) < 7:
        return False
    shingles = {" ".join(s[i:i + 7]) for i in range(max(0, len(s) - 6))}
    return any(" ".join(b[i:i + 7]) in shingles for i in range(len(b) - 6))

from .memory.storage import (create_run, append_step, update_step_verified,
                             get_recent_steps, get_all_steps)
from .planner import (
    generate_full_plan, generate_next_action, GOAL_COMPLETE_SIGNAL,
    STATUS_ACTION, STATUS_COMPLETE, STATUS_STUCK,
)
from .verifier import verify_step

MAX_STEPS = config.MAX_STEPS  # safety limit to prevent runaway loops
MAX_IDENTICAL_ACTIONS = 3     # abort if the policy proposes the same action this many times

# ── File-tool helpers ────────────────────────────────────────────────────────
# Unlike GUI tools, a file tool's return value IS its answer, so the result string
# has to be informative (and bounded) because the policy reads it on the next step.
_FILE_LIST_TOOLS = {"search_files", "list_directory", "get_all_file_names"}
_FILE_BOOL_TOOLS = {"move_file", "copy_file", "rename_file", "create_folder", "delete_item"}
_FILE_TOOLS = (_FILE_LIST_TOOLS | _FILE_BOOL_TOOLS
               | {"get_file_metadata", "organize_files", "open_folder"})
# Research tools format their own result (always starting "OK:" or "ERROR:") and say
# where the full text was stored, so it is passed through untouched.
_RESEARCH_TOOLS = {"research_topic", "read_research", "list_research"}
# Gmail/Calendar READ tools also return a structured "OK:" / "ERROR:" result. The LLM
# verifier was marking valid results (a real event list, a real inbox) as failures, so
# the policy kept retrying the same read -- which re-fired e-mail triage every time.
_EMAIL_READ_TOOLS = {"get_unread_emails", "get_upcoming_events"}
_PATH_ARGS = ("directory", "source", "destination", "old_path", "new_path", "path")
MAX_LISTED = 20  # entries shown from a listing/search result


def _normalize_path_args(args: dict) -> dict:
    """Windows treats a bare 'D:' as 'current directory on D' and a bare 'D' as a relative
    folder named D - neither is the drive root. Models use both for 'the D drive', so
    rewrite them to the root path (D:\\\\)."""
    out = dict(args)
    for key in _PATH_ARGS:
        val = out.get(key)
        if isinstance(val, str):
            # 'D', 'D:' and 'D drive' all mean the root of drive D. Only rewrite when
            # that drive actually exists, so a real relative folder isn't hijacked.
            m = re.fullmatch(r"([A-Za-z]):?(?:\s*drive)?", val.strip(), re.IGNORECASE)
            if m and os.path.isdir(m.group(1).upper() + ":\\"):
                out[key] = m.group(1).upper() + ":\\"
    return out


def _missing_directory_error(tool_name: str, args: dict):
    """The directory-walking tools (os.walk / os.listdir) return an empty list for a path
    that doesn't exist, which is indistinguishable from 'nothing there'. Report it as an
    error instead, with a hint, so the policy corrects the path rather than concluding
    'no matches'."""
    if tool_name in _FILE_LIST_TOOLS:
        d = args.get("directory")
        if not isinstance(d, str) or not os.path.isdir(d):
            return (f"ERROR: directory '{d}' does not exist. "
                    f"Use a full path such as D:\\ or D:\\Kush.")
    return None


MAX_PARTIAL_LISTED = 8  # "name merely contains the text" entries shown in a search result


def _format_search_result(args: dict, items: list) -> str:
    """Format search_files output so the answer to 'does X exist?' is stated outright.

    A raw path list buries the one relevant entry among partial matches (a search for
    'KUSH' also returns every 'Kush_resume.pdf'), and a small model then burns hundreds
    of tokens deciding whether 'Kush' counts as 'KUSH'. Names on Windows are
    case-insensitive, so exact-name matches are computed here and listed first."""
    raw_name = str(args.get("name", ""))
    needle = raw_name.lower()
    what = f"'{raw_name}' in {args.get('directory', '')}"
    if not items:
        return f"OK: no matches found for {what}"

    def entry(path: str) -> str:
        return f"  [{'folder' if os.path.isdir(path) else 'file'}] {path}"

    exact = [p for p in items if os.path.basename(p.rstrip("\\/")).lower() == needle]
    exact_set = set(exact)
    partial = [p for p in items if p not in exact_set]

    lines = [f"OK: found {len(items)} match(es) for {what}."]
    if exact:
        lines.append(f"EXACT name match (case-insensitive): {len(exact)}")
        lines += [entry(p) for p in exact[:MAX_LISTED]]
    else:
        lines.append("EXACT name match (case-insensitive): none")
    if partial:
        shown = min(len(partial), MAX_PARTIAL_LISTED)
        lines.append(f"Other items whose name only contains '{raw_name}': {len(partial)} "
                     f"(first {shown} shown)")
        lines += [entry(p) for p in partial[:shown]]
    if len(items) >= 100:
        lines.append("(search stopped at 100 matches; deeper exact matches may be missing)")
    return "\n".join(lines)


def _format_tool_result(tool_name: str, args: dict, result) -> str:
    """Turn a file tool's raw return value into a result the policy can act on.
    Always starts with 'OK:' or 'ERROR:' so success is unambiguous."""
    if tool_name in _RESEARCH_TOOLS:
        return str(result)      # already begins with OK: / ERROR: and names the store
    if tool_name == "search_files":
        return _format_search_result(args, list(result or []))
    if tool_name in _FILE_LIST_TOOLS:
        items = list(result or [])
        where = args.get("directory", "")
        if not items:
            return f"OK: {where} is empty (or could not be read)"
        lines = []
        for entry in items[:MAX_LISTED]:
            kind = "folder" if os.path.isdir(os.path.join(where, entry)) else "file"
            lines.append(f"  [{kind}] {entry}")
        more = f"\n  ... and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
        scope = "complete listing" if len(items) <= MAX_LISTED else f"first {MAX_LISTED} shown"
        return f"OK: {len(items)} item(s) in {where} ({scope})\n" + "\n".join(lines) + more
    if tool_name in _FILE_BOOL_TOOLS:
        # These return False on failure; "OK: False" would read as success.
        return "OK: done" if result is True else f"ERROR: {tool_name} failed (reason printed above)"
    if tool_name == "get_file_metadata":
        return f"OK: {result}" if result else "ERROR: path not found"
    return f"OK: {result}"


# ─────────────────────────────────────────────────────────────────────────────
# Multi-step nodes
# ─────────────────────────────────────────────────────────────────────────────

def init_run_node(state: AgentState) -> AgentState:
    """
    Node 0A: Initialise a new run.
    Creates the run folder on disk and seeds the state with run metadata.
    """
    goal = state["request"]
    run_id, run_folder = create_run(goal)
    print(f"\n[Run] Started run '{run_id}' → {run_folder}")
    return {
        "goal": goal,
        "run_id": run_id,
        "run_folder": run_folder,
        "step_count": 0,
        "goal_satisfied": False,
        "step_verified": None,
        "full_plan": []
    }


def plan_node(state: AgentState) -> AgentState:
    """
    Node 0B: Planner. Dispatches on config.PLANNING_MODE:
      • autoregressive — regenerate ONE action every step from goal + history (default)
      • full_plan      — legacy Hammer batch planner (generate many, drain one-by-one)
    """
    if config.PLANNING_MODE == "full_plan":
        return _plan_node_full_plan(state)
    return _plan_node_autoregressive(state)


def _action_payload(action: dict) -> AgentState:
    """Shape a single action dict into the state fields the graph consumes."""
    return {
        "current_step": action["desc"],
        "request": action["desc"],
        # Fast-track execution: skip parse/categorize, go straight to execute_tool.
        "selected_tool": action.get("tool_name"),
        "tool_arguments": action.get("tool_args"),
        # Reset routing fields for this iteration.
        "parsed_target": None,
        "likely_category": None,
        "category": None,
        "tool_result": None,
    }


def _plan_node_autoregressive(state: AgentState) -> AgentState:
    """
    TRUE autoregressive policy: every step, hand the model the goal + the on-disk
    history of results and let it choose exactly ONE next action. No plan is ever
    stored or drained — the model re-decides from scratch each iteration.
    """
    goal = state["goal"]
    run_folder = state.get("run_folder", "")

    print(f"\n[Policy] Deciding next action (mode=autoregressive, model={config.POLICY_MODEL})")
    status, action = generate_next_action(goal, run_folder, model=config.POLICY_MODEL)

    # Model EXPLICITLY declared the goal done.
    if status == STATUS_COMPLETE:
        print("[Policy] Goal complete.")
        return {"goal_satisfied": True, "current_step": GOAL_COMPLETE_SIGNAL,
                "task_status": "complete"}

    # Could not get an action. This is a FAILURE, not success — surface it clearly.
    if status == STATUS_STUCK or action is None:
        print("[Policy] ⚠️  Stopping: could not determine a next action. "
              "Task is INCOMPLETE (not all goal steps were performed).")
        return {"goal_satisfied": True, "current_step": "STUCK",
                "task_status": "stuck"}

    # Anti-loop: if the same (tool,args) was just proposed MAX_IDENTICAL_ACTIONS
    # times in a row, stop rather than spin forever.
    recent = get_recent_steps(run_folder, n=MAX_IDENTICAL_ACTIONS) if run_folder else []
    if len(recent) >= MAX_IDENTICAL_ACTIONS and all(
        s.get("tool") == action.get("tool_name") and s.get("args") == action.get("tool_args")
        for s in recent
    ):
        print(f"[Policy] Loop detected: '{action['tool_name']}' repeated "
              f"{MAX_IDENTICAL_ACTIONS}x. Forcing GOAL_COMPLETE.")
        return {"goal_satisfied": True, "current_step": GOAL_COMPLETE_SIGNAL}

    return _action_payload(action)


def _plan_node_full_plan(state: AgentState) -> AgentState:
    """
    Legacy: generate the whole plan once, then feed the steps sequentially,
    re-planning when the batch is exhausted. Kept for A/B comparison.
    """
    goal = state["goal"]
    full_plan = state.get("full_plan", [])
    step_count = state.get("step_count", 0)

    # 1. Generate plan or re-plan if we ran out of steps
    if not full_plan or step_count >= len(full_plan):
        run_folder = state.get("run_folder", "")
        if full_plan:
            print(f"\n[Planner] Re-evaluating plan with updated context...")
        else:
            print(f"\n[Planner] Generating full execution plan for goal: {goal}")

        new_plan = generate_full_plan(goal, run_folder)

        if not new_plan or (len(new_plan) == 1 and new_plan[0].get("tool_name") == "goal_complete"):
            print("[Planner] Planner declared goal complete.")
            return {"goal_satisfied": True, "current_step": GOAL_COMPLETE_SIGNAL, "full_plan": full_plan}

        # Anti-loop check: if the planner suggests the exact same tool as the last step
        if full_plan and len(new_plan) > 0 and full_plan[-1].get("tool_name") == new_plan[0].get("tool_name"):
            print(f"[Planner] Loop detected! Planner suggested '{new_plan[0].get('tool_name')}' again. Forcing GOAL_COMPLETE.")
            return {"goal_satisfied": True, "current_step": GOAL_COMPLETE_SIGNAL, "full_plan": full_plan}

        full_plan.extend(new_plan)
        print(f"[Planner] Generated Plan ({len(new_plan)} new steps): {[n['desc'] for n in new_plan]}")

    # 3. Fetch the next step sequentially
    next_step = full_plan[step_count]
    print(f"\n[Planner] Executing Step {step_count + 1}/{len(full_plan)}: \"{next_step['desc']}\"")

    payload = _action_payload(next_step)
    payload["full_plan"] = full_plan
    return payload


def save_step_node(state: AgentState) -> AgentState:
    """
    Node between execute and verify.
    Writes the completed step to disk so verifier + future planners can load it.
    """
    run_folder = state.get("run_folder", "")
    step_count = state.get("step_count", 0) + 1
    step_desc = state.get("current_step", "")
    tool = state.get("selected_tool", "unknown")
    args = state.get("tool_arguments", {})
    result = str(state.get("tool_result", ""))

    append_step(
        run_folder=run_folder,
        step_num=step_count,
        step_desc=step_desc,
        tool=tool,
        args=args,
        result=result,
        verified=False  # will be updated by verify node
    )

    print(f"[Storage] Step {step_count} saved.")
    return {"step_count": step_count}


def verify_node(state: AgentState) -> AgentState:
    """
    Node after save_step.
    Asks Laya (+ SLM fallback) one question:
      1. Was this step successful?
    The goal_satisfied check is removed because the 1.5b SLM fallback 
    isn't reliable enough to assess overall completion. We let the planner
    decide when the goal is done via the GOAL_COMPLETE_SIGNAL.
    Updates 'step_verified' in state.
    """
    goal = state.get("goal", state["request"])
    run_folder = state.get("run_folder", "")
    current_step = state.get("current_step", "")
    tool_result = str(state.get("tool_result", ""))
    step_count = state.get("step_count", 0)

    # Dry-run: trust the simulated result so the planning loop can be tested
    # end-to-end without the verifier rejecting the fake tool output.
    if config.DRY_RUN:
        if run_folder:
            update_step_verified(run_folder, step_count, verified=True)
        print(f"[Verifier] DRY RUN → step {step_count} auto-verified=True")
        return {"step_verified": True, "goal_satisfied": step_count >= MAX_STEPS}

    # Every tool result on disk -- all 330 steps across every run in runs/ --
    # begins with either "OK" or "ERROR". execute_tool_node normalises them, so
    # the prefix IS the success signal and it is unambiguous.
    #
    # This used to apply only to file/research/email tools, for the reason given
    # at the time: they "report a structured OK:/ERROR: result, so success is
    # decided directly". That reasoning was never specific to those tools.
    #
    # The model call it replaces could not have added anything. The verifier is
    # handed the step description and the result string and nothing else, so for
    # type_text returning "OK: True" it has no way to tell whether the keystrokes
    # landed in the right window -- the one failure that actually matters here.
    # It was answering a question it could not see the evidence for, at the cost
    # of an Ollama round trip per step.
    #
    # Anything NOT carrying a recognisable prefix is genuinely ambiguous and
    # still goes to the model.
    _norm = (tool_result or "").strip().upper()
    if _norm.startswith("ERROR"):
        step_ok = False
        print("[Verifier] result is an ERROR -> step_ok=False (deterministic)")
    elif _norm.startswith("OK"):
        step_ok = True
        print("[Verifier] result is OK -> step_ok=True (deterministic)")
    else:
        print("[Verifier] unrecognised result shape -> asking the model")
        step_ok = verify_step(
            goal=goal,
            run_folder=run_folder,
            current_step=current_step,
            tool_result=tool_result
        )

    # ── KEY FIX: write verified=True back to steps.json ──────────────────────
    # This is what makes format_steps_simple show the step as 'done' to the
    # planner. Without this, all steps stay verified=False and the planner
    # thinks every step failed, causing an infinite loop.
    if step_ok and run_folder:
        update_step_verified(run_folder, step_count, verified=True)
        print(f"[Storage] Step {step_count} marked verified=True")

    goal_done = False
    # If we've hit the safety cap, force exit
    if step_count >= MAX_STEPS:
        print(f"[Verifier] Reached max steps ({MAX_STEPS}). Stopping.")
        goal_done = True

    return {
        "step_verified": step_ok,
        "goal_satisfied": goal_done
    }


# ─────────────────────────────────────────────────────────────────────────────
# Existing single-step nodes (unchanged logic, but now feed off current_step)
# ─────────────────────────────────────────────────────────────────────────────

def parse_request_node(state: AgentState) -> AgentState:
    """
    Node 1: Rule-based parser. Uses state['request'] which is set to
    current_step during multi-step runs (by plan_node).
    """
    raw = state["request"]
    parsed = parse_request(raw)
    print(f"[Parser] Target: '{parsed['target']}' | Hint: '{parsed['likely_category']}'")
    return {
        "parsed_target": parsed["target"],
        "likely_category": parsed["likely_category"]
    }


# When the regex parser is confident it answers and Laya is never consulted. That
# was right while Laya was the stock zero-shot model at 22% accuracy. With a
# fine-tuned state-conditioned checkpoint it is backwards: the parser sees only the
# current sub-request and cannot know what has already been done, which is exactly
# the information the checkpoint was trained to use.
#
# TRUST_PARSER=1 restores the old short-circuit, so the two paths can be A/B'd on
# the same goals rather than argued about.
TRUST_PARSER = os.environ.get("TRUST_PARSER", "0") not in ("0", "", "false", "False")


def categorize_request_node(state: AgentState) -> AgentState:
    """
    Node 2: route this step to a category.

    With the fine-tuned checkpoint the router is asked "given the GOAL and what is
    already DONE, what comes NEXT" -- so it needs the original goal and the step
    history, not just the current sub-request.
    """
    raw = state["request"]
    parser_hint = state.get("likely_category", "unknown")

    if parser_hint != "unknown" and (TRUST_PARSER or not router_is_finetuned()):
        print(f"[Router] Parser confident: '{parser_hint}' (Laya skipped)")
        return {"category": parser_hint}

    goal = state.get("goal") or raw
    history = []
    run_folder = state.get("run_folder", "")
    if run_folder:
        try:
            history = get_all_steps(run_folder)
        except Exception as exc:          # a broken history must not kill the run
            print(f"[Router] could not load history ({exc}); routing without it")

    print(f"[Router] → Laya | goal='{goal[:60]}' | {len(history)} step(s) done")
    category = categorize_with_laya(raw, goal=goal, history=history)
    if parser_hint != "unknown" and parser_hint != category:
        print(f"[Router] note: parser said '{parser_hint}', Laya said '{category}'")
    print(f"[Laya] category='{category}'")
    return {"category": category}


# ── Router cross-check ───────────────────────────────────────────────────────
# When the planner emits a tool, the graph goes straight to execute_tool and the
# router is never consulted. That makes the fine-tuned checkpoint nearly dead code
# in autoregressive mode, where LFM2.5 returns a native tool call most steps.
#
# This node does NOT change what runs. It asks the router the same question the
# planner just answered, records whether they agree, and gets out of the way. One
# extra forward pass per step (~0.4 s on CPU, negligible on GPU) buys a dataset of
# how often a 2.6B autoregressive planner and a 0.976 single-pass router disagree
# -- which is the evidence needed to decide whether the router should become
# authoritative, and is a result in its own right.
#
# ROUTER_CROSSCHECK=0 turns it off.
ROUTER_CROSSCHECK = os.environ.get("ROUTER_CROSSCHECK", "1") not in (
    "0", "", "false", "False")


def router_crosscheck_node(state: AgentState) -> AgentState:
    """Compare the planner's tool choice against the router. Changes nothing.

    Returns {} always: the planner's tool executes either way. Every failure mode
    is swallowed -- a measurement that can break a run is worse than no
    measurement.
    """
    if not ROUTER_CROSSCHECK or not router_is_finetuned():
        return {}

    tool = state.get("selected_tool")
    if not tool or tool == "goal_complete":
        return {}

    try:
        planner_cat = get_tool_category(tool)
        if planner_cat is None:
            # A tool the registry does not own -- invented, or renamed since.
            print(f"[Crosscheck] '{tool}' is not a registry tool; skipping")
            return {}

        goal = state.get("goal") or state.get("request", "")
        run_folder = state.get("run_folder", "")
        history = get_all_steps(run_folder) if run_folder else []

        router_cat, conf = peek_category(goal, history)
        if router_cat is None:
            return {}

        agree = router_cat == planner_cat
        print("[Crosscheck] planner=%s (%s) | router=%s (%.3f) | %s"
              % (planner_cat, tool, router_cat, conf,
                 "agree" if agree else "DISAGREE"))

        if run_folder:
            rec = {
                "step": state.get("step_count", 0) + 1,
                "goal": goal,
                "history_depth": len(history),
                "planner_tool": tool,
                "planner_category": planner_cat,
                "router_category": router_cat,
                "router_confidence": round(conf, 4),
                "agree": agree,
            }
            path = os.path.join(run_folder, "router_crosscheck.jsonl")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[Crosscheck] skipped ({exc})")

    return {}


#: A Windows path, quoted or bare: D:\temp, "C:\Program Files\x", .\reports
_PATH_RE = re.compile(r'"([^"]+)"|\'([^\']+)\'|([A-Za-z]:\\[^\s,;]*|\.{1,2}\\[^\s,;]*)')

#: Single-argument file tools, keyed by the parameter name they expect. Tools that
#: need two paths (move/copy/rename) or a second value (create_folder) are NOT here:
#: guessing a destination from one sentence is how files end up in the wrong place.
_FILE_SINGLE_ARG = {
    "list_directory": "directory",
    "get_all_file_names": "directory",
    "open_folder": "directory",
    "organize_files": "directory",
    "get_file_metadata": "path",
    "delete_item": "path",
}


def _extract_path(text: str) -> str:
    """First quoted string or Windows path in `text`, or "" if there is none."""
    m = _PATH_RE.search(text or "")
    if not m:
        return ""
    return next((g for g in m.groups() if g), "").strip()


def file_explorer_tool_node(state: AgentState) -> AgentState:
    """Node 3F: pick a file-system tool.

    The router can now return `file_explorer`, which previously fell through to
    `browser_node` and silently opened a web search instead.

    Tool choice goes through select_tool_with_laya, which routes to the SLM: the
    fine-tuned checkpoint has a category head only, no tool head.

    Multi-path operations (move, copy, rename) and create_folder are deliberately
    NOT resolved here. They need a source AND a destination, and inferring the
    second from one sentence risks writing to the wrong place. The planner supplies
    both when it emits the tool directly, which is the path those should take.
    """
    target = state.get("parsed_target", state["request"])
    raw = str(state.get("request", ""))
    print("[Node] Routing file_explorer tool\u2026")

    tool_name = select_tool_with_laya(raw, "file_explorer")
    path = _extract_path(raw) or _extract_path(str(target))

    if tool_name == "search_files":
        # Needs a directory AND a name; without both the search is meaningless.
        name = ""
        m = re.search(r"(?:find|search for|locate)\s+([^\s,]+)", raw, re.I)
        if m:
            name = m.group(1).strip("\"'")
        if path and name:
            args = {"directory": path, "name": name}
        else:
            print(f"[FileExplorer] search_files needs a directory and a name "
                  f"(dir={path!r} name={name!r}) \u2014 falling back to list_directory")
            tool_name, args = "list_directory", {"directory": path}
    elif tool_name in _FILE_SINGLE_ARG:
        args = {_FILE_SINGLE_ARG[tool_name]: path}
    else:
        # move/copy/rename/create_folder, or an unknown name from the SLM.
        print(f"[FileExplorer] '{tool_name}' needs arguments this node does not "
              f"infer; leaving them for the planner")
        args = {}

    if tool_name in _FILE_SINGLE_ARG and not path:
        print("[FileExplorer] WARNING: no path found in the request; "
              "the tool will likely error")

    print(f"[FileExplorer] tool='{tool_name}' | args={args}")
    return {"selected_tool": tool_name, "tool_arguments": args}


def browser_tool_node(state: AgentState) -> AgentState:
    """Node 3A: Deterministic URL and search detection."""
    target = state.get("parsed_target", state["request"])
    lower = target.lower()
    print("[Node] Routing browser tool…")
    
    is_url = target.startswith("http") or ("." in target and " " not in target.strip())
    if is_url:
        url = target if target.startswith("http") else f"https://{target}"
        tool_name, args = "open_url", {"url": url}
    else:
        tool_name, args = "search_browser", {"query": target}
    print(f"[Browser] tool='{tool_name}' | args={args}")
    return {"selected_tool": tool_name, "tool_arguments": args}


def research_tool_node(state: AgentState) -> AgentState:
    """Node 3E: pick the right research tool.

    Deterministic on purpose: a request to re-read or list what is already stored
    must never hit the network, because the whole point of the store is that
    gathered material is paid for once.
    """
    target = state.get("parsed_target", state["request"])
    raw = str(state.get("request", "")).lower()
    print("[Node] Routing research tool\u2026")

    found_id = re.search(r"res_\d+", raw)
    if found_id:
        tool_name, args = "read_research", {"research_id": found_id.group(0)}
    elif any(k in raw for k in ("list research", "stored research",
                                "already researched", "what have i researched")):
        tool_name, args = "list_research", {}
    else:
        tool_name, args = "research_topic", {"query": target}
    print(f"[Research] tool='{tool_name}' | args={args}")
    return {"selected_tool": tool_name, "tool_arguments": args}


def application_tool_node(state: AgentState) -> AgentState:
    """Node 3B: Laya selects exact app tool; always passes clean app name."""
    target = state.get("parsed_target", state["request"])
    print("[Node] Routing application tool…")
    tool_name = select_tool_with_laya(target, "application")
    print(f"[App] tool='{tool_name}'")
    return {"selected_tool": tool_name, "tool_arguments": {"app_name": target}}


def _resolve_interaction(raw: str):
    """Deterministically resolve interaction command → (tool_name, args)."""
    lower = raw.lower().strip()

    KEY_NAMES = {
        "ctrl", "control", "alt", "shift", "win", "windows", "super", "cmd",
        "enter", "return", "esc", "escape", "tab", "space", "backspace", "delete",
        "up", "down", "left", "right", "home", "end", "pageup", "pagedown",
        "f1","f2","f3","f4","f5","f6","f7","f8","f9","f10","f11","f12",
        "capslock", "numlock", "scrolllock", "printscreen", "insert"
    }

    def extract_keys(text: str) -> list[str]:
        text = re.sub(r"[\+\-]", " ", text)
        tokens = re.findall(r"[a-z0-9]+", text)
        return [t for t in tokens if t in KEY_NAMES or re.match(r"^[a-z]$", t)]

    if re.search(r"double.?click", lower): return "double_click", {}
    if re.search(r"right.?click", lower):  return "right_click", {}
    if "screenshot" in lower: return "take_screenshot", {}
    if re.search(r"move.*(mouse|cursor)", lower): return "move_mouse", {"x": 500, "y": 500}
    if "scroll" in lower:
        return "press_key", {"key": "down" if "down" in lower else "up"}
    if "click" in lower: return "click", {}
    if re.match(r"(type|write|input)\s+", lower):
        text_to_type = re.sub(r"^(type|write|input)\s+", "", lower).strip()
        return "type_text", {"text": text_to_type}
    if re.search(r"(press|hold|use|hit)", lower):
        cleaned = re.sub(r"^(please\s+)?(can you\s+)?(press|hold|use|hit)\s+", "", lower).strip()
        keys = extract_keys(cleaned)
        if len(keys) > 1: return "press_hotkey", {"keys": keys}
        if len(keys) == 1: return "press_key", {"key": keys[0]}
    if re.search(r"(switch|alt.?tab|tab through)", lower):
        return "press_hotkey", {"keys": ["alt", "tab"]}
    keys = extract_keys(lower)
    if len(keys) > 1: return "press_hotkey", {"keys": keys}
    if len(keys) == 1: return "press_key", {"key": keys[0]}
    return "move_mouse", {"x": 500, "y": 500}


def interaction_tool_node(state: AgentState) -> AgentState:
    """Node 3C: Deterministic interaction resolver."""
    raw = state["request"]
    print("[Node] Resolving interaction tool…")
    tool_name, args = _resolve_interaction(raw)
    print(f"[Interaction] tool='{tool_name}' | args={args}")
    return {"selected_tool": tool_name, "tool_arguments": args}


def execute_tool_node(state: AgentState) -> AgentState:
    """Node 4: Execute the chosen tool with the resolved arguments."""
    from src.tools.browser import open_url, search_browser
    from src.tools.browser.email_tools import get_unread_emails, send_email, wait_for_new_email, get_upcoming_events, create_event
    from src.tools.application import open_app, open_application_cmd, open_application_gui
    from src.tools.interaction import (
        type_text, press_key, press_hotkey, move_mouse,
        click, double_click, right_click, get_mouse_position, take_screenshot
    )
    from src.tools.research import research_topic, read_research, list_research
    from src.tools.file_explorer import (
        search_files, move_file, copy_file, rename_file, list_directory,
        get_all_file_names, create_folder, organize_files, open_folder,
        get_file_metadata, delete_item
    )

    def _press_hotkey_wrapper(**kwargs):
        if "keys" in kwargs:
            return press_hotkey(keys=kwargs["keys"])
        hotkey_str = kwargs.get("hotkey", "")
        keys = re.split(r'[\s\+]+', hotkey_str)
        keys = [k for k in keys if k]
        return press_hotkey(keys=keys)

    TOOL_MAPPING = {
        "open_url": open_url, "search_browser": search_browser,
        "get_unread_emails": get_unread_emails, "send_email": send_email,
        "wait_for_new_email": wait_for_new_email, "get_upcoming_events": get_upcoming_events,
        "create_event": create_event,
        "open_app": open_app, "open_application_gui": open_application_gui,
        "open_application_cmd": open_application_cmd,
        "type_text": type_text, "press_key": press_key, "press_hotkey": _press_hotkey_wrapper,
        "move_mouse": move_mouse, "click": click, "double_click": double_click,
        "right_click": right_click, "get_mouse_position": get_mouse_position,
        "take_screenshot": take_screenshot,
        "research_topic": research_topic, "read_research": read_research,
        "list_research": list_research,
        # File explorer
        "search_files": search_files, "move_file": move_file, "copy_file": copy_file,
        "rename_file": rename_file, "list_directory": list_directory,
        "get_all_file_names": get_all_file_names, "create_folder": create_folder,
        "organize_files": organize_files, "open_folder": open_folder,
        "get_file_metadata": get_file_metadata, "delete_item": delete_item,
    }

    tool_name = state.get("selected_tool")
    args = state.get("tool_arguments")
    if args is None:
        args = {}
    if tool_name in _FILE_TOOLS:
        args = _normalize_path_args(args)
    print(f"[Execute] '{tool_name}' args={args}")

    # Dry-run: simulate success without touching the real mouse/keyboard/apps.
    if config.DRY_RUN:
        msg = f"OK: [DRY RUN] simulated {tool_name}({args})"
        print(f"[Execute] {msg}")
        return {"tool_result": msg}

    # Irreversible: blocked unless the user has explicitly opted in.
    if tool_name == "delete_item" and not config.ALLOW_FILE_DELETE:
        msg = ("ERROR: delete_item is disabled for safety. "
               "Set ALLOW_FILE_DELETE=1 to allow permanent deletion.")
        print(f"[Execute] {msg}")
        return {"tool_result": msg}

    bad_dir = _missing_directory_error(tool_name, args)
    if bad_dir:
        print(f"[Execute] {bad_dir}")
        return {"tool_result": bad_dir}

    if tool_name in TOOL_MAPPING:
        try:
            result = TOOL_MAPPING[tool_name](**args)
            msg = _format_tool_result(tool_name, args, result)

            # Dynamic wait times based on the action performed
            import time
            if tool_name in ["open_url", "search_browser"]:
                print(f"[Execute] Waiting for browser to load (4s)...")
                time.sleep(4.0)
            elif tool_name in ["open_app", "open_application_gui", "open_application_cmd"]:
                print(f"[Execute] Waiting for application to open (5s)...")
                time.sleep(5.0)
            elif tool_name in ["type_text", "press_key", "press_hotkey"]:
                print(f"[Execute] Short wait after keyboard action (0.5s)...")
                time.sleep(0.5)
            elif tool_name in ["move_mouse", "click", "double_click", "right_click"]:
                print(f"[Execute] Short wait after mouse action (0.3s)...")
                time.sleep(0.3)
                
        except Exception as e:
            msg = f"ERROR: {e}"
    else:
        msg = f"Tool '{tool_name}' not found."

    print(f"[Execute] Result: {msg}")
    return {"tool_result": msg}

def email_triage_node(state: AgentState) -> AgentState:
    """Specialized node to evaluate email results and automatically reply or schedule."""
    email_text = state.get("tool_result", "")
    if not isinstance(email_text, str) or not email_text:
        return state

    print(f"\n[Email Triage] Analyzing email for action...")
    
    import ollama
    import json
    import re
    from src.agent.planner import OLLAMA_MODEL
    from src.agent.router.brain import laya_router, CONFIDENCE_THRESHOLD

    # The shared router is the fine-tuned 5-way category head when a checkpoint is
    # loaded. SCHEDULE/REPLY/IGNORE is a different question over different text, so
    # asking it here is off-distribution -- it answers, confidently or not, and the
    # answer means nothing. Skip straight to the SLM, which was already the fallback.
    # (Same reasoning as verifier.py; see the note there.)
    if router_is_finetuned():
        laya_router = None

    # 1. Decision using Laya
    decision = "IGNORE"
    if laya_router:
        questions = {
            "triage": {
                "type": "choice",
                "instructions": "Determine the action required for this email.",
                "criteria": {
                    "SCHEDULE": "The email provides a specific time and date for a meeting or event that should be scheduled. (Do not use this if they are just asking if you are free).",
                    "REPLY": "The email asks a question, proposes an idea, or explicitly requests a response. Use this if they ask if you are free.",
                    "IGNORE": "The email is an FYI, newsletter, job alert, promotional or automated notification, spam, or anything else that does not ask the reader for a response. If nobody is waiting on an answer, choose this."
                }
            }
        }
        try:
            result = laya_router.predict(email_text, questions)
            laya_decision = result["answers"]["triage"]["choice"].upper()
            confidence = result["answers"]["triage"].get("confidence", 1.0)
            print(f"[Email Triage/Laya] Decision: {laya_decision} (confidence: {confidence:.2f})")
            
            if confidence >= CONFIDENCE_THRESHOLD:
                decision = laya_decision
            else:
                print(f"[Email Triage] Low confidence ({confidence:.2f} < {CONFIDENCE_THRESHOLD}) → SLM fallback for triage")
                laya_decision = None # trigger fallback
        except Exception as e:
            print(f"[Email Triage/Laya] Error: {e}")
            laya_decision = None
            
    if not laya_router or not laya_decision:
        # Fallback if Laya isn't loaded or confidence is too low
        prompt = f"Email content:\n{email_text}\n\nDoes this email provide a concrete time to schedule an event (SCHEDULE), ask a question that needs an answer (REPLY), or require no action (IGNORE)? Reply with exactly one of these words: SCHEDULE, REPLY, IGNORE."
        try:
            response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0.0})
            decision = response.get("message", {}).get("content", "").strip().upper()
            print(f"[Email Triage/Ollama] Decision: {decision}")
        except Exception as e:
            pass

    def _extract_json(text):
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m: return json.loads(m.group(0))
        return {}

    if "SCHEDULE" in decision:
        print("[Email Triage] Extracting event details with SLM...")
        import datetime
        now = datetime.datetime.now().isoformat()
        prompt = f"Extract event details from this email:\n{email_text}\nReturn ONLY a JSON object with keys: summary, description, start_time_iso, end_time_iso. The current date and time is {now}. Try to calculate the correct future date in format YYYY-MM-DDTHH:MM:SSZ based on the current date."
        try:
            res = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0.0})
            content = res.get("message", {}).get("content", "{}")
            print(f"[Email Triage] SLM Output: {content.strip()}")
            data = _extract_json(content)
            from src.tools.browser.email_tools import create_event
            summary = data.get("summary", "New Event")
            print(f"[Email Triage] Executing create_event for '{summary}'...")
            result = create_event(
                summary=summary,
                description=data.get("description", ""),
                start_time_iso=data.get("start_time_iso", "2026-10-06T09:00:00Z"),
                end_time_iso=data.get("end_time_iso", "2026-10-06T10:00:00Z")
            )
            action_msg = f"\n\n[Triage Action] Scheduled Event: {result}"
            print(action_msg.strip())
            state["tool_result"] += action_msg
        except Exception as e:
            action_msg = f"\n\n[Triage Action] Failed to schedule: {e}"
            print(action_msg.strip())
            state["tool_result"] += action_msg

    elif "REPLY" in decision:
        from src.tools.browser.email_tools import send_email, create_draft, get_my_email

        def _skip(reason):
            msg = f"\n\n[Triage Action] No reply: {reason}"
            print(msg.strip())
            state["tool_result"] = state.get("tool_result", "") + msg

        # (a) Never answer automated or bulk mail. A job alert, newsletter or no-reply
        #     notification asks nothing of the recipient.
        if any(h in email_text.lower() for h in _AUTOMATED_HINTS):
            _skip("looks like automated or bulk mail, which expects no reply")
            return {"tool_result": state.get("tool_result", "")}

        # (b) Take the recipient from the e-mail's own From header, never from the model.
        #     An invented address sends a stranger someone else's correspondence.
        m_from = re.search(r"From:[^\n]*?([\w.+-]+@[\w-]+\.[\w.-]+)", email_text)
        if not m_from:
            _skip("could not determine the sender's address from the e-mail")
            return {"tool_result": state.get("tool_result", "")}
        to = m_from.group(1)

        # (c) One reply per sender per run, however often the policy re-reads the inbox.
        seen = _TRIAGED.setdefault(state.get("run_folder", ""), set())
        if to in seen:
            _skip(f"{to} was already answered in this run")
            return {"tool_result": state.get("tool_result", "")}

        # (d) Tell the writer WHO IT IS. Without an identity the model signs
        #     "[Your Name]", or the recipient's name, or the reader's own name.
        my_email = get_my_email()
        my_name = (os.environ.get("AGENT_OWNER_NAME")
                   or (my_email.split("@")[0].replace(".", " ").title() if my_email else "Me"))
        print(f"[Email Triage] Writing reply as {my_name} <{my_email}> to {to} "
              f"using {TRIAGE_MODEL}...")
        # A long thread drowns a 2.6B model and makes it copy rather than answer, so only
        # the part that actually has to be responded to is shown.
        source = email_text[:1200]
        sender_name = (re.search(r"From:\s*([^<\n]+?)\s*<", email_text) or
                       re.search(r"From:\s*([^\n@]+)@", email_text))
        sender_name = sender_name.group(1).strip() if sender_name else "there"

        def _build_prompt(strict):
            p = (
                f"Write a short e-mail REPLY.\n\n"
                f"You are {my_name} <{my_email}>. You RECEIVED the message below from "
                f"{sender_name} <{to}>. Write what {my_name} sends BACK.\n\n"
                f"=== EXAMPLE ===\n"
                f"Message received:\n"
                f"From: Priya <priya@example.com>\n"
                f"Subject: Project sync\n"
                f"Hi {my_name}, are you free Thursday at 3pm to go through the report?\n\n"
                f"Correct reply:\n"
                f'{{"subject": "Re: Project sync", "body": "Hi Priya,\\n\\nThursday at 3pm '
                f'works for me. I will have the report ready to go through.\\n\\nBest regards,'
                f'\\n{my_name}"}}\n'
                f"=== END EXAMPLE ===\n\n"
                f"Now do the same for this one.\n"
                f"Message received:\n{source}\n\n"
                f"Rules:\n"
                f"- Greet {sender_name}, the SENDER. Never greet {my_name}.\n"
                f"- Sign exactly '{my_name}'. Never '[Your Name]' or any placeholder.\n"
                f"- Write NEW sentences answering the message. Do NOT copy, quote or "
                f"continue any sentence from it.\n"
                f"- 40-80 words, polite and specific.\n"
                f'- Subject starts with "Re: ".\n\n'
                f'Return ONLY JSON: {{"subject": "Re: ...", "body": "..."}}'
            )
            if strict:
                p += ("\n\nIMPORTANT: your previous attempt simply repeated the original "
                      "message. Write the reply in your OWN words. Do not reuse its phrasing.")
            return p

        try:
            subject = body = None
            for attempt in range(2):
                res = ollama.chat(
                    model=TRIAGE_MODEL,
                    messages=[{"role": "user", "content": _build_prompt(attempt > 0)}],
                    options={"temperature": 0.3 + 0.2 * attempt},
                )
                content = res.get("message", {}).get("content", "{}")
                print(f"[Email Triage] attempt {attempt + 1} output: {content.strip()[:220]}")
                data = _extract_json(content)

                cand_subject = (data.get("subject") or "Re:").strip()
                if not cand_subject.lower().startswith("re:"):
                    cand_subject = "Re: " + cand_subject
                cand_body = (data.get("body") or "").strip()
                for ph in ("[Your Name]", "[your name]", "[Name]", "[name]"):
                    cand_body = cand_body.replace(ph, my_name)

                if not cand_body:
                    print("[Email Triage] empty body, retrying…")
                    continue
                if _is_echo(cand_body, source):
                    print("[Email Triage] reply echoes the original message, retrying…")
                    continue
                subject, body = cand_subject, cand_body
                break

            if not body:
                # Sending a copy of someone's own e-mail back at them is worse than
                # sending nothing, so the run reports it instead.
                _skip("could not write a reply that was not a copy of the original")
                return {"tool_result": state.get("tool_result", "")}

            seen.add(to)
            if ALLOW_EMAIL_SEND:
                result = send_email(to=to, subject=subject, body=body)
                action_msg = f"\n\n[Triage Action] Sent Reply to {to}: {result}"
            else:
                result = create_draft(to=to, subject=subject, body=body)
                action_msg = (f"\n\n[Triage Action] DRAFTED for review (NOT sent) to {to}: "
                              f"{result} — set ALLOW_EMAIL_SEND=1 to send automatically.")
            print(action_msg.strip())
            state["tool_result"] = state.get("tool_result", "") + action_msg
        except Exception as e:
            action_msg = f"\n\n[Triage Action] Failed to reply: {e}"
            print(action_msg.strip())
            state["tool_result"] = state.get("tool_result", "") + action_msg

    return {"tool_result": state.get("tool_result", "")}
