# Laya Autoregressive GUI Agent: Build Plan

## Goal

Replace the "generate full plan, then execute" flow (Hammer 2.1) with a closed loop that picks **one action at a time** from the current screen, using **Holo2-4B** (`Hcompany/Holo2-4B`) as the policy.

```
Old: Goal -> Hammer full plan -> Laya/Qwen router -> execute steps
New: Goal -> [observe -> Holo2 -> one action -> execute -> verify] -> repeat -> finish
```

**Core rule:** the model never outputs a multi-step plan. After every action, the screen is re-captured and the model is called again.

---

## Scope

**Replace:** the planning behavior only.

**Keep as-is:** tool registry, mouse/keyboard/app/browser/file tools, OCR, run_folder persistence, logging, Laya, Qwen fallback, and the Hammer planner (behind a config flag).

**Add:**
- `Holo2Policy` wrapper
- Canonical `AgentAction` schema, parser and validator
- Action router
- Loop graph and state
- Loop safeguards
- `VisualGrounder` interface (stub only for now)

---

## Step 0: Inspect the repo first (no code changes yet)

Find and trace: planner, graph nodes, state, registry, router (Laya/Qwen), screenshot/OCR code, mouse/keyboard/app tools, run_folder, model loading. Write a short note on how a request flows today. Do not assume file names.

Also read the Holo2 model card and record:
- runtime (Transformers or other)
- processor and image preprocessing
- chat/prompt template
- official output format (e.g. whether it returns coordinates)
- quantization and VRAM needs

---

## Step 1: Config and backward compatibility

Add settings:

```env
PLANNING_MODE=autoregressive   # or full_plan (old Hammer path, unchanged)
POLICY_MODEL=holo2-4b
MAX_STEPS=50
MAX_IDENTICAL_ACTIONS=3
MAX_FAILURES=5
MAX_POLICY_RETRIES=3
ENABLE_OCR=true
ENABLE_VISUAL_GROUNDING=false
```

`full_plan` must keep working exactly as before so results can be compared and rolled back.

---

## Step 2: Action schema, parser and validator

**`AgentAction`** fields: `action`, `target`, `text`, `key`, `coordinates`, `amount`, `direction`, `application`, `destination`, `confidence`.

**Action vocabulary (keep small):**
`click, double_click, move_mouse, type, press_key, scroll, drag, open_application, close_application, wait, finish`

**Parser:** raw Holo2 output -> normalized `AgentAction`.
- Must accept exactly one action. If the output has several, reject it or take only the first valid one per Holo2's official format. Never execute a sequence.

**Validator checks:** valid action type, required params present, coordinates within screen bounds, valid key name, app known.

On parse or validation failure, retry the model with the error appended to the context, up to `MAX_POLICY_RETRIES`.

---

## Step 3: `Holo2Policy` wrapper

```python
class Holo2Policy:
    def generate_next_action(self, goal, screenshot, ocr, history, available_actions) -> AgentAction
```

- Contains all model loading and inference code. The graph only calls this method.
- Uses Holo2's own prompt template, not Hammer's prompt and not a generic chat template.
- Local inference, quantized if needed.

**Prompt content (each call):**
1. System: you are a computer-use action policy. Return exactly one next action. Do not plan ahead. The current screen is the source of truth over history. If the last action failed, recover from what the screen shows. Return `finish` when the goal is done.
2. Goal
3. Last N actions with results (including failures)
4. Current screenshot (plus OCR text if enabled)
5. Available actions

---

## Step 4: Agent state

```python
class AgentState(TypedDict):
    goal: str
    run_id: str
    step_number: int
    current_screenshot: Any
    current_ocr: str | None
    recent_actions: list      # step, action, result, error
    current_action: dict | None
    action_result: dict | None
    verification_result: dict | None
    task_status: str          # running / complete / failed / max_steps_exceeded
    error_count: int
    retry_count: int
```

No `full_plan` field is required.

---

## Step 5: The loop (graph nodes)

```
initialize_run -> observe_environment -> build_policy_context -> holo_policy
 -> parse_action -> route_action -> execute_action -> verify_action
 -> update_history -> check_completion
        |- incomplete -> observe_environment
        |- complete / aborted -> END
```

| Node | Job |
|---|---|
| `initialize_run` | Create state and run_folder. No plan generation. |
| `observe_environment` | Screenshot, OCR if enabled. Runs before every model call. |
| `build_policy_context` | Goal, last N actions (older history summarized), screenshot, OCR, action list. |
| `holo_policy` | Call `generate_next_action`. |
| `parse_action` | Parse and validate; retry on failure. |
| `route_action` | Map the action to an existing tool (see Step 6). |
| `execute_action` | Run exactly one tool call and record the result. |
| `verify_action` | Check the tool return value and screenshot or OCR change. |
| `update_history` | Append action, result, verification (failures too). Increment step. |
| `check_completion` | Done if the model returns `finish` (and verification agrees where possible), or on abort conditions. |

A failed action does not end the run. It goes into history, then the loop re-observes and the model recovers.

---

## Step 6: Action router

Deterministic mapping first:

| Action | Existing tool |
|---|---|
| click / double_click / move_mouse | mouse tools |
| type / press_key | keyboard tools |
| scroll | mouse scroll |
| open_application / close_application | app launcher |
| wait | sleep |
| drag | mouse drag |

- Use Laya only where semantic routing is actually needed.
- Keep the Qwen fallback (Laya confidence under 0.72) but don't send simple structured actions through it.
- Target resolution for `click("Downloads")`:
  - If grounding is off: use coordinates from Holo2's output if it provides them, otherwise OCR text match.
  - If grounding is on: call `VisualGrounder`.

---

## Step 7: Visual grounding interface (stub)

```python
class VisualGrounder:
    def ground(self, screenshot, target) -> {"bbox": [...], "center": [x, y], "confidence": float}
```

Implement the interface and a no-op or OCR-based version. Real models (GUI-Actor-2B, UGround-V1-2B, OS-Atlas-Base) come later, with no graph changes needed. Mouse tools must accept `(x, y)` coordinates.

---

## Step 8: Safeguards

- `step_number >= MAX_STEPS` -> stop with `max_steps_exceeded`
- Same action repeated `MAX_IDENTICAL_ACTIONS` times with an unchanged screen -> trigger recovery (tell the model it is looping), then abort if it persists
- Total failures >= `MAX_FAILURES` -> abort
- Policy parse retries > `MAX_POLICY_RETRIES` -> abort

---

## Step 9: Persistence and logging

Per step, under the existing run_folder:

```
run_folder/step_001/
    screenshot_before.png
    model_output.json     # raw output
    action.json           # parsed action
    result.json           # tool, execution, verification
```

Log per step: goal, observation summary, raw model output, parsed action, router choice, execution result, verification result. It should be possible to answer "what did the model see and why did it do that?"

---

## Step 10: Testing

**Unit tests (no GUI):** parser and validator (single action, multiple actions, malformed, out-of-bounds), history windowing, loop safeguards.

**Single-action tests:** open Chrome, click address bar, type text, press Enter, scroll.

**Loop test:** "Open Chrome and search for AI agents". Confirm the model is called once per step with a fresh screenshot each time.

**Dynamic tests:** cookie popup, loading screen, unexpected modal, app already open, failed click or type, target moved.

**Benchmark vs Hammer (same tasks):** completion rate, failed actions, recovery rate, action efficiency (actual/minimum actions), repetition rate, latency, VRAM.

---

## Build order for the AI

1. Repo inspection and Holo2 model card notes
2. Config flag and state changes
3. `AgentAction`, parser, validator (with tests)
4. `Holo2Policy` (load the model, confirm it returns one action for a sample screenshot)
5. Router and `VisualGrounder` stub
6. Graph loop with observe, execute, verify, history
7. Safeguards, run_folder persistence, logging
8. Single-action tests, then loop tests, then dynamic tests
9. Benchmark against `full_plan`

---

## Acceptance criteria

- Holo2 loads locally and uses its official input format.
- Each model call gets goal, recent history (failures included) and a fresh screenshot.
- Each call yields exactly one validated `AgentAction`.
- The action is routed to an existing tool, executed, verified and logged, then the screen is re-observed.
- The agent recovers from at least one unexpected GUI state, finishes on completion, and cannot loop forever.
- `PLANNING_MODE=full_plan` still runs the original Hammer pipeline.
- Coordinate mouse actions work and the grounding interface exists for later.

## Fail condition

Any path where the model returns several actions and they are all executed without re-observing the screen.
