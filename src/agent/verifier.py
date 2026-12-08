"""
Verifier — checks two things after each step:
  1. Was the step executed successfully?
  2. Is the overall goal now fully satisfied?

Uses Laya for both decisions in a single forward pass (guide Section 7).
Falls back to qwen2.5:1.5b via Ollama if Laya confidence is below threshold.
"""
from src.agent.memory.storage import get_all_steps, format_steps_for_prompt
from src.agent.router.slm_fallback import _call_slm

CONFIDENCE_THRESHOLD = 0.70

# Share the single Laya Router instance created in brain.py instead of loading a
# second full copy of the weights (~2.3 GB) — two copies blow the Windows commit
# limit and waste RAM.
#
# BUT: when brain.py has loaded the FINE-TUNED checkpoint, that shared instance is
# no longer a general-purpose question answerer. It is a 5-way category head fitted
# to one question spec (application / interaction / browser / research /
# file_explorer) on GOAL:/DONE:/NEXT: text. Asking it the binary step_success
# question below is off-distribution: observed confidence 0.071, so the gate never
# clears and every step falls through to the SLM anyway -- after paying for a
# useless forward pass first.
#
# So skip Laya entirely in that case and go straight to the SLM. That is the same
# answer the fallback was already producing, one inference cheaper, and it is
# honest about which model is deciding.
#
# The alternative -- lazily loading a second, stock Router just for the verifier --
# would restore the fast gate but costs ~2.3 GB on top of the 842 MB checkpoint.
# Not worth it until a verifier head is actually trained (done_train.csv exists).
try:
    from src.agent.router.brain import laya_router as _shared_router
    from src.agent.router.brain import router_is_finetuned as _router_is_finetuned
    _laya_router = None if _router_is_finetuned() else _shared_router
    if _shared_router is not None and _laya_router is None:
        print("[Verifier] shared router is the fine-tuned category head — "
              "using the SLM for step checks")
except Exception:
    _laya_router = None

def _slm_binary(prompt: str) -> bool:
    """Ask the SLM a yes/no question. Returns True for yes."""
    full_prompt = prompt + "\nAnswer only: yes or no\nAnswer:"
    raw = _call_slm(full_prompt).lower().strip()
    return "yes" in raw

def verify_step(
    goal: str,
    run_folder: str,
    current_step: str,
    tool_result: str
) -> bool:
    """
    Verify if the last executed step was successful.
    Returns: step_success (bool)
    """
    if _laya_router:
        step_state = (
            f"Action taken: '{current_step}'. "
            f"Execution result: '{tool_result[:200]}'"
        )

        step_questions = {
            "step_success": {
                "type": "choice",
                "instructions": "Was the action executed successfully without errors?",
                "criteria": {
                    "yes": "The action completed without errors and the result looks correct.",
                    "no": "The action failed, threw an error, or did not produce a useful result."
                }
            }
        }

        step_result = _laya_router.predict(step_state, step_questions)
        step_answer = step_result["answers"]["step_success"]
        step_conf = step_answer.get("confidence", 1.0)
        step_ok = step_answer["choice"] == "yes"
        print(f"[Verifier/Laya] step_success='{step_answer['choice']}' confidence={step_conf:.3f}")

        if step_conf < CONFIDENCE_THRESHOLD:
            print(f"[Verifier] Low confidence ({step_conf:.3f}) → SLM fallback for step check")
            step_ok = _slm_binary(
                f"Action: '{current_step}'\nResult: '{tool_result[:200]}'\nWas this action successful?"
            )

    else:
        # No Laya — use SLM
        print("[Verifier] Laya unavailable → SLM fallback for step check")
        step_ok = _slm_binary(
            f"Action: '{current_step}'\nResult: '{tool_result[:200]}'\nWas this action successful?"
        )

    print(f"[Verifier] step_ok={step_ok}")
    return step_ok

