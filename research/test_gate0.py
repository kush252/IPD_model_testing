"""Gate 0, WHEN ENABLED, must decline every unbounded tool at ANY confidence.

Gate 0 ships off: measured over the full bench it blocked 22 correct rows and
zero wrong ones, and deferring hands the decision to a less accurate planner.
This test pins the behaviour of the opt-in path so that anyone who turns it on
gets what the docstring promises.

Stubs the tool head so this runs without the 842 MB checkpoint. The point is
the policy, not the model: if gate 0 can be passed by a confident enough
prediction then it is just another threshold and the whole argument for it
collapses.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# The gate is OFF by default (it blocked 22 correct bench rows and 0 wrong
# ones). Turn it on for this test, which checks that WHEN enabled it behaves
# as specified -- not that it should be enabled.
os.environ["FAST_PATH_GATE_CONSEQUENCE"] = "1"

from src.agent.router import fast_path as fp


class _StubRouter(object):
    def __init__(self, tool, conf):
        self.tool, self.conf = tool, conf

    def predict(self, text, spec):
        return {"answers": {"label": {"choice": self.tool,
                                      "confidence": self.conf}}}


#: Gate 2 is a real gate: it declines when the goal holds no extractable
#: argument. So each tool needs a goal its extractor can actually read, or the
#: test measures arg_extract instead of gate 0.
GOALS = {
    "open_url": "open https://example.com",
    "type_text": "type hello world",
    "press_key": "press enter",
    "press_hotkey": "press ctrl+s",
    "organize_files": "organize files in D:\\scratch",
    "take_screenshot": "take a screenshot",
    "list_directory": "list everything in D:\\scratch",
    "research_topic": "research quantum computing",
    "open_app": "open notepad",
}
DEFAULT_GOAL = "organize files in D:\\scratch"


def run(tool, conf):
    fp._tool_router = _StubRouter(tool, conf)
    fp._tool_spec = {"label": {}}
    fp._tool_qid = "label"
    fp._loaded = True
    before = dict(fp.STATS)
    out = fp.next_action(GOALS.get(tool, DEFAULT_GOAL), [])
    fired = [k for k in fp.STATS if fp.STATS[k] != before.get(k, 0)
             and k != "asked"]
    return out, fired


fails = []

print("Unbounded tools must be declined at confidence 1.0 (the hardest case):")
for tool in sorted(fp.NEVER_FAST):
    out, fired = run(tool, 1.0)
    ok = out is None and "consequence" in fired
    print("  %-16s -> %-8s %s" % (tool, "DEFER" if out is None else "TAKEN",
                                  "ok" if ok else "FAIL %s" % fired))
    if not ok:
        fails.append(tool)

print()
print("Gate 0 must fire BEFORE the confidence gate, so that lowering")
print("FAST_PATH_CONFIDENCE cannot expose these tools:")
old = fp.FAST_PATH_CONFIDENCE
fp.FAST_PATH_CONFIDENCE = 0.0
for tool in ("press_hotkey", "organize_files", "send_email"):
    out, fired = run(tool, 0.01)
    ok = out is None and "consequence" in fired
    print("  %-16s at conf 0.01, threshold 0.0 -> %s %s"
          % (tool, "DEFER" if out is None else "TAKEN",
             "ok" if ok else "FAIL %s" % fired))
    if not ok:
        fails.append(tool + "@T=0")
fp.FAST_PATH_CONFIDENCE = old

print()
print("A reversible tool must still be reachable, or gate 0 has eaten the")
print("whole fast path and the speed win with it:")
for tool in ("open_url", "take_screenshot", "list_directory",
             "research_topic", "open_app"):
    out, fired = run(tool, 0.99)
    ok = out is not None
    print("  %-18s -> %s %s"
          % (tool, "TAKEN" if ok else "DEFER %s" % fired,
             "ok" if ok else "FAIL"))
    if not ok:
        fails.append(tool + "-regression")

print()
print("STATS must reconcile, or report() prints a tidy lie:")
line = fp.report()
print("  " + line)
if "UNRECONCILED" in line:
    fails.append("unreconciled")
    print("  FAIL")
else:
    print("  ok")

print()
print("FAILURES: %s" % (", ".join(fails) if fails else "none"))
sys.exit(1 if fails else 0)
