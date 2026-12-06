# -*- coding: utf-8 -*-
"""The single source of truth for tool -> category, read from the live registry.

This exists because of a real bug. The map used to be hand-written in
gold_sequences.py, and it listed `open_folder` -- a tool only system A had. Five gold
and seed entries were therefore labelled with a tool system B could not call, and
nothing complained until the map was compared with src/tools/registry.py by hand.

So the map is now DERIVED, and loading the registry is required. There is deliberately
no hardcoded fallback: a stale copy that silently works is exactly how the first bug
survived. If the registry cannot be read, importing this module raises.
"""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))

# Tools that exist as schemas but are not routable categories.
NON_ROUTABLE = {"goal_complete"}


def _load_registry(repo=REPO):
    """Import src/tools/registry.py by path.

    By path, not `from src.tools.registry import ...`, so that src/tools/__init__.py
    and its heavy imports (Laya, pyautogui, Google clients) never run just to read a
    data table.
    """
    path = os.path.join(repo, "src", "tools", "registry.py")
    if not os.path.isfile(path):
        raise RuntimeError(
            "cannot build the tool->category map: %s not found. The dataset must be "
            "labelled against a real registry, never a hardcoded copy." % path)
    spec = importlib.util.spec_from_file_location("_live_registry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_registry = _load_registry()

#: tool name -> category, exactly as the router's registry defines it
TOOL_CATEGORY = {
    tool: category
    for category, data in _registry.TOOLS_REGISTRY.items()
    for tool in data.get("tools", {})
}

#: every tool with a callable schema (what the model may actually be given)
SCHEMA_TOOLS = {s["function"]["name"] for s in _registry.get_slm_tool_schemas()}

#: the routable categories, in registry order
CATEGORIES = list(_registry.TOOLS_REGISTRY.keys())


def check_consistency():
    """Return a list of problems; empty means the registry is internally coherent."""
    problems = []
    tree = set(TOOL_CATEGORY)
    missing_schema = sorted(tree - SCHEMA_TOOLS)
    if missing_schema:
        problems.append("in TOOLS_REGISTRY but has no schema: %s" % missing_schema)
    orphan_schema = sorted(SCHEMA_TOOLS - tree - NON_ROUTABLE)
    if orphan_schema:
        problems.append("has a schema but no category: %s" % orphan_schema)
    return problems


def assert_usable(tools, where="dataset"):
    """Raise if any named tool has no schema in this repo."""
    bad = sorted({t for t in tools if t not in SCHEMA_TOOLS})
    if bad:
        raise RuntimeError(
            "%s names tool(s) with no schema in this repo: %s. Either port the tool or "
            "change the label." % (where, bad))


if __name__ == "__main__":
    import io
    import sys
    from collections import Counter
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    print("repo        : %s" % REPO)
    print("categories  : %s" % ", ".join(CATEGORIES))
    print("routable    : %d tools" % len(TOOL_CATEGORY))
    print("schemas     : %d tools" % len(SCHEMA_TOOLS))
    per = Counter(TOOL_CATEGORY.values())
    for c in CATEGORIES:
        tools = sorted(t for t, cc in TOOL_CATEGORY.items() if cc == c)
        print("\n%s (%d)" % (c, per[c]))
        print("   " + ", ".join(tools))
    probs = check_consistency()
    print()
    if probs:
        for p in probs:
            print("X " + p)
        sys.exit(1)
    print("registry is internally consistent.")
