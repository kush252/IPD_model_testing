# -*- coding: utf-8 -*-
"""Check the dataset's tool/category map against the REAL registries, in both repos.

gold_sequences.TOOL_CATEGORY was written by hand. If it disagrees with
src/tools/registry.py -- a tool that does not exist, a tool missing from the map, or a
tool filed under the wrong category -- then every row built from it is mislabelled and
the whole training run is wasted. This script is the guard against that.

It compares, for System B and System A:
  1. TOOLS_REGISTRY         the hierarchical category -> tools tree the router sees
  2. get_slm_tool_schemas() the actual callable tool names
  3. gold_sequences.TOOL_CATEGORY   our hand-written map
  4. every tool named in GOLD + SEEDS

Exit code 1 on any disagreement that would corrupt labels.
"""
import importlib.util
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

REPOS = {
    "B (IPD_models_testing)": r"D:\Kush\2nd Year\projects\IPD_models_testing",
    "A (IPD)": r"D:\Kush\2nd Year\projects\IPD",
}

from gold_sequences import GOLD, TOOL_CATEGORY  # noqa: E402
from seeds import SEEDS                         # noqa: E402


def load_registry(repo):
    """Load src/tools/registry.py by path, bypassing package __init__ side effects."""
    path = os.path.join(repo, "src", "tools", "registry.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("_registry_%s" % abs(hash(repo)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def registry_map(mod):
    """category -> set(tools) from TOOLS_REGISTRY."""
    return {cat: set(data.get("tools", {}).keys())
            for cat, data in mod.TOOLS_REGISTRY.items()}


def schema_names(mod):
    return {s["function"]["name"] for s in mod.get_slm_tool_schemas()}


used_in_dataset = sorted({t for e in (list(GOLD) + list(SEEDS)) for t in e["gold"]})
used_alternates = sorted({a for e in (list(GOLD) + list(SEEDS))
                          for alts in (e.get("alternates") or {}).values() for a in alts})

problems = []
notes = []

for label, repo in REPOS.items():
    mod = load_registry(repo)
    print("=" * 78)
    print(label)
    print("=" * 78)
    if mod is None:
        print("  no src/tools/registry.py found -- skipped")
        continue

    rmap = registry_map(mod)
    rtools = set().union(*rmap.values()) if rmap else set()
    snames = schema_names(mod)
    flat = {t: c for c, ts in rmap.items() for t in ts}

    print("  categories           : %s" % ", ".join(sorted(rmap)))
    print("  tools in TOOLS_REGISTRY : %d" % len(rtools))
    print("  tools in schemas        : %d" % len(snames))

    # tree vs schemas, inside this repo
    only_tree = sorted(rtools - snames)
    only_schema = sorted(snames - rtools - {"goal_complete"})
    if only_tree:
        problems.append("%s: in TOOLS_REGISTRY but has no schema: %s" % (label, only_tree))
    if only_schema:
        notes.append("%s: has a schema but is not in TOOLS_REGISTRY: %s"
                     % (label, only_schema))

    # our hand map vs this repo
    ours = set(TOOL_CATEGORY)
    missing_from_ours = sorted(rtools - ours)
    not_in_repo = sorted(ours - rtools)
    if missing_from_ours:
        notes.append("%s: registry tool absent from our map: %s"
                     % (label, missing_from_ours))
    if not_in_repo:
        notes.append("%s: our map names a tool this repo does NOT have: %s"
                     % (label, not_in_repo))

    # category disagreements -- these corrupt labels outright
    for t in sorted(ours & rtools):
        if TOOL_CATEGORY[t] != flat[t]:
            problems.append("%s: CATEGORY MISMATCH %r -- ours=%r registry=%r"
                            % (label, t, TOOL_CATEGORY[t], flat[t]))

    # everything the dataset actually uses must be callable in this repo
    unusable = [t for t in used_in_dataset if t not in snames]
    if unusable:
        problems.append("%s: dataset uses tools with NO SCHEMA here: %s"
                        % (label, unusable))
    unusable_alt = [t for t in used_alternates if t not in snames]
    if unusable_alt:
        problems.append("%s: alternates name tools with NO SCHEMA here: %s"
                        % (label, unusable_alt))

    print("  dataset tools usable here : %d / %d"
          % (len(used_in_dataset) - len(unusable), len(used_in_dataset)))
    print()

print("=" * 78)
print("DATASET USES %d DISTINCT TOOLS" % len(used_in_dataset))
print("=" * 78)
print("  " + ", ".join(used_in_dataset))
print()

if notes:
    print("NOTES (%d) -- differences between the two repos, not necessarily bugs:" % len(notes))
    for n in notes:
        print("  - " + n)
    print()

if problems:
    print("PROBLEMS (%d) -- these WOULD corrupt labels:" % len(problems))
    for p in problems:
        print("  X " + p)
    sys.exit(1)

print("OK: the hand-written map agrees with every registry, and every tool the dataset")
print("    uses has a real schema.")
