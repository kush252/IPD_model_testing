"""Assemble laya-tool-head-v1.ipynb and push it.

Same generated-not-hand-edited rule as build_notebook_v3.py.

The data-guard cell is reused from the v3 build, with its training block cut
off: that block trains the CATEGORY head, and this kernel trains the TOOL head
from the stock checkpoint instead. Reusing the guard rather than copying it
means the row-count fingerprint, the label-order assert and the meta-join check
cannot drift between the two kernels.

Usage
    ./venv/Scripts/python.exe research/kaggle/build_notebook_tool.py [--push]
"""
import io
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NB = os.path.join(HERE, "laya-tool-head-v1.ipynb")

NL = chr(10)
TRAIN_MARKER = "# " + ("─" * 2) + " train "

INSTALL = """# -- Cell 1: install -----------------------------------------------------------
!pip install -q laya==0.4.6
"""

GPU = """# -- Cell 2: confirm the GPU ---------------------------------------------------
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), (
    "no GPU. A full fine-tune of the tool head is ~2 min on a T4 and hours on "
    "CPU -- switch the accelerator rather than waiting it out.")
"""

BASE = """# -- Cell 3: base checkpoint ---------------------------------------------------
from huggingface_hub import snapshot_download
BASE = snapshot_download("convaiinnovations/laya")
print(BASE)
"""

GUARD_TAIL = (
    'print("")' + NL
    + 'print("data verified. The tool head trains from BASE (stock laya), not")' + NL
    + 'print("from the category checkpoint: fast_path.py checks that the category")' + NL
    + 'print("head agrees with get_tool_category(tool), and two heads sharing an")' + NL
    + 'print("encoder would agree partly because they share representations.")' + NL
    + 'print("Independence is what makes that agreement evidence.")' + NL
)

METADATA = {
    "id": "kushhhhhh16/laya-tool-head-v1",
    "title": "laya_tool_head_v1",
    "code_file": "laya-tool-head-v1.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": [],
    "dataset_sources": ["kushhhhhh16/new-version-laya-routing-data"],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
}


def cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def main():
    # v5, not v3: the v3 guard pins cat_train=1959 / eval=408 / bench=408
    # and would halt on the current dataset (3198/785/677). The tool head
    # needs the same data fingerprint as the category head or the two are
    # not trained on the same split, which is what gate 3 assumes.
    guard = io.open(os.path.join(HERE, "cell4_data_guard_v5.py"),
                    encoding="utf-8").read()
    if TRAIN_MARKER not in guard:
        print("could not find the train block marker in the v3 guard; it was "
              "reformatted. Fix this script rather than hand-editing the "
              "notebook.")
        return 1
    guard = guard[:guard.index(TRAIN_MARKER)] + GUARD_TAIL

    # _v2: adds tool x position. The v1 cell reports opener vs
    # continuation, which is the slice that missed the v3 category defect
    # (0.900 continuation while 0/8 mid-goal). This head is the fast
    # path's gate 1, so the same blind spot here costs a wrong action.
    tool = io.open(os.path.join(HERE, "cell_tool_head_v2.py"),
                   encoding="utf-8").read()

    sources = [INSTALL, GPU, BASE, guard, tool]
    for s, name in zip(sources, ["install", "gpu", "base", "guard", "tool"]):
        if "!pip" in s:
            continue
        try:
            compile(s, name, "exec")
        except SyntaxError as e:
            print("cell %s does not compile: %s" % (name, e))
            return 1

    nb = {"cells": [cell(s) for s in sources],
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    io.open(NB, "w", encoding="utf-8", newline=NL).write(
        json.dumps(nb, indent=1, ensure_ascii=False))
    io.open(os.path.join(HERE, "kernel-metadata-tool.json"), "w",
            encoding="utf-8", newline=NL).write(json.dumps(METADATA, indent=1))
    print("wrote %s (%d cells; guard %d chars, tool %d chars)"
          % (NB, len(sources), len(guard), len(tool)))

    if "--push" not in sys.argv:
        print("\nnot pushed. re-run with --push")
        return 0

    # One kernel-metadata.json per folder, so it has to be swapped in before a
    # push and the swap is why pushing the wrong kernel is easy. Print which.
    shutil.copy(os.path.join(HERE, "kernel-metadata-tool.json"),
                os.path.join(HERE, "kernel-metadata.json"))
    print("pushing %s" % METADATA["id"])
    kaggle = os.path.join(ROOT, "venv", "Scripts", "kaggle.exe")
    r = subprocess.run([kaggle, "kernels", "push", "-p", "."],
                       cwd=HERE, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.stderr.strip():
        print("stderr:", r.stderr.strip())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
