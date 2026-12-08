"""Assemble laya-router-train-v5.ipynb from the cell source files and push it.

The notebook is GENERATED, never hand-edited. The cells live as .py files that
can be linted, diffed and imported; a .ipynb is only the transport format
Kaggle accepts. Editing the .ipynb directly would put the real source in a JSON
blob where a stale copy is invisible, which is how the v2 run ended up with an
eval cell that referenced variables a replaced cell used to define.

Usage:
    ./venv/Scripts/python.exe research/kaggle/build_notebook_v5.py           # write
    ./venv/Scripts/python.exe research/kaggle/build_notebook_v5.py --push    # + push
"""
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NB = os.path.join(HERE, "laya-router-train-v5.ipynb")
KERNEL_ID = "kushhhhhh16/laya-router-train-v5"

INSTALL = """# -- Cell 1: install -----------------------------------------------------------
# Pinned. laya's finetune() signature and TrainConfig fields changed across
# 0.4.x, and an unpinned install would silently retrain with different defaults.
!pip install -q laya==0.4.6
"""

GPU = """# -- Cell 2: confirm the GPU ---------------------------------------------------
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i))
assert torch.cuda.is_available(), (
    "no GPU. This run is ~2 min on a T4 and ~3 h on CPU -- stop and switch the "
    "accelerator rather than waiting it out.")
"""

BASE = """# -- Cell 3: base checkpoint ---------------------------------------------------
from huggingface_hub import snapshot_download
BASE = snapshot_download("convaiinnovations/laya")
print(BASE)
"""

CELL_FILES = [
    ("cell4_data_guard_v5.py", "guard + train"),
    ("cell5_eval_v5.py", "eval"),
    ("cell6_publish_v5.py", "publish"),
]

METADATA = {
    "id": KERNEL_ID,
    "title": "laya_router_train_v5",
    "code_file": "laya-router-train-v5.ipynb",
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
    sources = [INSTALL, GPU, BASE]
    for fn, _ in CELL_FILES:
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            print("missing cell source: %s" % p)
            return 1
        sources.append(io.open(p, encoding="utf-8").read())

    # Every cell must at least parse before a GPU minute is spent on it.
    for s, name in zip(sources, ["install", "gpu", "base"] +
                       [f for f, _ in CELL_FILES]):
        if s.lstrip().startswith("!") or "\n!" in s:
            continue              # notebook magic, not valid Python
        try:
            compile(s, name, "exec")
        except SyntaxError as e:
            print("cell %s does not compile: %s" % (name, e))
            return 1

    # ── undefined-name check over the CONCATENATED notebook ─────────────────
    # compile() per cell is not enough. It accepts any name that is spelled
    # correctly, because a NameError is a runtime event -- which is how the v4
    # run errored AFTER training and eval both succeeded, on an `NL` that
    # existed only in the generator's scope. It is also how the v2 run lost a
    # session, to a cell referencing a variable a replaced cell used to define.
    #
    # Both are the same bug class and both are caught by linting the cells
    # JOINED, in execution order: that is the namespace the kernel actually
    # builds. Linting cells separately would report every legitimate cross-cell
    # global (DATA and OUT from the guard cell) as undefined and the real
    # findings would be lost in the noise.
    joined = []
    for s in sources:
        # notebook magics are not Python; comment them out for the lint only
        joined.append("".join(
            ("#MAGIC " + ln) if ln.lstrip().startswith("!") else ln
            for ln in s.splitlines(keepends=True)))
    blob = (chr(10).join(joined))
    try:
        from pyflakes.api import check
        from pyflakes.reporter import Reporter
    except ImportError:
        print("WARNING: pyflakes not installed, skipping the undefined-name "
              "check. pip install pyflakes -- this check has caught two "
              "session-wasting bugs.")
    else:
        import io as _io
        _out, _err = _io.StringIO(), _io.StringIO()
        check(blob, "notebook", Reporter(_out, _err))
        bad = [ln for ln in _out.getvalue().splitlines()
               if "undefined name" in ln]
        if bad:
            print("FATAL: undefined names in the assembled notebook.")
            print("These would raise NameError on Kaggle, after the GPU time "
                  "is already spent:")
            for ln in bad:
                print("   " + ln)
            return 1
        print("undefined-name check: clean (pyflakes over %d joined cells)"
              % len(sources))

    nb = {
        "cells": [cell(s) for s in sources],
        "metadata": {"kernelspec": {"display_name": "Python 3",
                                    "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    io.open(NB, "w", encoding="utf-8", newline="\n").write(
        json.dumps(nb, indent=1, ensure_ascii=False))
    io.open(os.path.join(HERE, "kernel-metadata-v5.json"), "w",
            encoding="utf-8", newline="\n").write(
        json.dumps(METADATA, indent=1))
    print("wrote %s (%d cells)" % (NB, len(sources)))
    for s, (fn, what) in zip(sources[3:], CELL_FILES):
        print("   %-28s %-16s %6d chars" % (fn, what, len(s)))

    if "--push" not in sys.argv:
        print("\nnot pushed. re-run with --push")
        return 0

    # kaggle kernels push wants kernel-metadata.json in the folder it is given,
    # and the CLI mangles absolute Windows paths -- so run it from the folder
    # with a relative path.
    import shutil
    shutil.copy(os.path.join(HERE, "kernel-metadata-v5.json"),
                os.path.join(HERE, "kernel-metadata.json"))
    kaggle = os.path.join(ROOT, "venv", "Scripts", "kaggle.exe")
    r = subprocess.run([kaggle, "kernels", "push", "-p", "."],
                       cwd=HERE, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.stderr.strip():
        print("stderr:", r.stderr.strip())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
