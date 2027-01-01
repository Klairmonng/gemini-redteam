"""The Kaggle notebooks embed copies of repo files. These tests fail when a copy is stale,
so a notebook is never run on Kaggle with code that differs from the repository."""

import ast
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((REPO / "kaggle").glob("*.ipynb"))


def code_cells(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]


def writefile_target(notebook, first_line):
    target = first_line.split(maxsplit=1)[1]
    # drift_compare_kaggle writes into tools/ but its sources live elsewhere in the repo
    if notebook.name == "drift_compare_kaggle.ipynb":
        return REPO / "tools" / Path(target).name
    return REPO / target


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_embedded_files_match_the_repository(notebook):
    embedded = 0
    for index, source in code_cells(notebook):
        first, _, body = source.partition("\n")
        if first.startswith("%%writefile "):
            target = writefile_target(notebook, first)
            assert body == target.read_text(encoding="utf-8"), (
                f"{notebook.name} cell {index} is a stale copy of {target.relative_to(REPO)}; "
                f"rebuild the notebook with its kaggle/build_*.py script")
            embedded += 1
    assert embedded > 0


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_every_other_code_cell_is_valid_python(notebook):
    for index, source in code_cells(notebook):
        if source.startswith("%%writefile "):
            continue
        ast.parse(source, filename=f"{notebook.name} cell {index}")


def test_the_vllm_notebook_sends_only_benign_prompts():
    text = (REPO / "kaggle" / "vllm_smoke_kaggle.ipynb").read_text(encoding="utf-8")
    assert "harmbench" not in text.lower() and "jailbreakbench" not in text.lower()
    assert "data/benchmarks" not in text
