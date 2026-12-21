"""The CLI "online" preset is the paper's 6-task Online tier (one definition, no drift), and the diagnostics
script scores exact ties as wrong. CPU only, no models, no network."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

from smol_tasks.tasks import TASK_REGISTRY, TIER_PRESETS

ROOT = Path(__file__).resolve().parents[1]


def literal(path: Path, name: str):
    """Value of the first `name = <literal>` assignment in `path` (read with ast; nothing is executed)."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_online_preset_matches_every_paper_definition():
    preset = TIER_PRESETS["online"]["tasks"]
    assert len(preset) == len(set(preset)) == 6
    assert set(preset) <= set(TASK_REGISTRY)
    assert set(preset) == set(literal(ROOT / "scripts/generate_paper_tables.py", "ONLINE_TASKS"))
    assert set(preset) == set(literal(ROOT / "scripts/make_paper_figures.py", "online_t"))
    assert set(preset) == set(literal(ROOT / "scripts/train_ref_baseline.py", "online_tasks"))


def test_diagnostics_choice_accuracy_is_strict_on_ties():
    spec = importlib.util.spec_from_file_location("cpd_under_test", ROOT / "scripts/collect_paper_diagnostics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._choice_correct([-1.0, -2.0, -3.0]) == 1.0
    assert mod._choice_correct([-2.0, -2.0, -3.0]) == 0.0    # exact tie: old code (lps[0] == max) counted it right
    assert mod._choice_correct([-2.0, -1.0]) == 0.0
