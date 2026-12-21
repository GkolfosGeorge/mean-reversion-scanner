"""
No experiment may touch the OOS holdout: no import of out_of_sample, and no
date >= OOS_START assigned to an end_date.
"""

import ast
import re
from pathlib import Path

from config_locked import OOS_START

EXPERIMENTS = Path(__file__).resolve().parent.parent / "experiments"
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _is_end_date(name: str) -> bool:
    n = name.lower()
    return n.endswith("end_date") or n in ("backtest_end", "research_end")


def _late_dates(node: ast.AST) -> list[str]:
    return [
        n.value for n in ast.walk(node)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and DATE.match(n.value) and n.value[:10] >= OOS_START
    ]


def violations(source: str) -> list[str]:
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            bad += [f"import {a.name}" for a in node.names if "out_of_sample" in a.name]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [a.name for a in node.names]
            if any("out_of_sample" in n for n in names):
                bad.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Constant) and node.value == "out_of_sample":
            bad.append("string 'out_of_sample' (dynamic import?)")
        elif isinstance(node, ast.keyword) and node.arg and _is_end_date(node.arg):
            bad += [f"{node.arg}={d}" for d in _late_dates(node.value)]
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and _is_end_date(k.value):
                    bad += [f"{k.value}: {d}" for d in _late_dates(v)]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                name = None
                if isinstance(t, ast.Name):
                    name = t.id
                elif isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant):
                    name = str(t.slice.value)
                if name and _is_end_date(name):
                    bad += [f"{name} = {d}" for d in _late_dates(node.value)]
    return bad


def test_experiments_stay_out_of_the_holdout():
    found = {
        str(p.relative_to(EXPERIMENTS)): v
        for p in EXPERIMENTS.rglob("*.py")
        if (v := violations(p.read_text(encoding="utf-8-sig")))
    }
    assert not found, found


def test_guard_catches_violations():
    assert violations("import out_of_sample")
    assert violations("from out_of_sample import OOS_START")
    assert violations("run(end_date='2025-08-01')")
    assert violations("kw['end_date'] = '2026-01-01'")
    assert violations("kw = {'end_date': '2025-12-31'}")
    assert violations("BACKTEST_END = '2026-06-01'")
    assert not violations("run(end_date='2025-07-31'); UNIVERSE_END = '2026-12-31'")
