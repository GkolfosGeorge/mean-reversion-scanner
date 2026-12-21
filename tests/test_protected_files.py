"""
No Tier 0 file (CLAUDE.md §2) may differ from main on this branch — committed,
staged or in the working tree.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROTECTED = {
    "CLAUDE.md",
    "config_locked.py",
    "docs/claude_code/WORK_PLAN.md",
    "out_of_sample.py",
    "scorer_mr.py",
    "backtest_metrics.py",
    "statistical_validation.py",
}


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")


def _lines(*args) -> set[str]:
    proc = _git(*args)
    assert proc.returncode == 0, proc.stderr
    return {line for line in proc.stdout.splitlines() if line}


def _is_protected(path: str) -> bool:
    if path in PROTECTED or path.startswith(".claude/"):
        # Local, untracked Claude Code settings are not part of the repo.
        return path != ".claude/settings.local.json"
    # Golden files are protected once they exist on main (i.e. after Phase 0).
    if path.startswith("tests/golden/"):
        return _git("cat-file", "-e", f"main:{path}").returncode == 0
    return False


def test_protected_files_unchanged():
    changed = (
        _lines("diff", "--name-only", "--no-renames", "main...HEAD")
        | _lines("diff", "--name-only", "--no-renames", "HEAD")
        | _lines("ls-files", "--others", "--exclude-standard")
    )
    assert not sorted(p for p in changed if _is_protected(p))
