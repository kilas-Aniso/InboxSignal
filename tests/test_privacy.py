"""PLAN.md section 2, rule 1: private data and secrets are never tracked by git."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def is_ignored(rel_path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", rel_path], cwd=ROOT, check=False
    )
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/x.json",
        "data/redacted/x.json",
        "data/splits/test.jsonl",
        ".env",
        ".token_cache.json",
        "mlruns/0/meta.yaml",
        "inbox/export.eml",
    ],
)
def test_private_paths_are_ignored(path):
    assert is_ignored(path), f"{path} must be gitignored"


@pytest.mark.parametrize(
    "path", [".env.example", "src/inboxsignal/data/split.py", "samples/synthetic_emails.jsonl"]
)
def test_code_paths_are_not_ignored(path):
    assert not is_ignored(path), f"{path} should be tracked"
