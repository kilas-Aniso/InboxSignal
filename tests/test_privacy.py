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
        "mlruns/0/meta.yaml",
        "inbox/export.eml",
        "samples/inbox.eml",
        "data/samples/emails/x.eml",
    ],
)
def test_private_paths_are_ignored(path):
    assert is_ignored(path), f"{path} must be gitignored"


@pytest.mark.parametrize(
    "path", [".env.example", "src/inboxsignal/data/split.py", "samples/emails/01.eml"]
)
def test_code_paths_are_not_ignored(path):
    assert not is_ignored(path), f"{path} should be tracked"


def test_sample_emails_are_made_up():
    """Every sample uses the reserved .example domain, so none can be a real inbox email."""
    from email import policy
    from email.parser import BytesParser

    files = sorted((ROOT / "samples" / "emails").glob("*.eml"))
    assert len(files) == 20
    for f in files:
        msg = BytesParser(policy=policy.default).parsebytes(f.read_bytes())
        for header in ("From", "To"):
            assert str(msg[header]).endswith(".example"), f"{f.name}: {header} is not made up"
