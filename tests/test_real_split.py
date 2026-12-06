"""Checks the real split files on this machine. Skipped where data/ is absent (CI)."""

from pathlib import Path

import pytest

from inboxsignal.data.dataset import read_jsonl
from inboxsignal.data.split import SPLITS, check_split, file_hash

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"

pytestmark = pytest.mark.skipif(
    not (SPLIT_DIR / "test.jsonl").exists(), reason="no local data/splits"
)


def test_real_split_has_no_leakage():
    splits = {name: read_jsonl(SPLIT_DIR / f"{name}.jsonl") for name in SPLITS}
    assert check_split(splits) == []


def test_test_set_matches_recorded_hash():
    recorded = (ROOT / "reports" / "test_set_hash.txt").read_text().strip()
    assert file_hash(SPLIT_DIR / "test.jsonl") == recorded
