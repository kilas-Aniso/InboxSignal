"""inboxsignal-data split --source data/incoming/inboxsignal_v0"""

from __future__ import annotations

import argparse
from pathlib import Path

from inboxsignal.data.dataset import load_v0
from inboxsignal.data.split import dataset_report, file_hash, make_split, write_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-data")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="build company-grouped train/val/test splits")
    s.add_argument("--source", type=Path, default=Path("data/incoming/inboxsignal_v0"))
    s.add_argument("--out", type=Path, default=Path("data/splits"))
    s.add_argument("--reports", type=Path, default=Path("reports"))
    s.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    synthetic, real = load_v0(args.source)
    result = make_split(synthetic, real, seed=args.seed)
    paths = write_split(result, args.out)
    test_hash = file_hash(paths["test"])
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "test_set_hash.txt").write_text(test_hash + "\n")
    report = dataset_report(result, args.source.name, test_hash)
    (args.reports / "dataset.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
