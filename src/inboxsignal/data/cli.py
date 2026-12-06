"""Dataset commands.

  inboxsignal-data split --source data/incoming/inboxsignal_v0 \
      [--extra-synthetic data/paraphrased/synthetic_backtranslated.jsonl] \
      [--extra-real data/labeled/emails_real_new.csv]
  inboxsignal-data backtranslate [--pivots fr,de] [--limit 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inboxsignal.data.dataset import load_csv, load_v0, read_jsonl, write_jsonl
from inboxsignal.data.split import dataset_report, file_hash, make_split, write_split

DEFAULT_SOURCE = Path("data/incoming/inboxsignal_v0")
DEFAULT_BACKTRANSLATED = Path("data/paraphrased/synthetic_backtranslated.jsonl")


def cmd_split(args) -> None:
    synthetic, real = load_v0(args.source)
    for path in args.extra_synthetic or []:
        extra = read_jsonl(path)
        if any(e.source != "synthetic" for e in extra):
            sys.exit(f"{path}: --extra-synthetic files may only hold synthetic emails")
        synthetic += extra
    for path in args.extra_real or []:
        real += load_csv(path, "real")
    result = make_split(synthetic, real, seed=args.seed)
    paths = write_split(result, args.out)
    test_hash = file_hash(paths["test"])
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "test_set_hash.txt").write_text(test_hash + "\n")
    sources = [args.source.name, *(p.name for p in args.extra_synthetic or [])]
    sources += [p.name for p in args.extra_real or []]
    report = dataset_report(result, " + ".join(sources), test_hash)
    (args.reports / "dataset.md").write_text(report)
    print(report)


def cmd_backtranslate(args) -> None:
    import time

    from inboxsignal.data.backtranslate import backtranslate, marian_translator

    synthetic, real = load_v0(args.source)
    t0 = time.time()

    def progress(n, total):
        if n % 10 == 0 or n == total:
            print(f"  {n}/{total} emails, {time.time() - t0:.0f}s", flush=True)

    out, stats = backtranslate(
        synthetic, real, marian_translator(), pivots=tuple(args.pivots.split(",")),
        seed=args.seed, limit=args.limit, progress=progress,
    )  # fmt: skip
    write_jsonl(out, args.out)
    print(
        f"Wrote {stats.written} rewrites to {args.out}. Dropped {stats.skipped} that lost a "
        f"fact or did not change; left out {stats.skipped_test_company} emails from real-test "
        "companies. Cost: $0 (local models)."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-data")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="build company-grouped train/val/test splits")
    s.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    s.add_argument("--extra-synthetic", type=Path, action="append")
    s.add_argument("--extra-real", type=Path, action="append")
    s.add_argument("--out", type=Path, default=Path("data/splits"))
    s.add_argument("--reports", type=Path, default=Path("reports"))
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_split)

    b = sub.add_parser("backtranslate", help="free local rewording via translation")
    b.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    b.add_argument("--out", type=Path, default=DEFAULT_BACKTRANSLATED)
    b.add_argument("--pivots", default="fr", help="comma list, e.g. fr,de (one rewrite each)")
    b.add_argument("--limit", type=int, help="only the first N emails (for a trial run)")
    b.add_argument("--seed", type=int, default=42)
    b.set_defaults(func=cmd_backtranslate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
