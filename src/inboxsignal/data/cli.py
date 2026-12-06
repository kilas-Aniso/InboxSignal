"""Dataset commands.

  inboxsignal-data split --source data/incoming/inboxsignal_v0 \
      [--extra-synthetic data/paraphrased/synthetic_paraphrased.jsonl] \
      [--extra-real data/labeled/emails_real_new.csv]
  inboxsignal-data paraphrase --source data/incoming/inboxsignal_v0 [--limit 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inboxsignal.data.dataset import load_csv, load_v0, read_jsonl, write_jsonl
from inboxsignal.data.split import dataset_report, file_hash, make_split, write_split

DEFAULT_SOURCE = Path("data/incoming/inboxsignal_v0")
DEFAULT_PARAPHRASED = Path("data/paraphrased/synthetic_paraphrased.jsonl")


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


def cmd_paraphrase(args) -> None:
    from inboxsignal.data.paraphrase import paraphrase
    from inboxsignal.llm import Spend, make_client

    synthetic, real = load_v0(args.source)
    spend = Spend()

    def progress(n, total):
        if n % 10 == 0 or n == total:
            print(f"  {n}/{total} emails, ${spend.dollars:.2f} so far", flush=True)

    out, stats = paraphrase(
        synthetic,
        real,
        make_client(),
        per_email=args.per_email,
        seed=args.seed,
        model=args.model,
        limit=args.limit,
        spend=spend,
        progress=progress,
    )
    write_jsonl(out, args.out)
    print(
        f"Wrote {stats.written} rewrites to {args.out}. "
        f"Skipped {stats.skipped} that lost facts; retried {stats.retried}; "
        f"left out {stats.skipped_test_company} emails from real-test companies."
    )
    print(
        f"API calls: {spend.calls} ({spend.cached_calls} from cache). "
        f"Tokens: {spend.input_tokens} in, {spend.output_tokens} out. Cost: ${spend.dollars:.2f}"
    )


def main(argv: list[str] | None = None) -> None:
    from inboxsignal.llm import DEFAULT_MODEL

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

    p = sub.add_parser("paraphrase", help="rewrite synthetic emails with Claude")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out", type=Path, default=DEFAULT_PARAPHRASED)
    p.add_argument("--per-email", type=int, default=1)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--limit", type=int, help="only the first N emails (for a trial run)")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_paraphrase)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
