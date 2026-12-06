"""Load emails exported from Outlook as .eml files into data/raw/.

inboxsignal-ingest path/to/exported_emails/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inboxsignal.ingest import eml_loader
from inboxsignal.ingest.schema import save


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-ingest")
    parser.add_argument("folder", type=Path, help="folder with .eml files (searched recursively)")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)

    seen: set[str] = set()
    for email in eml_loader.load_dir(args.folder):
        if email.id not in seen:
            seen.add(email.id)
            save(email, args.out)
    print(f"Saved {len(seen)} emails to {args.out}/")


if __name__ == "__main__":
    main()
