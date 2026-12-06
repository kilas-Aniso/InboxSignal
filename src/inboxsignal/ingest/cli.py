"""Command line entry point for Day 1 ingest.

inboxsignal-ingest graph --query "from:myworkday.com" --query interview
inboxsignal-ingest eml path/to/exported_emails/
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from inboxsignal.ingest import eml_loader, graph_client
from inboxsignal.ingest.schema import save

DEFAULT_QUERIES = [
    "thank you for applying",
    "your application",
    "interview",
    "assessment",
    "hackerrank",
    "codility",
    "next steps",
    "other candidates",
    "internship",
    "co-op",
    "from:myworkday.com",
    "from:greenhouse.io",
    "from:lever.co",
    "from:smartrecruiters.com",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-ingest")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("graph", help="pull from Outlook via Microsoft Graph")
    g.add_argument("--query", action="append", help="KQL search; repeatable")
    e = sub.add_parser("eml", help="load exported .eml files")
    e.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    seen: set[str] = set()
    if args.cmd == "graph":
        load_dotenv()
        client_id = os.environ.get("GRAPH_CLIENT_ID")
        if not client_id:
            parser.error("GRAPH_CLIENT_ID is not set (copy .env.example to .env)")
        tenant_id = os.environ.get("GRAPH_TENANT_ID", "organizations")
        token = graph_client.get_token(client_id, tenant_id)
        for query in args.query or DEFAULT_QUERIES:
            n = 0
            for msg in graph_client.search_messages(token, query):
                email = graph_client.to_raw_email(msg)
                if email.id not in seen:
                    seen.add(email.id)
                    save(email, args.out)
                    n += 1
            print(f"{query!r}: {n} new")
    else:
        for email in eml_loader.load_dir(args.folder):
            if email.id not in seen:
                seen.add(email.id)
                save(email, args.out)
    print(f"Saved {len(seen)} emails to {args.out}/")


if __name__ == "__main__":
    main()
