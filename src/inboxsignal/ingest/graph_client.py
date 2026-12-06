"""Pull recruiting emails from Outlook through Microsoft Graph.

Login uses MSAL device code flow with delegated Mail.Read, so no password is
stored. The token cache lives in .token_cache.json (gitignored, mode 600).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import msal
import requests

from inboxsignal.ingest.schema import RawEmail, html_to_text, make_id, normalize_whitespace

GRAPH = "https://graph.microsoft.com/v1.0"
SCOPES = ["Mail.Read"]
SELECT = "id,receivedDateTime,from,subject,body"
TOKEN_CACHE = Path(".token_cache.json")


def get_token(client_id: str, tenant_id: str = "organizations") -> str:
    cache = msal.SerializableTokenCache()
    if TOKEN_CACHE.exists():
        cache.deserialize(TOKEN_CACHE.read_text())
    app = msal.PublicClientApplication(
        client_id,
        authority=f"https://login.microsoftonline.com/{tenant_id}",
        token_cache=cache,
    )
    result = None
    accounts = app.get_accounts()
    if accounts:
        result = app.acquire_token_silent(SCOPES, account=accounts[0])
    if not result:
        flow = app.initiate_device_flow(scopes=SCOPES)
        if "user_code" not in flow:
            raise RuntimeError(f"Could not start device flow: {flow.get('error_description')}")
        print(flow["message"], flush=True)
        result = app.acquire_token_by_device_flow(flow)
    if "access_token" not in result:
        raise RuntimeError(f"Login failed: {result.get('error_description', result)}")
    if cache.has_state_changed:
        TOKEN_CACHE.write_text(cache.serialize())
        os.chmod(TOKEN_CACHE, 0o600)
    return result["access_token"]


def search_messages(token: str, query: str, page_size: int = 50) -> Iterator[dict]:
    """Yield raw Graph message dicts matching a KQL search, following pagination.

    Examples of query: 'from:myworkday.com', '"thank you for applying"', 'interview'.
    """
    headers = {
        "Authorization": f"Bearer {token}",
        "Prefer": 'outlook.body-content-type="text"',
        "ConsistencyLevel": "eventual",
    }
    params = {"$search": f'"{query}"', "$select": SELECT, "$top": str(page_size)}
    url: str | None = f"{GRAPH}/me/messages"
    while url:
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        yield from data.get("value", [])
        url = data.get("@odata.nextLink")
        params = None  # nextLink already carries the query


def to_raw_email(msg: dict) -> RawEmail:
    sender = (msg.get("from") or {}).get("emailAddress") or {}
    body = msg.get("body") or {}
    content = body.get("content") or ""
    text = html_to_text(content) if body.get("contentType") == "html" else content
    received = datetime.fromisoformat(msg["receivedDateTime"].replace("Z", "+00:00"))
    return RawEmail(
        id=make_id("graph", msg["id"]),
        source="graph",
        received_at=received.isoformat(),
        from_name=sender.get("name") or "",
        from_address=(sender.get("address") or "").lower(),
        subject=msg.get("subject") or "",
        body_text=normalize_whitespace(text),
    )
