"""Read-only Gmail transport over the `gws` CLI, which already holds the OAuth session."""

from __future__ import annotations

import base64
import html
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import getaddresses, parseaddr
from typing import Callable

from .store import Message, Store

HEADERS = ["From", "To", "Cc", "Subject", "List-Id", "List-Unsubscribe"]
PAGE_SIZE = 500
WORKERS = 8
QUOTA_RETRIES = 6
TOKEN_CACHE = "~/.config/gws/token_cache.json"

SCOPE_HINT = (
    "gws has no Gmail read scope yet. Grant it (keeps your existing scopes) with:\n"
    "  gws auth login --scopes "
    "email,profile,openid,"
    "https://www.googleapis.com/auth/calendar,"
    "https://www.googleapis.com/auth/documents,"
    "https://www.googleapis.com/auth/drive,"
    "https://www.googleapis.com/auth/gmail.compose,"
    "https://www.googleapis.com/auth/tasks,"
    "https://www.googleapis.com/auth/gmail.readonly"
)

STALE_TOKEN_HINT = (
    "gws holds the Gmail read scope, but its cached access token predates the grant.\n"
    "Move the cache aside so gws mints a fresh token from the refresh token:\n"
    f"  mv {TOKEN_CACHE} {TOKEN_CACHE}.stale"
)


class GmailError(RuntimeError):
    pass


def _call(resource: list[str], params: dict, paged: bool = False) -> list[dict]:
    command = ["gws", "gmail", "users", *resource, "--params", json.dumps(params)]

    if paged:
        command += ["--page-all", "--page-limit", "40"]

    # Gmail meters per user per minute, so a parallel sync bursts past it; back off and retry.
    for attempt in range(QUOTA_RETRIES + 1):
        result = subprocess.run(command, capture_output=True, text=True)
        documents = _json_documents(result.stdout)
        message = _error_message(documents)

        if message is None:
            break

        if _is_quota(message) and attempt < QUOTA_RETRIES:
            time.sleep(2**attempt)
            continue

        if "insufficient" in message.lower():
            raise GmailError(_scope_hint())

        raise GmailError(f"Gmail API: {message}")

    if not documents:
        raise GmailError(f"gws returned nothing usable: {result.stderr.strip()[:300]}")

    return documents


def _error_message(documents: list[dict]) -> str | None:
    for document in documents:
        error = document.get("error")

        if error:
            return error.get("message", "unknown error")

    return None


def _is_quota(message: str) -> bool:
    lowered = message.lower()

    return "quota exceeded" in lowered or "rate limit" in lowered


def _scope_hint() -> str:
    """A 403 after granting the scope means gws is replaying an access token from before it."""
    result = subprocess.run(["gws", "auth", "status"], capture_output=True, text=True)
    status = _json_documents(result.stdout)
    scopes = status[0].get("scopes", []) if status else []

    if "https://www.googleapis.com/auth/gmail.readonly" in scopes:
        return STALE_TOKEN_HINT

    return SCOPE_HINT


def _json_documents(text: str) -> list[dict]:
    """gws prints one pretty document, or one compact document per page; accept both."""
    decoder = json.JSONDecoder()
    documents = []
    position = text.find("{")

    while position != -1:
        try:
            document, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break

        documents.append(document)
        position = text.find("{", end)

    return documents


def profile_email() -> str:
    return _call(["getProfile"], {"userId": "me"})[0]["emailAddress"].lower()


def list_ids(days: int, limit: int) -> list[str]:
    params = {"userId": "me", "q": f"newer_than:{days}d -in:chats", "maxResults": PAGE_SIZE}
    pages = _call(["messages", "list"], params, paged=True)
    ids = [item["id"] for page in pages for item in page.get("messages", [])]

    return ids[:limit]


def fetch_metadata(msg_id: str) -> Message:
    params = {"userId": "me", "id": msg_id, "format": "metadata", "metadataHeaders": HEADERS}
    raw = _call(["messages", "get"], params)[0]
    headers = {h["name"].lower(): h["value"] for h in raw.get("payload", {}).get("headers", [])}

    name, addr = parseaddr(headers.get("from", ""))

    return Message(
        id=raw["id"],
        thread_id=raw["threadId"],
        ts=int(raw.get("internalDate", "0")) // 1000,
        from_name=name,
        from_addr=addr.lower(),
        to_addrs=_addresses(headers.get("to", "")),
        cc_addrs=_addresses(headers.get("cc", "")),
        subject=headers.get("subject", "(no subject)"),
        snippet=html.unescape(raw.get("snippet", "")),
        labels=frozenset(raw.get("labelIds", [])),
        list_id=headers.get("list-id", "").strip("<> "),
        has_unsub="list-unsubscribe" in headers,
    )


def _addresses(header: str) -> tuple[str, ...]:
    return tuple(addr.lower() for _, addr in getaddresses([header]) if addr)


def fetch_body(msg_id: str) -> str:
    raw = _call(["messages", "get"], {"userId": "me", "id": msg_id, "format": "full"})[0]
    payload = raw.get("payload", {})

    plain = _find_part(payload, "text/plain")

    if plain:
        return plain

    rich = _find_part(payload, "text/html")

    if rich:
        return _strip_html(rich)

    return raw.get("snippet", "")


def _find_part(part: dict, mime: str) -> str:
    data = part.get("body", {}).get("data")

    if part.get("mimeType") == mime and data:
        padded = data + "=" * (-len(data) % 4)

        return base64.urlsafe_b64decode(padded).decode("utf-8", errors="replace")

    for child in part.get("parts", []):
        found = _find_part(child, mime)

        if found:
            return found

    return ""


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|head).*?</\1>", "", text)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)

    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()


def sync(
    store: Store,
    days: int = 60,
    limit: int = 800,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Mirror recent mail (inbox, archive and sent) into the cache. Never writes to Gmail."""
    store.set_meta("me", profile_email())
    store.set_meta("source", "gmail")

    ids = list_ids(days, limit)
    fetched = []

    with ThreadPoolExecutor(WORKERS) as pool:
        for message in pool.map(fetch_metadata, ids):
            fetched.append(message)

            if progress:
                progress(len(fetched), len(ids))

    store.upsert_messages(fetched)

    return len(fetched)
