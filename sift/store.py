"""SQLite cache: messages mirrored from Gmail plus everything sift learns locally."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path.home() / ".local" / "share" / "sift"

SCHEMA = """
create table if not exists messages (
    id text primary key,
    thread_id text,
    ts integer,
    from_name text,
    from_addr text,
    to_addrs text,
    cc_addrs text,
    subject text,
    snippet text,
    labels text,
    list_id text,
    has_unsub integer,
    body text
);
create table if not exists events (
    id integer primary key,
    msg_id text,
    kind text,
    ts integer,
    value real
);
create table if not exists rules (
    id integer primary key,
    kind text,
    value text,
    ts integer,
    unique (kind, value)
);
create table if not exists meta (
    key text primary key,
    value text
);
"""


@dataclass(frozen=True)
class Message:
    id: str
    thread_id: str
    ts: int
    from_name: str
    from_addr: str
    to_addrs: tuple[str, ...]
    cc_addrs: tuple[str, ...]
    subject: str
    snippet: str
    labels: frozenset[str]
    list_id: str
    has_unsub: bool
    body: str | None = None

    @property
    def sender(self) -> str:
        return self.from_name or self.from_addr


@dataclass(frozen=True)
class Event:
    id: int
    msg_id: str
    kind: str
    ts: int
    value: float


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)

        # Body fetches finish on a worker thread; writes still happen on the UI thread.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.path = path

    def upsert_messages(self, messages: list[Message]) -> None:
        rows = [
            (
                m.id,
                m.thread_id,
                m.ts,
                m.from_name,
                m.from_addr,
                json.dumps(m.to_addrs),
                json.dumps(m.cc_addrs),
                m.subject,
                m.snippet,
                json.dumps(sorted(m.labels)),
                m.list_id,
                int(m.has_unsub),
            )
            for m in messages
        ]

        # Labels change in Gmail between syncs; a cached body never does.
        self.db.executemany(
            """
            insert into messages values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, null)
            on conflict (id) do update set labels = excluded.labels, snippet = excluded.snippet
            """,
            rows,
        )
        self.db.commit()

    def messages(self) -> list[Message]:
        cursor = self.db.execute("select * from messages order by ts desc")

        return [
            Message(
                id=row[0],
                thread_id=row[1],
                ts=row[2],
                from_name=row[3],
                from_addr=row[4],
                to_addrs=tuple(json.loads(row[5])),
                cc_addrs=tuple(json.loads(row[6])),
                subject=row[7],
                snippet=row[8],
                labels=frozenset(json.loads(row[9])),
                list_id=row[10],
                has_unsub=bool(row[11]),
                body=row[12],
            )
            for row in cursor
        ]

    def known_ids(self) -> set[str]:
        return {row[0] for row in self.db.execute("select id from messages")}

    def set_body(self, msg_id: str, body: str) -> None:
        self.db.execute("update messages set body = ? where id = ?", (body, msg_id))
        self.db.commit()

    def add_event(self, msg_id: str, kind: str, value: float = 0.0) -> int:
        cursor = self.db.execute(
            "insert into events (msg_id, kind, ts, value) values (?, ?, ?, ?)",
            (msg_id, kind, int(time.time()), value),
        )
        self.db.commit()

        return cursor.lastrowid

    def delete_events(self, event_ids: list[int]) -> None:
        self.db.executemany("delete from events where id = ?", [(i,) for i in event_ids])
        self.db.commit()

    def events(self) -> list[Event]:
        cursor = self.db.execute("select id, msg_id, kind, ts, value from events order by id")

        return [Event(*row) for row in cursor]

    def add_rule(self, kind: str, value: str) -> None:
        self.db.execute(
            "insert or ignore into rules (kind, value, ts) values (?, ?, ?)",
            (kind, value, int(time.time())),
        )
        self.db.commit()

    def delete_rule(self, kind: str, value: str) -> None:
        self.db.execute("delete from rules where kind = ? and value = ?", (kind, value))
        self.db.commit()

    def rules(self, kind: str) -> set[str]:
        cursor = self.db.execute("select value from rules where kind = ?", (kind,))

        return {row[0] for row in cursor}

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.db.execute("select value from meta where key = ?", (key,)).fetchone()

        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("insert or replace into meta values (?, ?)", (key, value))
        self.db.commit()
