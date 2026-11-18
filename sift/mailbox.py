"""The learning loop: behaviour -> labels -> model -> scores -> hide suggestions."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

from .features import Context, extract
from .model import Example, Model, auc
from .store import Message, Store

NOW_THRESHOLD = 0.65
NOISE_THRESHOLD = 0.25

# Mail younger than this hasn't had a fair chance to be read, so its state teaches nothing.
SETTLE_SECONDS = 2 * 86400

# An open shorter than this is a glance on the way past, not engagement.
MIN_DWELL_SECONDS = 2.0

MIN_SUGGEST_COUNT = 4
MAX_SUGGEST_SCORE = 0.30
MIN_IGNORED_SHARE = 0.8


@dataclass
class LocalState:
    opened: bool = False
    done: bool = False
    starred: bool = False
    taught: float | None = None


@dataclass
class Suggestion:
    addr: str
    name: str
    count: int
    ignored: int
    mean_score: float
    samples: list[str]

    @property
    def strength(self) -> float:
        return self.count * (1.0 - self.mean_score)


@dataclass
class Report:
    signals: int = 0
    explicit: int = 0
    holdout_auc: float | None = None
    holdout_size: int = 0


@dataclass
class Mailbox:
    store: Store
    messages: list[Message] = field(default_factory=list)
    incoming: list[Message] = field(default_factory=list)
    by_id: dict[str, Message] = field(default_factory=dict)
    ctx: Context = field(default_factory=Context)
    state: dict[str, LocalState] = field(default_factory=dict)
    hidden_senders: set[str] = field(default_factory=set)
    kept_senders: set[str] = field(default_factory=set)
    feats: dict[str, list[str]] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    model: Model = field(default_factory=Model)
    report: Report = field(default_factory=Report)
    suggestions: list[Suggestion] = field(default_factory=list)

    def load(self) -> None:
        """Re-read the cache. Needed after a sync; `refresh` is enough after an action."""
        self.messages = self.store.messages()
        self.by_id = {m.id: m for m in self.messages}

        me = self.store.get_meta("me")
        sent = [m for m in self.messages if "SENT" in m.labels or m.from_addr == me]
        sent_ids = {m.id for m in sent}

        self.ctx = Context(
            me=me,
            wrote_to={addr for m in sent for addr in m.to_addrs},
            replied_threads={m.thread_id for m in sent},
        )
        self.incoming = [
            m for m in self.messages if m.id not in sent_ids and "DRAFT" not in m.labels
        ]
        self.feats = {m.id: extract(m, self.ctx) for m in self.incoming}

        self.refresh()

    def refresh(self) -> None:
        self.hidden_senders = self.store.rules("hide")
        self.kept_senders = self.store.rules("keep")
        self.state = self._replay_events()

        examples = self._examples()
        self.report = self._evaluate(examples)

        self.model = Model()
        self.model.fit([example for _, example in examples])

        self.scores = {m.id: self.model.score(self.feats[m.id]) for m in self.incoming}
        self.suggestions = self._suggest()

    # -- behaviour -> labels -------------------------------------------------------------

    def _replay_events(self) -> dict[str, LocalState]:
        state: dict[str, LocalState] = defaultdict(LocalState)

        for event in self.store.events():
            entry = state[event.msg_id]

            if event.kind == "open" and event.value >= MIN_DWELL_SECONDS:
                entry.opened = True
            elif event.kind == "done":
                entry.done = True
            elif event.kind == "star":
                entry.starred = not entry.starred
            elif event.kind == "up":
                entry.taught = 1.0
            elif event.kind == "down":
                entry.taught = 0.0

        return state

    def label(self, msg: Message) -> tuple[float, float] | None:
        """What your behaviour says about this mail: (engaged?, how sure). Strongest first."""
        local = self.state.get(msg.id, LocalState())

        if local.taught is not None:
            return local.taught, 4.0

        if msg.from_addr in self.hidden_senders:
            return 0.0, 2.0

        if msg.thread_id in self.ctx.replied_threads:
            return 1.0, 3.0

        if local.starred or "STARRED" in msg.labels:
            return 1.0, 3.0

        if local.opened:
            return 1.0, 1.0

        if local.done:
            return 0.0, 1.0

        if time.time() - msg.ts < SETTLE_SECONDS:
            return None

        if "UNREAD" in msg.labels:
            return 0.0, 1.0

        # Read is weak evidence: "mark all as read" looks identical to reading.
        return 1.0, 0.5

    def _examples(self) -> list[tuple[Message, Example]]:
        examples = []

        for msg in self.incoming:
            label = self.label(msg)

            if label is not None:
                examples.append((msg, (self.feats[msg.id], label[0], label[1])))

        return examples

    def _evaluate(self, examples: list[tuple[Message, Example]]) -> Report:
        """Train on the older 80%, predict the newest 20%: can the past rank the future?"""
        explicit = sum(1 for local in self.state.values() if local.taught is not None)
        report = Report(signals=len(examples), explicit=explicit)

        ordered = sorted(examples, key=lambda pair: pair[0].ts)
        split = int(len(ordered) * 0.8)
        train = [example for _, example in ordered[:split]]
        test = [example for _, example in ordered[split:]]

        if len(train) < 20 or len(test) < 5:
            return report

        probe = Model()
        probe.fit(train)

        report.holdout_auc = auc([probe.score(f) for f, _, _ in test], [y for _, y, _ in test])
        report.holdout_size = len(test)

        return report

    # -- scores -> hide suggestions ------------------------------------------------------

    def _suggest(self) -> list[Suggestion]:
        groups: dict[str, list[Message]] = defaultdict(list)

        for msg in self.incoming:
            groups[msg.from_addr].append(msg)

        suggestions = []

        for addr, msgs in groups.items():
            if addr in self.hidden_senders or addr in self.kept_senders:
                continue

            if len(msgs) < MIN_SUGGEST_COUNT or addr in self.ctx.wrote_to:
                continue

            mean_score = sum(self.scores[m.id] for m in msgs) / len(msgs)

            if mean_score > MAX_SUGGEST_SCORE:
                continue

            labels = [self.label(m) for m in msgs]
            labelled = [label for label in labels if label]
            ignored = sum(1 for label in labelled if label[0] < 0.5)

            # A low score alone isn't enough: only propose senders you demonstrably skip.
            if ignored < MIN_IGNORED_SHARE * len(labelled):
                continue

            suggestions.append(
                Suggestion(
                    addr=addr,
                    name=msgs[0].sender,
                    count=len(msgs),
                    ignored=ignored,
                    mean_score=mean_score,
                    samples=list(dict.fromkeys(m.subject for m in msgs))[:6],
                )
            )

        suggestions.sort(key=lambda s: -s.strength)

        return suggestions

    # -- views ---------------------------------------------------------------------------

    def is_hidden(self, msg: Message) -> bool:
        return msg.from_addr in self.hidden_senders

    def is_done(self, msg: Message) -> bool:
        return self.state.get(msg.id, LocalState()).done

    def focus(self) -> list[Message]:
        """The inbox, minus what you've dealt with or hidden, most important first."""
        rows = [
            m
            for m in self.incoming
            if "INBOX" in m.labels and not self.is_hidden(m) and not self.is_done(m)
        ]
        rows.sort(key=lambda m: (-self.section(m), -self.scores[m.id], -m.ts))

        return rows

    def section(self, msg: Message) -> int:
        score = self.scores[msg.id]

        if score >= NOW_THRESHOLD:
            return 2

        if score >= NOISE_THRESHOLD:
            return 1

        return 0

    def everything(self) -> list[Message]:
        return [m for m in self.incoming if not self.is_hidden(m)]

    def hidden(self) -> list[Message]:
        return [m for m in self.incoming if self.is_hidden(m)]

    def sender_count(self, addr: str) -> int:
        return sum(1 for m in self.incoming if m.from_addr == addr)
