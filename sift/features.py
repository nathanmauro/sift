"""Turn a message into the sparse features the model learns over."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .store import Message

NOREPLY = re.compile(r"no[-_.]?reply|do[-_.]?not[-_.]?reply|notifications?@|mailer|alerts?@")
WORD = re.compile(r"[a-z][a-z']{2,}")

STOPWORDS = frozenset(
    "the and for you your our with from this that are was has have will not new "
    "all can get its out now how about just more".split()
)

MAX_SUBJECT_WORDS = 8


@dataclass
class Context:
    """What sift knows about you that isn't on the message itself."""

    me: str = ""
    wrote_to: set[str] = field(default_factory=set)
    replied_threads: set[str] = field(default_factory=set)


def extract(msg: Message, ctx: Context) -> list[str]:
    feats = ["bias", f"from:{msg.from_addr}"]

    domain = msg.from_addr.rpartition("@")[2]

    if domain:
        feats.append(f"dom:{domain}")

    for label in msg.labels:
        if label.startswith("CATEGORY_"):
            feats.append(f"cat:{label[9:].lower()}")

    if "IMPORTANT" in msg.labels:
        feats.append("gmail_important")

    if msg.has_unsub:
        feats.append("has_unsub")

    if msg.list_id:
        feats.append(f"list:{msg.list_id}")

    if NOREPLY.search(msg.from_addr):
        feats.append("noreply")

    if msg.from_addr in ctx.wrote_to:
        feats.append("wrote_to_sender")

    feats.append(_addressing(msg, ctx))

    subject = msg.subject.lower()

    if subject.startswith(("re:", "fwd:", "fw:")):
        feats.append("subj_reply")

    if "?" in subject:
        feats.append("subj_question")

    words = [w for w in WORD.findall(subject) if w not in STOPWORDS]

    for word in dict.fromkeys(words[:MAX_SUBJECT_WORDS]):
        feats.append(f"w:{word}")

    return feats


def _addressing(msg: Message, ctx: Context) -> str:
    if ctx.me and ctx.me in msg.to_addrs:
        if len(msg.to_addrs) + len(msg.cc_addrs) == 1:
            return "to_me_direct"

        return "to_me_group"

    if ctx.me and ctx.me in msg.cc_addrs:
        return "cc_me"

    return "not_addressed_to_me"


FLAG_PHRASES = {
    "wrote_to_sender": "you've written to this sender",
    "to_me_direct": "sent only to you",
    "to_me_group": "sent to you and others",
    "cc_me": "you're only cc'd",
    "not_addressed_to_me": "not addressed to you (bulk)",
    "gmail_important": "Gmail marks it important",
    "has_unsub": "has an unsubscribe link",
    "noreply": "no-reply sender",
    "subj_reply": "it's a reply",
    "subj_question": "subject asks a question",
}

PREFIX_PHRASES = {
    "from": "this sender",
    "dom": "domain {}",
    "cat": "Gmail category: {}",
    "list": "mailing list {}",
    "w": 'subject says "{}"',
}


def describe(feature: str) -> str:
    if feature in FLAG_PHRASES:
        return FLAG_PHRASES[feature]

    prefix, _, value = feature.partition(":")
    template = PREFIX_PHRASES.get(prefix, feature)

    return template.format(value)
