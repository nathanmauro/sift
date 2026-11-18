"""A synthetic mailbox with a hidden ground truth, so the learning loop is testable offline."""

from __future__ import annotations

import random
import time

from .store import Message, Store

ME = "me@example.com"

# name, address, gmail category, bulk?, P(read), P(reply), relative volume, subjects
PERSONAS = [
    (
        "Maya Patel",
        "maya.patel@example.com",
        "personal",
        False,
        0.98,
        0.70,
        5,
        ["Dinner Friday?", "Re: weekend plans", "Photos from the lake", "Can you call me tonight?"],
    ),
    (
        "Sam Okafor",
        "sam.okafor@example.org",
        "personal",
        False,
        0.97,
        0.50,
        4,
        ["Re: design doc feedback", "Quick question on the migration", "Lunch next week?"],
    ),
    (
        "Coach Rivera",
        "rivera@northsidelax.example",
        "personal",
        False,
        0.95,
        0.40,
        5,
        ["Practice moved to 6pm", "Tournament bracket + carpool", "Need 2 volunteers Saturday"],
    ),
    (
        "Dana Kim",
        "dana.kim@brightloop.example",
        "personal",
        False,
        0.96,
        0.60,
        3,
        [
            "Interview availability next week?",
            "Re: Staff Engineer role",
            "Following up on our call",
        ],
    ),
    (
        "Lincoln Elementary",
        "office@lincolnelem.example",
        "updates",
        True,
        0.85,
        0.05,
        5,
        ["Early release Thursday", "Picture day forms due", "Field trip permission slip"],
    ),
    (
        "Bright Smiles Dental",
        "appointments@brightsmiles.example",
        "updates",
        False,
        0.90,
        0.10,
        2,
        ["Appointment reminder: Tuesday 3:30pm", "Please confirm your visit"],
    ),
    (
        "GitHub",
        "notifications@github.com",
        "updates",
        True,
        0.35,
        0.02,
        14,
        [
            "[acme/api] PR #412: Fix retry backoff",
            "[acme/api] Run failed: CI",
            "[acme/web] Issue #88: Flaky login test",
            "[acme/api] Dependabot: bump urllib3",
        ],
    ),
    (
        "The Pragmatic Engineer",
        "pragmaticengineer@substack.example",
        "updates",
        True,
        0.60,
        0.0,
        4,
        ["The Pulse: what changed in hiring", "Inside a large migration", "Real-world scaling"],
    ),
    (
        "Chase",
        "no.reply.alerts@chase.example",
        "updates",
        False,
        0.55,
        0.0,
        6,
        ["Your statement is ready", "Payment posted to your account", "Large purchase alert"],
    ),
    (
        "Amazon.com",
        "shipment-tracking@amazon.example",
        "updates",
        False,
        0.45,
        0.0,
        8,
        ["Shipped: your order", "Delivered: your package", "Your order has been delayed"],
    ),
    (
        "Google Calendar",
        "calendar-notification@google.example",
        "updates",
        False,
        0.30,
        0.0,
        6,
        ["Reminder: 1:1 with Sam @ 10am", "Invitation: Team sync"],
    ),
    (
        "LinkedIn Job Alerts",
        "jobalerts-noreply@linkedin.example",
        "social",
        True,
        0.03,
        0.0,
        16,
        [
            "30+ new jobs for Staff Engineer",
            "Hiring now: Senior Software Engineer",
            "Jobs you may be interested in",
        ],
    ),
    (
        "LinkedIn",
        "messages-noreply@linkedin.example",
        "social",
        True,
        0.08,
        0.0,
        9,
        ["You appeared in 9 searches this week", "Congratulate Alex on a work anniversary"],
    ),
    (
        "Nextdoor",
        "reply@nextdoor.example",
        "social",
        True,
        0.02,
        0.0,
        8,
        ["Lost cat near Maple St", "Top post: who is setting off fireworks?"],
    ),
    (
        "Medium Daily Digest",
        "noreply@medium.example",
        "promotions",
        True,
        0.03,
        0.0,
        12,
        ["10 habits of senior engineers", "Stop using these patterns", "Why I quit my job"],
    ),
    (
        "REI Co-op",
        "rei@notices.rei.example",
        "promotions",
        True,
        0.02,
        0.0,
        9,
        ["Up to 40% off: the sale starts now", "Members get more this weekend"],
    ),
    (
        "DoorDash",
        "no-reply@doordash.example",
        "promotions",
        True,
        0.01,
        0.0,
        11,
        ["$0 delivery fee tonight", "Your favorites are 25% off", "Hungry? Deals inside"],
    ),
    (
        "Wayfair",
        "editor@wayfair.example",
        "promotions",
        True,
        0.0,
        0.0,
        10,
        ["Final hours: clearance sale", "Rugs up to 70% off", "New arrivals picked for you"],
    ),
    (
        "Uber Receipts",
        "noreply@uber.example",
        "updates",
        False,
        0.12,
        0.0,
        5,
        ["Your Tuesday evening trip", "Your Friday morning trip"],
    ),
]

DAYS = 60
COUNT = 460
FRESH_SECONDS = 36 * 3600


def build(store: Store, seed: int = 7) -> None:
    rng = random.Random(seed)
    now = int(time.time())
    weights = [persona[6] for persona in PERSONAS]
    messages = []

    for index in range(COUNT):
        persona = rng.choices(PERSONAS, weights)[0]
        name, addr, category, bulk, p_read, p_reply, _, subjects = persona

        ts = now - int(rng.random() ** 1.3 * DAYS * 86400)
        fresh = now - ts < FRESH_SECONDS
        read = not fresh and rng.random() < p_read
        replied = read and rng.random() < p_reply
        subject = rng.choice(subjects)

        labels = {f"CATEGORY_{category.upper()}"}

        # Old, read mail has mostly been archived; everything unread piles up in the inbox.
        if not read or rng.random() < 0.3:
            labels.add("INBOX")

        if not read:
            labels.add("UNREAD")

        if category == "personal" and rng.random() < 0.8:
            labels.add("IMPORTANT")

        if read and rng.random() < p_read * 0.06:
            labels.add("STARRED")

        thread_id = f"t{index}"

        messages.append(
            Message(
                id=f"m{index}",
                thread_id=thread_id,
                ts=ts,
                from_name=name,
                from_addr=addr,
                to_addrs=(ME,) if not bulk else (),
                cc_addrs=(),
                subject=subject,
                snippet=f"{subject}. Demo mail from {name}; nothing here left your machine.",
                labels=frozenset(labels),
                list_id=addr.rpartition("@")[2] if bulk else "",
                has_unsub=bulk,
            )
        )

        if replied:
            messages.append(
                Message(
                    id=f"s{index}",
                    thread_id=thread_id,
                    ts=ts + 1800,
                    from_name="Me",
                    from_addr=ME,
                    to_addrs=(addr,),
                    cc_addrs=(),
                    subject=f"Re: {subject}",
                    snippet="Sounds good.",
                    labels=frozenset({"SENT"}),
                    list_id="",
                    has_unsub=False,
                )
            )

    store.upsert_messages(messages)
    store.set_meta("me", ME)
    store.set_meta("source", "demo")
