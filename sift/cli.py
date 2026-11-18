"""sift: a Gmail TUI that learns what matters to you."""

from __future__ import annotations

import argparse
import sys

from . import demo, gmail
from .features import describe
from .mailbox import Mailbox
from .store import DATA_DIR, Store


def open_mailbox(use_demo: bool) -> Mailbox:
    store = Store(DATA_DIR / ("demo.db" if use_demo else "gmail.db"))

    if use_demo and not store.known_ids():
        demo.build(store)

    mailbox = Mailbox(store)
    mailbox.load()

    return mailbox


def run_sync(args: argparse.Namespace) -> int:
    store = Store(DATA_DIR / "gmail.db")

    def progress(done: int, total: int) -> None:
        print(f"\r  fetched {done}/{total}", end="", file=sys.stderr, flush=True)

    try:
        count = gmail.sync(store, days=args.days, limit=args.max, progress=progress)
    except gmail.GmailError as error:
        print(f"\n{error}", file=sys.stderr)
        return 1

    print(f"\nSynced {count} messages into {store.path}", file=sys.stderr)

    return 0


def run_stats(args: argparse.Namespace) -> int:
    """The same numbers the TUI shows, as text: what was learned and what it would hide."""
    box = open_mailbox(args.demo)
    report = box.report
    quality = "n/a" if report.holdout_auc is None else f"{report.holdout_auc:.1%}"

    print(f"messages: {len(box.incoming)} incoming, {len(box.focus())} in focus")
    print(f"signals:  {report.signals} ({report.explicit} taught by hand)")
    print(f"holdout:  AUC {quality} on the newest {report.holdout_size} labelled mails")

    print("\nstrongest beliefs:")
    weights = sorted(box.model.weights.items(), key=lambda item: item[1])
    weights = [item for item in weights if item[0] != "bias"]

    for feature, weight in weights[-6:][::-1] + weights[:6]:
        print(f"  {weight:+.2f}  {describe(feature)}  [{feature}]")

    print("\nwould suggest hiding:")

    for s in box.suggestions:
        print(
            f"  {s.name:<28} {s.count:>3} mails, ignored {s.ignored:>3}, score {s.mean_score:.0%}"
        )

    return 0


def run_tui(args: argparse.Namespace) -> int:
    from .app import SiftApp

    box = open_mailbox(args.demo)

    if not box.messages:
        print("No mail cached yet. Run `sift sync` first, or try `sift --demo`.", file=sys.stderr)
        return 1

    SiftApp(box, live=not args.demo).run()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="sift", description=__doc__)
    parser.add_argument("--demo", action="store_true", help="use a synthetic mailbox")
    parser.set_defaults(run=run_tui)

    commands = parser.add_subparsers()

    sync = commands.add_parser("sync", help="mirror recent Gmail into the local cache")
    sync.add_argument("--days", type=int, default=60)
    sync.add_argument("--max", type=int, default=800)
    sync.set_defaults(run=run_sync)

    stats = commands.add_parser("stats", help="print what sift has learned")
    stats.add_argument("--demo", action="store_true", default=argparse.SUPPRESS)
    stats.set_defaults(run=run_stats)

    args = parser.parse_args()

    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
