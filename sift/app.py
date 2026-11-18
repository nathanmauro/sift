"""The TUI: an inbox ranked by what you actually engage with, and a queue of things to hide."""

from __future__ import annotations

import time

from rich.console import Group
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Footer, Input, OptionList, Static
from textual.widgets.option_list import Option

from . import gmail
from .features import describe
from .mailbox import NOISE_THRESHOLD, NOW_THRESHOLD, Mailbox, Suggestion
from .store import Message

MODES = ["focus", "all", "suggest", "hidden"]
MODE_TITLES = {"focus": "Focus", "all": "All mail", "suggest": "Hide?", "hidden": "Hidden"}
SECTION_TITLES = {2: "NOW", 1: "LATER", 0: "PROBABLY NOISE"}

HOT = "#ff8a4c"
WARM = "#e0b656"
COOL = "#5c6773"
ACCENT = "#7dcfff"
GOOD = "#9ece6a"
BAD = "#f7768e"

METER_CELLS = 5


def heat(score: float) -> str:
    if score >= NOW_THRESHOLD:
        return HOT

    if score >= NOISE_THRESHOLD:
        return WARM

    return COOL


def meter(score: float) -> Text:
    filled = max(0, min(METER_CELLS, round(score * METER_CELLS)))
    text = Text("▰" * filled, style=heat(score))
    text.append("▱" * (METER_CELLS - filled), style="#3b4261")

    return text


def age(ts: int) -> str:
    seconds = max(0, time.time() - ts)

    if seconds < 3600:
        return f"{int(seconds // 60)}m"

    if seconds < 86400:
        return f"{int(seconds // 3600)}h"

    if seconds < 14 * 86400:
        return f"{int(seconds // 86400)}d"

    return time.strftime("%b %d", time.localtime(ts))


class SiftApp(App):
    TITLE = "sift"

    CSS = """
    Screen { background: #16161e; color: #c0caf5; }
    #top { height: 1; padding: 0 1; background: #1f2335; }
    #body { height: 1fr; }
    #list { width: 3fr; border: none; background: #16161e; padding: 0; scrollbar-size: 1 1; }
    #list > .option-list--option-highlighted { background: #283457; text-style: none; }
    #list > .option-list--option-disabled { color: #565f89; }
    #detail-wrap { width: 2fr; border-left: solid #292e42; padding: 0 2; }
    #search { display: none; height: 3; border: round #3b4261; background: #16161e; }
    #search.open { display: block; }
    #nudge { height: auto; max-height: 2; padding: 0 1; background: #1f2335; }
    Screen.reading #list { display: none; }
    Screen.reading #detail-wrap { width: 1fr; border-left: none; padding: 1 4; }
    """

    BINDINGS = [
        Binding("j", "cursor(1)", "down", show=False),
        Binding("k", "cursor(-1)", "up", show=False),
        Binding("enter", "open", "read"),
        Binding("escape", "close", "back", show=False),
        Binding("plus,equals_sign", "teach('up')", "matters"),
        Binding("minus", "teach('down')", "doesn't"),
        Binding("e", "done", "done"),
        Binding("s", "star", "star"),
        Binding("h", "hide_sender", "hide sender"),
        Binding("y", "answer(True)", "yes, hide", show=False),
        Binding("n", "answer(False)", "no, keep", show=False),
        Binding("u", "undo", "undo"),
        Binding("tab", "next_mode", "view"),
        Binding("1", "mode('focus')", "focus", show=False),
        Binding("2", "mode('all')", "all", show=False),
        Binding("3", "mode('suggest')", "suggestions", show=False),
        Binding("4", "mode('hidden')", "hidden", show=False),
        Binding("slash", "search", "search"),
        Binding("g", "sync", "sync"),
        Binding("q", "quit", "quit"),
    ]

    def __init__(self, mailbox: Mailbox, live: bool):
        super().__init__()

        self.mailbox = mailbox
        self.live = live
        self.mode = "focus"
        self.needle = ""
        self.undo_stack: list[tuple] = []
        self.reading_id: str | None = None
        self.reading_since = 0.0

    def compose(self) -> ComposeResult:
        yield Static(id="top")
        yield Input(
            placeholder="filter sender or subject, enter to keep, esc to clear", id="search"
        )

        with Horizontal(id="body"):
            yield OptionList(id="list")

            with VerticalScroll(id="detail-wrap"):
                yield Static(id="detail")

        yield Static(id="nudge")
        yield Footer()

    def on_mount(self) -> None:
        self.render_all()
        self.query_one("#list", OptionList).focus()

    # -- rendering -----------------------------------------------------------------------

    def render_all(self, keep: str | None = None) -> None:
        self.render_top()
        self.render_list(keep)
        self.render_nudge()

    def render_top(self) -> None:
        box = self.mailbox
        report = box.report
        text = Text()
        text.append(" sift ", style=f"bold #16161e on {ACCENT}")
        text.append("  ")

        counts = {
            "focus": len(box.focus()),
            "all": len(box.everything()),
            "suggest": len(box.suggestions),
            "hidden": len(box.hidden()),
        }

        for index, mode in enumerate(MODES, start=1):
            style = f"bold {ACCENT}" if mode == self.mode else "#565f89"
            text.append(f"{index} {MODE_TITLES[mode]} {counts[mode]}", style=style)
            text.append("   ")

        text.append(f"learned from {report.signals} signals", style="#565f89")

        if report.explicit:
            text.append(f" ({report.explicit} taught)", style="#565f89")

        if report.holdout_auc is not None:
            style = GOOD if report.holdout_auc >= 0.8 else WARM
            text.append("  ranks unseen mail right ", style="#565f89")
            text.append(f"{report.holdout_auc:.0%}", style=style)

        if not self.live:
            text.append("   DEMO", style=f"bold {WARM}")

        self.query_one("#top", Static).update(text)

    def visible_messages(self) -> list[Message]:
        box = self.mailbox
        rows = {"focus": box.focus, "all": box.everything, "hidden": box.hidden}[self.mode]()
        needle = self.needle.lower()

        if not needle:
            return rows

        return [m for m in rows if needle in m.sender.lower() or needle in m.subject.lower()]

    def render_list(self, keep: str | None = None) -> None:
        options = self.query_one("#list", OptionList)
        previous = options.highlighted or 0
        options.clear_options()

        if self.mode == "suggest":
            built = [
                Option(self.suggestion_row(s), id=f"sug:{s.addr}") for s in self.mailbox.suggestions
            ]
        else:
            built = self.message_options()

        if not built:
            empty = {
                "suggest": "Nothing to suggest. Sift proposes a sender once you ignore it enough.",
                "hidden": "Nothing hidden yet.",
            }.get(self.mode, "Nothing here.")
            built = [Option(Text(f"\n  {empty}", style="#565f89"), disabled=True)]

        options.add_options(built)

        ids = [option.id for option in built]
        target = ids.index(keep) if keep in ids else min(previous, len(built) - 1)

        # Land on a real row: section headers are disabled and can't hold the cursor.
        while target < len(built) - 1 and built[target].disabled:
            target += 1

        options.highlighted = target if not built[target].disabled else None

        if options.highlighted is None:
            self.query_one("#detail", Static).update("")

    def message_options(self) -> list[Option]:
        built = []
        section = None

        for msg in self.visible_messages():
            current = self.mailbox.section(msg)

            if self.mode == "focus" and current != section:
                section = current
                title = Text(f" {SECTION_TITLES[current]}", style=f"bold {heat(current / 2)}")
                built.append(Option(title, disabled=True))

            built.append(Option(self.message_row(msg), id=msg.id))

        return built

    def message_row(self, msg: Message) -> Table:
        box = self.mailbox
        local = box.state.get(msg.id)
        unread = "UNREAD" in msg.labels and not (local and local.opened)
        starred = "STARRED" in msg.labels or bool(local and local.starred)

        sender = Text(msg.sender, style="bold #c0caf5" if unread else "#9aa5ce")

        if local and local.taught is not None:
            mark = ("▲", GOOD) if local.taught else ("▼", BAD)
            sender = Text.assemble(mark, " ", sender)

        subject = Text()

        if starred:
            subject.append("★ ", style=WARM)

        subject.append(msg.subject, style="#c0caf5" if unread else "#787c99")
        subject.append(f"  {msg.snippet}", style="#414868")

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(width=METER_CELLS)
        grid.add_column(width=22, no_wrap=True, overflow="ellipsis")
        grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        grid.add_column(width=6, justify="right")
        grid.add_row(meter(box.scores[msg.id]), sender, subject, Text(age(msg.ts), style="#565f89"))

        return grid

    def suggestion_row(self, suggestion: Suggestion) -> Table:
        evidence = Text(
            f"{suggestion.count} mails, you ignored {suggestion.ignored}", style="#9aa5ce"
        )

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(width=METER_CELLS)
        grid.add_column(width=26, no_wrap=True, overflow="ellipsis")
        grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        grid.add_row(meter(suggestion.mean_score), Text(suggestion.name, style="bold"), evidence)

        return grid

    def render_nudge(self) -> None:
        nudge = self.query_one("#nudge", Static)
        top = self.top_suggestion()

        if top is None:
            nudge.display = False
            return
        text = Text()
        text.append(" hide? ", style=f"bold #16161e on {WARM}")
        text.append(f"  {top.name}", style="bold")
        text.append(f"  {top.count} mails, you ignored {top.ignored}.  ", style="#9aa5ce")
        text.append("y", style=f"bold {GOOD}")
        text.append(" hide   ", style="#9aa5ce")
        text.append("n", style=f"bold {BAD}")
        text.append(" keep   ", style="#9aa5ce")

        more = len(self.mailbox.suggestions) - 1

        if more > 0:
            text.append(f"3 to see {more} more", style="#565f89")

        nudge.display = True
        nudge.update(text)

    def render_detail(self, option_id: str | None) -> None:
        detail = self.query_one("#detail", Static)

        if option_id is None:
            detail.update("")
        elif option_id.startswith("sug:"):
            detail.update(self.suggestion_detail(option_id[4:]))
        else:
            detail.update(self.message_detail(self.mailbox.by_id[option_id]))

    def message_detail(self, msg: Message) -> Group:
        box = self.mailbox
        score = box.scores[msg.id]

        head = Text()
        head.append(f"{msg.subject}\n", style="bold #c0caf5")
        head.append(f"{msg.sender} ", style=ACCENT)
        head.append(f"<{msg.from_addr}>  {age(msg.ts)} ago\n\n", style="#565f89")
        head.append_text(meter(score))
        head.append(f"  {score:.0%} likely to matter", style=heat(score))

        why = Text()

        for feature, weight in box.model.explain(box.feats[msg.id]):
            sign, style = ("+", GOOD) if weight > 0 else ("−", BAD)
            why.append(f"\n {sign} ", style=f"bold {style}")
            why.append(describe(feature), style="#9aa5ce")

        if not why:
            why.append("\n no strong evidence either way yet", style="#565f89")

        reading = self.reading_id == msg.id
        body = msg.body if reading and msg.body else msg.snippet
        hint = "" if reading else "\n\nenter to read"

        return Group(
            head,
            why,
            Text(""),
            Rule(style="#292e42"),
            Text(body, style="#a9b1d6"),
            Text(hint, style="#565f89"),
        )

    def suggestion_detail(self, addr: str) -> Group:
        suggestion = next((s for s in self.mailbox.suggestions if s.addr == addr), None)

        if suggestion is None:
            return Group()
        head = Text()
        head.append(f"{suggestion.name}\n", style="bold #c0caf5")
        head.append(f"<{suggestion.addr}>\n\n", style="#565f89")
        head.append(
            f"{suggestion.count} mails. You ignored {suggestion.ignored} of them.\n",
            style="#9aa5ce",
        )
        head.append_text(meter(suggestion.mean_score))
        head.append(f"  {suggestion.mean_score:.0%} likely to matter\n", style=COOL)

        samples = Text("\nWhat they send:\n", style="#565f89")

        for subject in suggestion.samples:
            samples.append(f"  {subject}\n", style="#787c99")

        actions = Text.assemble(
            ("\ny", f"bold {GOOD}"),
            (" hide this sender (local only, undo with u)\n", "#9aa5ce"),
            ("n", f"bold {BAD}"),
            (" keep, and stop asking", "#9aa5ce"),
        )

        return Group(head, samples, actions)

    # -- selection -----------------------------------------------------------------------

    def current_id(self) -> str | None:
        options = self.query_one("#list", OptionList)

        if options.highlighted is None:
            return None

        return options.get_option_at_index(options.highlighted).id

    def current_message(self) -> Message | None:
        if self.reading_id:
            return self.mailbox.by_id[self.reading_id]

        option_id = self.current_id()

        if option_id is None or option_id.startswith("sug:"):
            return None

        return self.mailbox.by_id[option_id]

    def next_id(self) -> str | None:
        """The row that should take the cursor once the current one leaves the list."""
        options = self.query_one("#list", OptionList)
        index = options.highlighted

        if index is None:
            return None

        for candidate in (index + 1, index - 1):
            if 0 <= candidate < options.option_count:
                option = options.get_option_at_index(candidate)

                if not option.disabled:
                    return option.id

        return None

    def top_suggestion(self) -> Suggestion | None:
        suggestions = self.mailbox.suggestions

        if not suggestions:
            return None

        option_id = self.current_id()

        if self.mode == "suggest" and option_id:
            return next((s for s in suggestions if s.addr == option_id[4:]), suggestions[0])

        return suggestions[0]

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.render_detail(event.option.id)

        if self.mode == "suggest":
            self.render_nudge()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.action_open()

    # -- actions -------------------------------------------------------------------------

    def learn(self, keep: str | None) -> None:
        self.mailbox.refresh()
        self.render_all(keep)
        self.render_detail(self.current_id())

    def action_cursor(self, delta: int) -> None:
        options = self.query_one("#list", OptionList)

        if delta > 0:
            options.action_cursor_down()
        else:
            options.action_cursor_up()

    def action_teach(self, direction: str) -> None:
        msg = self.current_message()

        if msg is None:
            return

        event_id = self.mailbox.store.add_event(msg.id, direction)
        self.undo_stack.append(("events", [event_id]))

        before = self.mailbox.scores[msg.id]
        self.learn(msg.id)
        after = self.mailbox.scores[msg.id]

        meaning = "matters" if direction == "up" else "doesn't matter"
        self.notify(f"{msg.sender}: {before:.0%} → {after:.0%}", title=f"Learned: {meaning}")

    def action_done(self) -> None:
        msg = self.current_message()

        if msg is None:
            return

        keep = self.next_id()
        self.close_reader()

        event_id = self.mailbox.store.add_event(msg.id, "done")
        self.undo_stack.append(("events", [event_id]))
        self.learn(keep)

    def action_star(self) -> None:
        msg = self.current_message()

        if msg is None:
            return

        event_id = self.mailbox.store.add_event(msg.id, "star")
        self.undo_stack.append(("events", [event_id]))
        self.learn(msg.id)

    def action_hide_sender(self) -> None:
        msg = self.current_message()

        if msg is None:
            return

        if self.mode == "hidden":
            self.mailbox.store.delete_rule("hide", msg.from_addr)
            self.undo_stack.append(("unrule", "hide", msg.from_addr))
            self.learn(self.next_id())
            self.notify(f"{msg.sender} is back in your inbox", title="Unhidden")
            return

        keep = self.next_id()
        self.close_reader()
        self.hide(msg.from_addr, msg.sender, keep)

    def hide(self, addr: str, name: str, keep: str | None) -> None:
        count = self.mailbox.sender_count(addr)

        self.mailbox.store.add_rule("hide", addr)
        self.undo_stack.append(("rule", "hide", addr))
        self.learn(keep)
        self.notify(f"{count} mails from {name} moved to Hidden. u to undo", title="Hidden")

    def action_answer(self, accept: bool) -> None:
        suggestion = self.top_suggestion()

        if suggestion is None:
            return

        keep = self.next_id() if self.mode == "suggest" else self.current_id()

        if accept:
            self.hide(suggestion.addr, suggestion.name, keep)
            return

        self.mailbox.store.add_rule("keep", suggestion.addr)
        self.undo_stack.append(("rule", "keep", suggestion.addr))
        self.learn(keep)
        self.notify(f"Won't suggest hiding {suggestion.name} again", title="Kept")

    def action_undo(self) -> None:
        if not self.undo_stack:
            self.notify("Nothing to undo")
            return

        entry = self.undo_stack.pop()
        store = self.mailbox.store

        if entry[0] == "events":
            store.delete_events(entry[1])
        elif entry[0] == "rule":
            store.delete_rule(entry[1], entry[2])
        else:
            store.add_rule(entry[1], entry[2])

        self.learn(self.current_id())
        self.notify("Undone")

    def action_mode(self, mode: str) -> None:
        self.close_reader()
        self.mode = mode
        self.render_all()
        self.render_detail(self.current_id())

    def action_next_mode(self) -> None:
        index = MODES.index(self.mode)
        self.action_mode(MODES[(index + 1) % len(MODES)])

    # -- reading -------------------------------------------------------------------------

    def action_open(self) -> None:
        msg = self.current_message()

        if msg is None or self.reading_id:
            return

        self.reading_id = msg.id
        self.reading_since = time.monotonic()
        self.screen.add_class("reading")
        self.render_detail(msg.id)

        if self.live and msg.body is None:
            self.load_body(msg.id)

    @work(thread=True)
    def load_body(self, msg_id: str) -> None:
        try:
            body = gmail.fetch_body(msg_id)
        except gmail.GmailError as error:
            body = f"Could not load the body: {error}"

        self.call_from_thread(self.show_body, msg_id, body)

    def show_body(self, msg_id: str, body: str) -> None:
        self.mailbox.store.set_body(msg_id, body)
        self.mailbox.load()

        if self.reading_id == msg_id:
            self.render_detail(msg_id)

    def close_reader(self) -> bool:
        if self.reading_id is None:
            return False

        dwell = time.monotonic() - self.reading_since
        event_id = self.mailbox.store.add_event(self.reading_id, "open", dwell)
        self.undo_stack.append(("events", [event_id]))

        self.reading_id = None
        self.screen.remove_class("reading")

        return True

    def action_close(self) -> None:
        search = self.query_one("#search", Input)

        if search.has_class("open"):
            search.value = ""
            self.end_search()
            return

        msg = self.current_message()

        if self.close_reader():
            self.learn(msg.id)

    # -- search and sync -----------------------------------------------------------------

    def action_search(self) -> None:
        search = self.query_one("#search", Input)
        search.add_class("open")
        search.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        self.needle = event.value
        self.render_list()
        self.render_detail(self.current_id())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.end_search()

    def end_search(self) -> None:
        search = self.query_one("#search", Input)

        if not search.value:
            search.remove_class("open")

        self.query_one("#list", OptionList).focus()

    def action_sync(self) -> None:
        if not self.live:
            self.notify("Demo mailbox: nothing to sync")
            return

        self.notify("Syncing with Gmail…")
        self.run_sync()

    @work(thread=True, exclusive=True)
    def run_sync(self) -> None:
        try:
            count = gmail.sync(self.mailbox.store)
        except gmail.GmailError as error:
            self.call_from_thread(self.notify, str(error), severity="error", timeout=12)
            return

        self.call_from_thread(self.after_sync, count)

    def after_sync(self, count: int) -> None:
        self.mailbox.load()
        self.render_all(self.current_id())
        self.notify(f"Synced {count} messages")
