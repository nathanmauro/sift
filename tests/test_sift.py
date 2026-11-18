import pytest
from sift import demo
from sift.app import SiftApp
from sift.mailbox import Mailbox
from sift.model import Model
from sift.store import Store


@pytest.fixture
def box(tmp_path):
    store = Store(tmp_path / "demo.db")
    demo.build(store)

    mailbox = Mailbox(store)
    mailbox.load()

    return mailbox


def test_model_learns_a_separable_pattern():
    examples = [(["bias", "from:boss"], 1.0, 1.0), (["bias", "from:spam"], 0.0, 1.0)] * 10

    model = Model()
    model.fit(examples)

    assert model.score(["bias", "from:boss"]) > 0.8
    assert model.score(["bias", "from:spam"]) < 0.2


def test_past_behaviour_ranks_future_mail(box):
    assert box.report.holdout_auc > 0.85


def test_suggests_hiding_ignored_senders_but_never_correspondents(box):
    suggested = {s.addr for s in box.suggestions}

    assert "no-reply@doordash.example" in suggested
    assert "maya.patel@example.com" not in suggested
    assert not suggested & box.ctx.wrote_to


def test_teaching_one_mail_moves_the_sender(box):
    noise = next(m for m in box.focus() if m.from_addr == "editor@wayfair.example")
    sibling = next(m for m in box.focus() if m.from_addr == noise.from_addr and m.id != noise.id)
    before = box.scores[sibling.id]

    for msg in [m for m in box.incoming if m.from_addr == noise.from_addr][:6]:
        box.store.add_event(msg.id, "up")

    box.refresh()

    assert box.scores[sibling.id] > before + 0.2


def test_hiding_a_sender_empties_it_from_focus(box):
    box.store.add_rule("hide", "no-reply@doordash.example")
    box.refresh()

    assert all(m.from_addr != "no-reply@doordash.example" for m in box.focus())
    assert box.hidden()


async def test_tui_triage_flow(box, tmp_path):
    app = SiftApp(box, live=False)

    async with app.run_test(size=(140, 40)) as pilot:
        focus_before = len(box.focus())
        first = app.current_message()
        assert first is not None

        await pilot.press("j", "minus")
        assert box.report.explicit == 1

        await pilot.press("e")
        assert len(box.focus()) == focus_before - 1

        top = box.suggestions[0].addr
        await pilot.press("y")
        assert top in box.hidden_senders

        await pilot.press("u")
        assert top not in box.hidden_senders

        await pilot.press("3")
        assert app.current_id().startswith("sug:")

        await pilot.press("n", "1", "enter")
        assert app.reading_id is not None

        await pilot.press("escape", "slash", "m", "a", "y", "a", "enter")
        assert all("maya" in m.sender.lower() for m in app.visible_messages())

        await pilot.press("escape")
        app.save_screenshot(str(tmp_path / "sift.svg"))
