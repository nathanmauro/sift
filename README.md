# sift

A Gmail TUI that learns what matters to you from how you already treat your mail, ranks the
inbox by it, and proposes senders to hide.

Proof of concept. It only reads Gmail: done, star, hide and teach are stored locally.

## Run

```sh
uv run sift --demo        # synthetic mailbox, nothing leaves the machine
uv run sift sync          # copy up to 800 mails from the last 60 days, through the gws CLI
uv run sift               # triage your real mail
uv run sift stats         # what it learned and what it would hide, as text
uv run pytest
```

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). The demo needs nothing else.

For real mail, install [gws](https://github.com/googleworkspace/cli) and sign it in with the
`gmail.readonly` scope. That is the only scope sift needs. If gws doesn't have it yet, sift prints a
login command that also asks for Calendar, Docs, Drive, Tasks and Gmail compose. Trim that list
before you run it.

`sift sync --days N --max N` changes how much it copies. The copy is an unencrypted SQLite file at
`~/.local/share/sift/gmail.db`.

## How it learns

Every mail becomes sparse features (sender, domain, Gmail category, bulk markers, whether you
have written to the sender, subject words). Your behaviour becomes labels, strongest first:

| Signal                      | Meaning       | Weight |
| --------------------------- | ------------- | ------ |
| `+` / `-` in the TUI        | explicit      | 4      |
| you replied, or starred it  | engaged       | 3      |
| you hid the sender          | ignored       | 2      |
| opened for 2s or more       | engaged       | 1      |
| marked done without opening | ignored       | 1      |
| still unread after two days | ignored       | 1      |
| read in Gmail               | engaged, weak | 0.5    |

A logistic regression retrains from scratch on every action, so one keystroke re-ranks the
inbox. The header shows how well mail from the past ranks the newest fifth it never saw.

A sender is proposed for hiding when it has sent at least 4 mails, scores under 30%, you
skipped at least 80% of them, and you have never written to it.

## Layout

- `sift/mailbox.py` behaviour to labels, training, hide suggestions
- `sift/model.py`, `sift/features.py` the model and what it sees
- `sift/gmail.py` read-only transport over `gws`
- `sift/app.py` the Textual UI
- `sift/demo.py` synthetic mailbox with a known ground truth
