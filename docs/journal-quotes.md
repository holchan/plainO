# Quote one speaker from a saved chat

Use `plaino.journal_memory.acquire_journal_messages` when you can open the
original `TurnStore` and want only selected messages in an `EvidenceStore`.
It does not export a transcript, stage the outer publication, change the
journal, adopt a rule, search, or send a request.

For example, suppose the first durable turn in `old` began with
`Use Python 3.13`. Review the exact row and the positions inside it locally:

```python
from hashlib import sha256
import json

from plaino.evidence_store import EvidenceStore
from plaino.journal_memory import acquire_journal_messages
from plaino.store import TurnStore

with TurnStore("chat.sqlite", read_only=True) as journal:
    row, = journal.message_page("old", after_id=0, upper_id=1, limit=1,
                                max_bytes=65536)["rows"]
receipt = row["content"]
reviewed = sha256(receipt.encode("utf-8")).hexdigest()
for index, message in enumerate(json.loads(receipt)["messages"]):
    print(index, message["role"], repr(message["content"]))
```

The outer `assistant` row contains the whole publication. Its positive ID is
a journal position, not the turn number within a session. Retain the session,
ID and lowercase digest from review. After choosing user index `0`, reopen
the same journal and pass that pin, not a freshly computed replacement:

```python
from dataclasses import asdict

quotes = EvidenceStore("quotes.sqlite", allowed_scopes=("old",))
with TurnStore("chat.sqlite", read_only=True) as journal:
    pin, = acquire_journal_messages(
        journal, quotes, session_id="old", message_id=row["id"],
        expected_receipt_sha256=reviewed, indexes=(0,),
        max_page_bytes=65536, max_messages=1, max_selected_bytes=15,
    )
print(json.dumps({**asdict(pin), "start": 0, "end": 15}))
```

The operation reads the selected outer receipt **in full**. `max_page_bytes`
counts the complete compact UTF-8 JSON row, including escaping. The digest
covers the exact UTF-8 content string, not reserialized JSON. Even an edit to
an excluded reply invalidates the pin. A digest detects changes relative to
your review; it does not authenticate the receipt or its speakers.

Use the exact session ID from the journal. Acquisition rejects U+FFFE and
U+FFFF anywhere in a session ID before lookup, regardless of journal encoding.
SQLite can replace them with U+FFFD in UTF-16 journals, matching a different
session. A literal U+FFFD remains valid. Acquisition requires `message_id`
as the sole primary key of `messages`. In the same read snapshot as the
page, it reads the owner's stored `TEXT` bytes and compares them in Python
with the literal ID encoded as the journal's UTF-8, UTF-16LE or UTF-16BE.
It neither binds the ID as a byte parameter nor changes the host's SQLite
adapters. A case-insensitive page match alone cannot authorize a quote:
`CI` and `ci` remain distinct even with `COLLATE NOCASE`.

If a reviewed row is reported as not found in `CI`, check its stored owner
and position in the original journal. A valid digest for a row owned by `ci`
cannot make it a `CI` quote. Reselect the literal `CI` row, review its full
receipt and speaker indexes, then pin that row's ID and digest together.
If the receipt changed, review it again instead of silently refreshing the digest.

Supply nonnegative integer limits and a tuple of distinct zero-based indexes.
`max_messages` bounds their count; `max_selected_bytes` bounds the sum of the
decoded UTF-8 bodies. Pins follow selection order and keep the literal roles,
body hashes and keys `published/1:message:<id>:<receipt-sha256>:<index>`.
An exact repeat adds no rows. A denied scope, missing position, invalid
receipt, stale pin, over-budget selection or archive conflict writes no
prefix. Review the original again before changing a pin.

For a new governed durable CLI chat, pass the printed JSON as one
`--archive-evidence` argument with `--evidence-archive quotes.sqlite` and
`--evidence-scope old`. The half-open range `[0,15)` uses character offsets.
Only the old user's words become evidence; an adopted `Use Python 3.14`
correction in the current project remains the instruction.
