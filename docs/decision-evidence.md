# Quote a past approval or withdrawal

When the current rule says `Use Python 3.14`, a user might ask what they
withdrew about 3.13. The governing log may retain only `Withdraw 3.13`.
To quote the qualification, the host needs the separately archived **user
original** and a reviewed SHA-256 for that whole original, not the proposal
or a digest computed from the archive at lookup time.

Suppose the `release` project adopted 3.13 at revision 1, revoked it at 2
and adopted 3.14 at 3. The withdrawal was recorded at `[0, 13)` in the
original shown here. This example assumes both existing databases and uses
the reviewed text to supply the digest:

```python
from dataclasses import asdict
from hashlib import sha256
import json

from plaino.decision_evidence import quote_decision
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

reviewed = b"Withdraw 3.13 for staging only.\r\nThe build pipeline remains unchanged.\r\n"
rules = GoverningStore("rules.sqlite", read_only=True)
archive = EvidenceStore("archive.sqlite", allowed_scopes=["release"])
citation = quote_decision(
    rules, archive, scope="release", revision=2, key="python", action="revoke",
    expected_sha256=sha256(reviewed).hexdigest(), start_line=1, end_line=1,
    max_selected_bytes=33,
)
quote = citation.original
assert quote.text == "Withdraw 3.13 for staging only.\r\n"
pin = json.dumps({**asdict(quote.source), "start": quote.start, "end": quote.end})
```

`DecisionCitation` is immutable. It identifies the literal project scope,
positive change revision, instruction key and action (`adopt` or `revoke`).
`decision` is the recorded passage; `original` is the containing passage
`[0, 33)`, not the entire record. Both retain the same user source, including
its own key and opaque revision. Revocations remain citable even when
`instruction_origin` returns `None` at that revision.

Lines are one-based and inclusive; CR, LF and CRLF terminators are preserved.
Offsets are half-open Python character positions. The byte allowance applies
to the selected UTF-8 text; the lowercase SHA-256 covers the complete UTF-8
original. A different occurrence, partial interval or disagreement at the
recorded offsets raises `ValueError`. Store failures such as unavailable
history, denied scope, missing or stale evidence, invalid bounds and overflow
propagate without a partial result. Stop before submission and check the
recorded action, archive identity, reviewed digest and selected lines.

## Deliberate submission

Reading does not adopt, revoke, archive, grant permission or send anything.
`load_revision` and `select_lines` use independent snapshots, not a joint
transaction. The archive constructor can initialize a database; open a known
existing archive. The line selection itself opens a read-only connection.

On explicit submission, add these arguments to a configured CLI chat command
as separate argument values (pass `pin` as one JSON string):

```python
args = ["--durable-stream", "--state", "chat.sqlite", "--session-id", "later",
        "--governing-state", "rules.sqlite", "--project-scope", "release",
        "--evidence-archive", "archive.sqlite", "--evidence-scope", quote.source.scope,
        "--archive-evidence", pin, "What did I withdraw?"]
```

Keep the selected archive stable through CLI reacquisition, for example by
using a host-controlled snapshot. The CLI reads the source and interval again;
it does **not** verify the remembered decision digest. It loads current rules
separately for the prompt. A Python host preparing its own request should
likewise call `rules.load("release")` and use the quote as evidence, never as
the current instruction.
