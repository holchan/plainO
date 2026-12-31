# Quote a past approval or withdrawal

When the current rule says `Use Python 3.14`, a user might ask what they
withdrew about 3.13. The governing log may retain only `Withdraw 3.13`.
To quote the qualification, the host needs the separately archived **user
original** and a reviewed SHA-256 for that whole original, not the proposal
or a digest computed from the archive at lookup time.

Suppose the `release` project adopted 3.13 at revision 1, revoked it at 2
and adopted 3.14 at 3. The withdrawal was recorded at `[43, 56)` in a
97-byte line. Quote just the final clause, not the draft or appendix.
This example assumes both existing databases and uses the reviewed text
to supply the digest:

```python
from dataclasses import asdict
from hashlib import sha256
import json

from plaino.decision_evidence import quote_decision
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

reviewed = (b"Draft: Withdraw 3.13 for docs only. Final: Withdraw 3.13 for staging only. "
            b"Internal appendix: 42.")
rules = GoverningStore("rules.sqlite", read_only=True)
archive = EvidenceStore("archive.sqlite", allowed_scopes=["release"])
citation = quote_decision(
    rules, archive, scope="release", revision=2, key="python", action="revoke",
    expected_sha256=sha256(reviewed).hexdigest(), start=43, end=74,
    max_selected_bytes=31,
)
quote = citation.original
assert quote.text == "Withdraw 3.13 for staging only."
pin = json.dumps({**asdict(quote.source), "start": quote.start, "end": quote.end})
```

`DecisionCitation` is immutable. It identifies the literal project scope,
positive change revision, instruction key and action (`adopt` or `revoke`).
`decision` is the recorded passage; `original` is the containing passage
`[43, 74)`, not the entire record. Both retain the same user source, including
its own key and opaque revision. Revocations remain citable even when
`instruction_origin` returns `None` at that revision.

Supply exactly one complete pair of integer bounds (not booleans):

- `start` and `end` select zero-based Python Unicode characters, including
  `start` and excluding `end`. The draft `[7, 35)` fails even though it
  contains the same words. The recorded occurrence must be inside the quote.
- `start_line` and `end_line` select one-based inclusive physical lines,
  preserving CR, LF and CRLF. For example, a 31-byte clause on its own line
  followed by CRLF costs 33 bytes with `start_line=1, end_line=1`.

Both modes return absolute half-open character offsets. `max_selected_bytes`
must be a nonnegative integer, not `None` or a boolean. It limits selected
UTF-8 bytes, not the scan: the lowercase SHA-256 covers the complete original,
including unselected text. A changed suffix raises `StaleSourceError` even
if the clause is intact. A different occurrence, partial interval or text
disagreement at the recorded offsets raises `ValueError`. Failures such as unavailable
history, denied scope, missing or stale evidence, invalid bounds and overflow
propagate without a partial result. Stop before submission and check the
recorded action, archive identity, reviewed digest and bounds.

## Deliberate submission

Reading does not adopt, revoke, archive, grant permission or send anything.
The governing read (`load_revision`) and archive read (`select` or `select_lines`)
use independent snapshots, not a joint transaction. The archive constructor
can initialize a database; open a known
existing archive. Both digest-checked selections open read-only connections.

On explicit submission, add these arguments to a configured CLI chat command
as separate argument values (pass `pin` as one JSON string):

```python
args = ["--durable-stream", "--state", "chat.sqlite", "--session-id", "later",
        "--governing-state", "rules.sqlite", "--project-scope", "release",
        "--evidence-archive", "archive.sqlite", "--evidence-scope", quote.source.scope,
        "--archive-evidence", pin, "--max-evidence-bytes", "31", "What did I withdraw?"]
```

Keep the selected archive stable through CLI reacquisition, for example by
using a host-controlled snapshot. The CLI reads the source and interval again;
it does **not** verify the remembered decision digest. It loads current rules
separately for the prompt. A Python host preparing its own request should
likewise call `rules.load("release")` and use the quote as evidence, never as
the current instruction.
