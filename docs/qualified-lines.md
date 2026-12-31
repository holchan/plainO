# Qualified historical lines

`plaino.qualified_lines.QualifiedLineIndex` is an explicit, replaceable
retrieval provider for a narrow archive task: find a literal query on the same
physical line as every configured literal qualifier. It does not infer
qualifiers, normalize text, rank by meaning, or read an archive itself.

Use a nonempty tuple of distinct, nonblank strings (default maximum 64,
4096 UTF-8 bytes total). Neither the query nor a qualifier may contain CR
or LF. Order does not matter; spaces and punctuation do. The index
keeps each qualifying line once, including its original CRLF, LF or lone CR
if present. U+2028 is ordinary content. Inspect neighboring lines separately
if a qualification might extend beyond the selected line.

Matching is case-sensitive by default. Set `ignore_case=True` on the index
to compare the query and **every** qualifier with Unicode `casefold()` before
spending a candidate. Both ends must fall on original character boundaries:
`STRASSE` matches `Straße`, but `s` cannot match half of `ß`. This keyword
accepts only booleans. It does not normalize Unicode, change source identities,
loosen role or revision checks, or alter the text charged to the byte budget.

Source scope, key, revision and role filters compare literal Unicode values
before the candidate cap, in both matching modes. Host `str` subclasses may
customize equality, hashing or display without making `R1` eligible for an `r1`
pin. One shared index can serve different pins without caller coercion or a
per-selection rebuild. A missing literal revision returns no claim; acquisition
does not substitute another revision, widen limits, send work or adopt a rule.

Rebuild owns acquired readers through cancellation and cleanup. If cancellation
arrives while a reader opens, it closes once without pulling a record; the prior
index survives. A close failure remains chained to the cancellation exception.

## Find and inspect

With plainO installed, run this Python example in an empty working directory.
It creates a synthetic archive, then reopens it and searches without sending.

```python
from dataclasses import asdict, replace
import json
from plaino import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.qualified_lines import QualifiedLineIndex
from plaino.retrieval import RetrievalLimits, RetrievalQuery, retrieve

old_source = Source("old-chat", "plan", "r1", "user")
text = ("CI: docs only.\r\nDocs use Python 3.13.\r\n"
        "ci: pin PYTHON 3.13 until Friday.\r\n")
archive = "originals.sqlite"
scopes = ("old-chat",)
EvidenceStore(archive, allowed_scopes=scopes).archive([Record(old_source, text)])
store = EvidenceStore(archive, allowed_scopes=scopes)
records = (store.get(old_source),)
limits = RetrievalLimits(1, 512, 1, 1, 35)
index = QualifiedLineIndex(("CI",), ignore_case=True)
index.rebuild(records, limits=limits)
query = RetrievalQuery("Python 3.13", scopes, "pinned", limits, (old_source,), ("user",))
result = retrieve(records, query, index)
hit, = result.hits
line = hit.passage
print(line.source, line.start, line.end, repr(line.text), hit.sha256)
assert (line.start, line.end, result.metrics.context_bytes) == (39, 74, 35)
short = replace(query, limits=replace(limits, max_context_bytes=34))
assert retrieve(records, short, index).metrics.context_omissions == 1
selection = {**asdict(line.source), "start": line.start, "end": line.end}
print(json.dumps(selection))
```

`LiteralIndex(unit="line")` would spend the only candidate on the docs
line `[16,39)`. Here the qualifiers, query, scopes, roles and revision policy
all apply before that cutoff. The index offers claims in source and range
order. `retrieve` checks the whole original's digest and admits complete
ranges. At 34 bytes it omits the entire line, including its CRLF, rather than
truncating it. Offsets count characters, not bytes. Rebuild after changes:
even a change after the selected line makes the old digest stale.

For cooperative cancellation, bind a `CancellationToken` to the index and
pass the same token to `retrieve`. It does not forward tokens to custom
providers. Direct `rebuild` and `search` calls accept a per-call override;
explicit `None` disables the default. A failed rebuild preserves the prior index.

## Send deliberately

Continue in Python only when ready to send. Supply an existing governed
`rules.sqlite` with the corrected `Use Python 3.14` rule adopted for `catalogue`
([governing state](governing-state.md)), and configure `OPENAI_API_KEY`,
`OPENAI_BASE_URL` and `OPENAI_MODEL` for an authorized Responses endpoint.
These commands make two requests. Passing JSON as one argument avoids shell
quoting problems.

```python
import os, subprocess, sys

chat = [sys.executable, "-B", "-m", "plaino.cli", "--durable-stream",
        "--state", "session.sqlite", "--session-id", "returning",
        "--governing-state", "rules.sqlite", "--project-scope", "catalogue",
        "--base-url", os.environ["OPENAI_BASE_URL"], "--model", os.environ["OPENAI_MODEL"]]
subprocess.run([*chat, "--evidence-archive", archive, "--evidence-scope", line.source.scope,
                "--archive-evidence", json.dumps(selection), "--max-evidence-bytes", "35",
                "Historical target?"], check=True)
subprocess.run([*chat, "Current target?"], check=True)
```

The CLI reacquires the line by immutable source and offsets, not by pasted
text. Only the current rule governs. The next request includes ordinary
published chat history, not the evidence envelope. For a local demonstration
using scripted loopback replies, run `python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_qualified_lines.py::test_installed_caseless_qualified_line_in_governed_chat`
from the checkout with the test and build dependencies installed.

To reproduce the shared-index revision-pin correction from an isolated installed
wheel, run from the checkout with the same dependencies:

```sh
python -B -W error -m pytest -p no:cacheprovider -q -s -o pythonpath=src tests/test_qualified_lines.py::test_installed_reopened_chat_keeps_qualified_revision_pin
```

This starts a saved conversation under Python 3.13, adopts Python 3.14, and
deliberately sends only the literal `r1` CI line within one candidate and 35
original bytes. Reopening without selection retains published history without
reinjecting evidence. Scripted loopback replies establish protocol, selection
and persistence, not real-model competence or live-provider behavior.
