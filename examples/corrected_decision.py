"""See what a later decision changes in a request, without replaying the archive.

With plainO installed, use a fresh directory for this synthetic example:
    python -B examples/corrected_decision.py --state-dir PATH init
    python -B examples/corrected_decision.py --state-dir PATH ask
    python -B examples/corrected_decision.py --state-dir PATH correct
    python -B examples/corrected_decision.py --state-dir PATH ask
    python -B examples/corrected_decision.py --state-dir PATH ask --quote --compare
    python -B examples/corrected_decision.py --state-dir PATH revoke
    python -B examples/corrected_decision.py --state-dir PATH ask --quote

The catalogue first considers hosted storage without adopting it. Only `correct`
explicitly adopts offline storage. The lab adopts hosted storage under the same
instruction key, independently. Revocation does not activate the old suggestion.

`ask` writes the actual ResponsesClient request body to request.json. Only
`--quote` adds the old suggestion and cited decisions as evidence. `--compare`
separately captures a full-history-request.json for the same project and prompt.
Both use offline scripted HTTP, not a socket, credential or live model. The
counts are UTF-8 body bytes, not tokens or evidence of model behavior.

The host still owns authenticating explicit decisions, choosing scopes, reviewed
original digests, citation revisions/ranges, budgets, and deliberate submission.
This single-writer example has no joint archive/authority transaction or recovery
protocol for interrupted setup. Use a new directory to start over. Concurrent
hosts must serialize decisions and recheck authority before consequences.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPResponse
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from plaino.authority import propose
from plaino.context import Record, Source, assemble, select
from plaino.context_request import prepare_context_request
from plaino.decision_evidence import quote_decision
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient


PROJECT = "catalogue"
OTHER = "lab"
KEY = "storage"
SUGGESTION = "Use hosted storage.\r\nAn option to consider, not an adopted rule.\r\n"
CORRECTION = "Adopt offline storage for the catalogue.\r\nThe lab project is unchanged.\r\n"
WITHDRAWAL = "Withdraw the catalogue storage rule.\r\nDo not restore the earlier suggestion.\r\n"
MAX_BYTES = 262144
MAX_ITEMS = 64


def whole(record):
    return select(record, start=0, end=len(record.text))


def first_line(record):
    return select(record, start=0, end=len(record.text.splitlines()[0]))


def original(scope, key, role, text):
    return Record(Source(scope, key, "1", role), text)


def initialize(rules, archive):
    catalogue = original(PROJECT, "suggestion", "assistant", SUGGESTION)
    lab = original(OTHER, "suggestion", "assistant", SUGGESTION)
    approval = original(OTHER, "approval", "user", "Adopt hosted storage for the lab.")
    notes = tuple(
        original(PROJECT, f"notes-{number:02}", "document",
                 f"Unrelated historical note {number}: caf\u00e9.\n" * 32)
        for number in range(24)
    )
    archive.archive((catalogue, lab, approval, *notes))
    for suggestion in (catalogue, lab):
        authority = rules.load(suggestion.source.scope)
        proposal = propose(authority, KEY, first_line(suggestion))
        rules.record_proposal("hosted", proposal, original_record=suggestion)
    rules.adopt(OTHER, "hosted", expected_revision=0, decision=whole(approval), current_record=lab)


def correct(rules, archive):
    authority = rules.load(PROJECT)
    if authority.revision != 0:
        raise ValueError("correct requires the initial, unadopted catalogue state")
    rule = original(PROJECT, "offline-rule", "user", "Keep the catalogue offline.")
    decision = original(PROJECT, "correction", "user", CORRECTION)
    archive.archive((rule, decision))
    proposal = propose(authority, KEY, whole(rule))
    rules.record_proposal("offline", proposal, original_record=rule)
    rules.adopt(PROJECT, "offline", expected_revision=0, current_record=rule,
                decision=first_line(decision))


def revoke(rules, archive):
    if rules.load(PROJECT).revision != 1:
        raise ValueError("revoke requires the adopted offline rule")
    decision = original(PROJECT, "withdrawal", "user", WITHDRAWAL)
    archive.archive((decision,))
    rules.revoke(PROJECT, KEY, expected_revision=1, decision=first_line(decision))


def historical_quotes(rules, archive, current_revision):
    """Resolve reviewed fixture pins, never digests inferred from retrieved text."""
    quotes = [archive.select_lines(
        Source(PROJECT, "suggestion", "1", "assistant"), start_line=1, end_line=1,
        expected_sha256=sha256(SUGGESTION.encode("utf-8")).hexdigest(),
        max_selected_bytes=128,
    )]
    citations = []
    for revision, action, text in ((1, "adopt", CORRECTION), (2, "revoke", WITHDRAWAL)):
        if revision > current_revision:
            break
        citation = quote_decision(
            rules, archive, scope=PROJECT, revision=revision, key=KEY, action=action,
            expected_sha256=sha256(text.encode("utf-8")).hexdigest(),
            start_line=1, end_line=1, max_selected_bytes=128,
        )
        citations.append(citation)
        quotes.append(citation.original)
    return tuple(quotes), tuple(citations)


def prepare(authority, selected, question):
    context = assemble(PROJECT, instructions=authority.instructions, selected=selected,
                       messages=(whole(question),), max_items=MAX_ITEMS, max_bytes=MAX_BYTES)
    return prepare_context_request(PROJECT, context, model="offline-script",
                                   max_items=MAX_ITEMS, max_bytes=MAX_BYTES)


def scripted_send(payload):
    """Substitute only HTTP I/O; retain the public client's real serialization."""
    response_body = b'{"id":"scripted","status":"completed","output":[]}'
    wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(response_body)).encode("ascii") + b"\r\n\r\n" + response_body)
    response = HTTPResponse(SimpleNamespace(makefile=lambda *args: BytesIO(wire)))
    response.begin()
    with patch("http.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = response
        reply = ResponsesClient("http://offline.invalid/v1").create(payload)
        connection.return_value.request.assert_called_once()
        call = connection.return_value.request.call_args
        if call.args != ("POST", "/v1/responses") or reply["id"] != "scripted":
            raise AssertionError("unexpected scripted exchange")
        return call.kwargs["body"]


def ask(rules, archive, authority, directory, *, quote, compare):
    selected, citations = (), ()
    if quote:
        selected, citations = historical_quotes(rules, archive, authority.revision)
        question = original(PROJECT, "history-question", "user", "What changed about storage?")
    else:
        question = original(PROJECT, "question", "user", "Which storage should the catalogue use?")
    prepared = prepare(authority, selected, question)
    result = {
        "transport": "offline scripted HTTP; no live model",
        "provenance": [asdict(entry) for entry in prepared.provenance],
        "citations": [asdict(citation) for citation in citations],
    }
    if compare:
        history = archive.records(PROJECT, max_records=MAX_ITEMS, max_archive_bytes=MAX_BYTES)
        baseline = scripted_send(prepare(authority, tuple(map(whole, history)), question).payload)
        (directory / "full-history-request.json").write_bytes(baseline)
        result["full_history_request_bytes"] = len(baseline)
    body = scripted_send(prepared.payload)
    (directory / "request.json").write_bytes(body)
    return {**result, "wire": body.decode("utf-8"), "request_bytes": len(body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("action", choices=("init", "correct", "ask", "revoke"))
    parser.add_argument("--quote", action="store_true", help="ask what changed with selected quotes")
    parser.add_argument("--compare", action="store_true", help="also measure a full-history request offline")
    args = parser.parse_args()
    if (args.quote or args.compare) and args.action != "ask":
        parser.error("--quote and --compare require ask")
    directory = args.state_dir.resolve()
    rules_path, archive_path = directory / "rules.sqlite", directory / "archive.sqlite"
    if args.action == "init":
        if rules_path.exists() or archive_path.exists():
            parser.error("init requires new example databases")
        directory.mkdir(parents=True, exist_ok=True)
    elif not rules_path.is_file():
        parser.error("run init first; governing state is missing")
    rules = GoverningStore(rules_path, read_only=args.action == "ask")
    archive = None
    if args.action != "ask" or args.quote or args.compare:
        if args.action != "init" and not archive_path.is_file():
            parser.error("restore the original archive before reading or changing evidence")
        scopes = (PROJECT, OTHER) if args.action == "init" else (PROJECT,)
        archive = EvidenceStore(archive_path, allowed_scopes=scopes)
    if args.action != "ask":
        {"init": initialize, "correct": correct, "revoke": revoke}[args.action](rules, archive)
    snapshots = {scope: rules.load(scope) for scope in (PROJECT, OTHER)}
    result = {}
    if args.action == "ask":
        result = ask(rules, archive, snapshots[PROJECT], directory, quote=args.quote, compare=args.compare)
    result["scopes"] = {
        scope: {"revision": state.revision, "instructions": [item.text for item in state.instructions]}
        for scope, state in snapshots.items()
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
