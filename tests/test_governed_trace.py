from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import Authority, adopt, propose
from plaino.context import Passage, Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.context_request import RequestCharacter
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from test_cli import installed_cli, provider, sse_reply, sse_wire, stream_events


TEXT = 'same "quoted"\\line\n\U0001f600'


def passage(scope, key, role="user", text=TEXT):
    return Passage(Source(scope, key, "2", role), 3, 3 + len(text), text)


def snapshot(session="release"):
    authority = Authority("project")
    for key in ("policy", "other"):
        original = Record(Source("project", key, "2", "user"), "..." + TEXT)
        authority = adopt(
            authority, propose(authority, key, select(original, start=3, end=len(original.text))),
            decision=passage("project", "decision"), current_record=original,
        )
    prepared = prepare_conversation_context(
        ConversationBinding("project", session, 2), authority=authority,
        selected=(OptionalEvidence(passage("old", "quoted", "tool")),) * 2,
        required_effects=(passage("project", "effect", "tool"),),
        recent=(passage(session, "reply", "assistant"),),
        current_input=passage(session, "input"), model="trace-model",
        max_items=7, max_bytes=1000, max_request_bytes=10_000,
    )
    return authority, prepared


def trace(prepared, authority, **changes):
    options = dict(authority=authority, model="trace-model", request_path=("instructions",),
                   position=0, max_items=7, max_request_bytes=10_000)
    options.update(changes)
    return prepared.trace_position(**options)


@pytest.mark.parametrize("session", ["release", "project"])
def test_every_character_keeps_its_occurrence_and_original_codepoint(session):
    authority, prepared = snapshot(session)
    original = deepcopy(prepared)
    for index, entry in enumerate(prepared.request.provenance):
        item = prepared.plan.items[index]
        cursor = entry.request_start
        if entry.kind == "evidence":
            envelope = prepared.request.payload["input"][entry.request_path[1]]["content"][0]["text"]
            cursor = envelope.index(',"text":') + len(',"text":') + 1
            for position in (*range(cursor), len(envelope) - 2, len(envelope) - 1):
                assert trace(prepared, authority, request_path=entry.request_path, position=position) is None
        for offset, character in enumerate(TEXT):
            width = len(json.dumps(character, ensure_ascii=False)) - 2 if entry.kind == "evidence" else 1
            for position in range(cursor, cursor + width):
                assert trace(prepared, authority, request_path=entry.request_path, position=position) == (
                    RequestCharacter(index, entry.kind, item.passage.source, 3 + offset)
                )
            cursor += width
    for position in (len(TEXT), len(TEXT) + 1):
        assert trace(prepared, authority, position=position) is None
    assert prepared.origins == (
        "governing", "governing", "selected", "selected", "required_effect", "recent", "current_input",
    )
    assert prepared == original
    if session != "project":
        for scope in ("project", session):
            with pytest.raises(ValueError, match="scope"):
                prepared.request.trace_position(prepared.plan.items, scope=scope, model="trace-model",
                                                request_path=("instructions",), position=0,
                                                max_items=7, max_bytes=10_000)


@pytest.mark.parametrize("field", ["item_index", "start", "end", "request_start", "request_end"])
@pytest.mark.parametrize("numeric_type", [bool, float])
def test_noninteger_provenance_anywhere_rejects_an_otherwise_valid_local_hit(field, numeric_type):
    authority, prepared = snapshot()
    entries = list(prepared.request.provenance)
    index = 0 if field == "item_index" else -1
    entry = entries[index]
    value = numeric_type(getattr(entry, field))
    entries[index] = replace(entry, **{field: value})
    prepared = replace(prepared, request=replace(prepared.request, provenance=tuple(entries)))
    with pytest.raises(ValueError):
        trace(prepared, authority)


@pytest.mark.parametrize("change", ["payload", "source", "range", "path", "kind", "label",
                                    "order", "no_input", "two_inputs", "foreign_recent",
                                    "tool_input", "foreign_effect", "same_revision_rules"])
def test_full_snapshot_validation_prevents_a_plausible_local_match(change):
    authority, prepared = snapshot()
    entries, items, origins = list(prepared.request.provenance), list(prepared.plan.items), list(prepared.origins)
    if change == "payload":
        prepared.request.payload["input"][-1]["content"][0]["text"] += " altered elsewhere"
    elif change in ("source", "range", "path", "kind"):
        entry = entries[-1]
        changes = {"source": {"source": replace(entry.source, revision="foreign")},
                   "range": {"end": entry.end + 1}, "path": {"request_path": ("input", True, "content", 0, "text")},
                   "kind": {"kind": "evidence"}}
        entries[-1] = replace(entry, **changes[change])
    elif change == "label":
        origins[0] = "selected"
    elif change == "order":
        origins[3], origins[4] = origins[4], origins[3]
    elif change == "no_input":
        origins[-1] = "recent"
    elif change == "two_inputs":
        origins[-2] = "current_input"
    elif change in ("foreign_recent", "tool_input", "foreign_effect"):
        index = {"foreign_recent": -2, "tool_input": -1, "foreign_effect": -3}[change]
        item = items[index]
        source = replace(item.passage.source, **({"role": "tool"} if change == "tool_input" else {"scope": "foreign"}))
        items[index] = replace(item, passage=replace(item.passage, source=source))
    else:
        other = Authority("project")
        for key in ("policy", "other"):
            original = Record(Source("project", key, "2", "user"), "foreign rule")
            other = adopt(other, propose(other, key, select(original, start=0, end=12)),
                          decision=passage("project", "decision"), current_record=original)
        authority = other
    prepared = replace(prepared, request=replace(prepared.request, provenance=tuple(entries)),
                       plan=replace(prepared.plan, items=tuple(items)), origins=tuple(origins))
    with pytest.raises(ValueError):
        trace(prepared, authority)


@pytest.mark.parametrize("options", [
    {"position": -1}, {"position": True}, {"position": 0.0}, {"position": 10_000},
    {"request_path": ("input", -1, "content", 0, "text")}, {"request_path": ("missing",)},
    {"request_path": ["instructions"]}, {"model": "wrong-model"},
    {"max_items": 6}, {"max_items": True}, {"max_request_bytes": 1},
    {"max_request_bytes": 0.0}, {"authority": Authority("project")},
    {"authority": Authority("other")},
])
def test_invalid_lookup_or_limits_never_returns_a_hit(options):
    authority, prepared = snapshot()
    with pytest.raises(ValueError):
        trace(prepared, **{"authority": authority, **options})


INSTALLED_SCENARIO = r'''
from contextlib import closing
from dataclasses import asdict
import hashlib, json, os
from pathlib import Path
import sqlite3, subprocess, sys
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

assert Path(__import__('plaino').__file__).resolve().is_relative_to(Path(sys.argv[1]))
target, base_url = sys.argv[1:]
rules = Path('rules.sqlite')
governing = GoverningStore(rules)
for revision, version in enumerate(('3.13', '3.14'), start=1):
    original = Record(Source('project', 'policy', str(revision), 'user'), 'prefix Use Python ' + version + '!')
    authority = governing.load('project')
    decision = Record(Source('project', 'decision', str(revision), 'user'), 'Adopt.')
    proposal_id = 'policy-' + str(revision)
    governing.record_proposal(proposal_id, propose(authority, 'policy', select(original, start=7, end=22)),
                              original_record=original)
    governing.adopt('project', proposal_id, expected_revision=revision - 1,
                    decision=select(decision, start=0, end=6), current_record=original)
authority = GoverningStore(rules, read_only=True).load('project')
text = 'Python draft only.\n\nUse Python 3.13'
digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
source = Source('old', 'release.txt', digest, 'tool')
archive = EvidenceStore('archive.sqlite', allowed_scopes=['old'])
archive.archive([Record(source, text)])
quote = archive.select(source, start=20, end=35, max_selected_bytes=100)
question = Record(Source('release', 'current-input', 'current', 'user'), 'Which version?')
prepared = prepare_conversation_context(
    ConversationBinding('project', 'release', 2), authority=authority, model='trace-model',
    selected=(OptionalEvidence(quote),), current_input=select(question, start=0, end=14),
    max_items=256, max_bytes=1_000_000, max_request_bytes=2_000_000,
)
def lookup(path, position, snapshot):
    return prepared.trace_position(authority=snapshot, model='trace-model', request_path=path,
                                    position=position, max_items=256, max_request_bytes=2_000_000)
rule_hit = lookup(('instructions',), 14, authority)
envelope = prepared.request.payload['input'][0]['content'][0]['text']
quote_hit = lookup(('input', 0, 'content', 0, 'text'), envelope.index('3.13') + 3, authority)
assert rule_hit.source == Source('project', 'policy', '2', 'user') and rule_hit.original_offset == 21
assert quote_hit.source == source and quote_hit.original_offset == 34 and len(quote_hit.source.revision) == 64
assert prepared.origins[rule_hit.item_index] == 'governing'
assert prepared.origins[quote_hit.item_index] == 'selected'
print(f'governing {rule_hit.source.scope}/{rule_hit.source.key}@{rule_hit.source.revision}:{rule_hit.original_offset}; '
      f'selected {quote_hit.source.scope}/{quote_hit.source.key}:{quote_hit.original_offset}')
print(json.dumps({'rule_trace': asdict(rule_hit), 'quote_trace': asdict(quote_hit)}))
state = Path('.state/governed-trace.sqlite')
state.parent.mkdir()
pin = dict(asdict(source), start=20, end=35)
bootstrap = 'import sys,runpy;sys.path.insert(0,' + repr(target) + ");runpy.run_module('plaino.cli',run_name='__main__')"
result = subprocess.run([
    sys.executable, '-I', '-S', '-B', '-W', 'error', '-c', bootstrap,
    '--model', 'trace-model', '--base-url', base_url, '--api-key-env', 'TRACE_KEY',
    '--durable-stream', '--state', str(state), '--session-id', 'release',
    '--governing-state', str(rules), '--project-scope', 'project', '--evidence-archive', 'archive.sqlite',
    '--evidence-scope', 'old', '--archive-evidence', json.dumps(pin), 'Which version?',
], capture_output=True, text=True, timeout=20)
assert result.returncode == 0, result.stdout + result.stderr
assert result.stderr == '' and result.stdout == '3.14 applies.\n'
print(result.stdout, end='')
with closing(sqlite3.connect(state)) as db:
    rows = db.execute('SELECT request_json,response_json FROM turns WHERE session_id=?', ('release',)).fetchall()
assert len(rows) == 1
request, response = map(json.loads, rows[0])
assert request['context'] == json.loads(json.dumps({
    'schema': 'plaino.conversation.submission/1', 'binding': asdict(prepared.binding),
    'request': prepared.request.payload, 'origins': prepared.origins,
    'provenance': [asdict(entry) for entry in prepared.request.provenance],
}))
assert response['messages'][1]['content'] == '3.14 applies.'
reopened = GoverningStore(rules, read_only=True).load('project')
assert lookup(('instructions',), 14, reopened) == rule_hit
assert lookup(('input', 0, 'content', 0, 'text'), envelope.index('3.13') + 3, reopened) == quote_hit
print('REVIEWED ' + json.dumps(prepared.request.payload))
'''


def test_installed_trace_matches_governed_cli_payload(installed_cli, provider, tmp_path):
    _, target = installed_cli
    script = tmp_path / "trace_host.py"
    script.write_text(INSTALLED_SCENARIO, encoding="utf-8")
    bootstrap = "import sys,runpy;sys.path.insert(0," + repr(str(target)) + ");runpy.run_path(sys.argv.pop(1),run_name='__main__')"
    base_url = provider[0].replace("/v1", "/trace/v1")
    provider[2].append(sse_reply(sse_wire(stream_events("3.14 applies."))))
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap, str(script), str(target), base_url],
        cwd=tmp_path, env={**os.environ, "TRACE_KEY": "fixture-key"},
        capture_output=True, text=True, timeout=30,
    )
    print(result.stdout, end="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    assert "governing project/policy@2:21; selected old/release.txt:34" in result.stdout
    assert "3.14 applies." in result.stdout
    reviewed = json.loads(result.stdout.split("REVIEWED ")[1])
    assert len(provider[1]) == 1
    assert provider[1][0]["path"] == "/trace/v1/responses"
    assert provider[1][0]["body"] == {**reviewed, "stream": True}
    artifact = Path(__file__).resolve().parents[1] / ".state" / "governed-trace.sqlite"
    artifact.parent.mkdir(exist_ok=True)
    shutil.copyfile(tmp_path / ".state" / "governed-trace.sqlite", artifact)
    with closing(sqlite3.connect(artifact)) as connection:
        count = connection.execute("""SELECT count(*) FROM turns WHERE session_id='release'
            AND json_extract(request_json,'$.context.binding.authority_revision')=2
            AND json_extract(request_json,'$.context.provenance[0].source.scope')='project'
            AND json_extract(request_json,'$.context.provenance[1].start')=20
            AND json_extract(response_json,'$.messages[1].content')='3.14 applies.'""").fetchone()[0]
    assert count == 1
