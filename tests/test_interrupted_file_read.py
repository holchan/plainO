"""Installed Python hosts, real SQLite and HTTP, scripted SSE replies."""

from contextlib import closing
import hashlib, json, os, sqlite3, subprocess, sys
from pathlib import Path
import pytest

from plaino.interrupted_file_read import select_interrupted_file_read
from plaino.store import TurnStore
from test_cli import adopt_cli_rule, installed_cli, saved_state_snapshot
from test_responses import provider, reply
from test_streaming_store import events, tool_call, tool_stream, wire

ORIGINAL = b"docs Python 3.13\r\nci Python 3.14\r\n"
PIN = "sha256:" + hashlib.sha256(ORIGINAL).hexdigest()
ARGUMENTS = {"path": "versions.txt", "revision": PIN, "start": 12, "end": 16, "max_bytes": 4}
SOURCE = {"scope": "manual", "key": "versions.txt", "revision": PIN, "role": "tool"}

LOST = '''
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools

class CountedFiles(ScopedFiles):
    def _snapshot(self, parts):
        with open('reads', 'a', encoding='utf-8') as trace:
            print('/'.join(parts), file=trace)
        return super()._snapshot(parts)
arguments = json.loads(sys.argv[2])
properties = {key: {'type': 'integer' if type(value) is int else 'string'} for key, value in arguments.items()}
schema = dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
tool = WorldTool('read_file', 'Read a pinned range', schema, 'read', 'manual-v1',
                 lambda **values: None, CountedFiles('docs').read_file)
with TurnStore('old.sqlite') as store:
    store.create_session('old')
    grants, observations = GrantStore('old.sqlite'), ToolObservations()
    tools = WorldTools(session_id='old', store=store, grants=grants, tools=[tool],
                       observations=observations, clock=lambda: 110,
                       select_grant=lambda call: None if call['call_id'] == 'denied' else
                       GrantSelection('approval', grants.get('approval').revision))
    grants.create(grant_permission(tools.proposal('read_file', arguments), source='user',
                                   user_event_id='approve-read', grant_id='approval', now=100, expires_at=200,
                                   one_use=json.loads(sys.argv[4])))
    runner = DurableStreamingTurnRunner(ResponsesClient(sys.argv[1], timeout=4), store,
                                        tools=tools, tool_observations=observations)
    options = {}
    if sys.argv[5] == 'history':
        store.append_user_message('old', 'Earlier discussion')
    elif sys.argv[5] == 'prepared':
        from plaino.context import Passage, Source
        from plaino.conversation_context import ConversationBinding, prepare_conversation_context
        from plaino.governing_state import GoverningStore
        authority = GoverningStore('rules.sqlite').load('catalogue')
        question = 'Which version is documented?'
        prepared = prepare_conversation_context(
            ConversationBinding('catalogue', 'old', authority.revision), authority=authority,
            current_input=Passage(Source('old', 'question', '1', 'user'), 0, len(question), question),
            model='fixture', max_items=3, max_bytes=256, max_request_bytes=4096)
        options = dict(prepared_context=prepared, authority=authority)
    with tools.bind_stream(runner), TestCase().assertRaises(DurableStreamingTurnError) as lost:
        runner.run('old', 'Which version is documented?', model='fixture', **options)
    error = lost.exception
    assert error.code == 'stream_unknown' and error.stream_result.response_id == json.loads(sys.argv[3])
    print(json.dumps([error.turn_id, error.effect_id]))
'''

REVIEW = '''
from dataclasses import asdict
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.interrupted_file_read import select_interrupted_file_read
options = json.loads(sys.argv[1])
with TurnStore('old.sqlite', read_only=True) as store:
    with TestCase().assertRaisesRegex(ValueError, 'max_selected_bytes'):
        select_interrupted_file_read(store, **dict(options, max_selected_bytes=3))
    receipt = select_interrupted_file_read(store, **options)
authority = GoverningStore('rules.sqlite').load('catalogue')
assert authority.revision == 2
question = 'What is current?'
prepared = prepare_conversation_context(
    ConversationBinding('catalogue', 'review', authority.revision), authority=authority,
    current_input=Passage(Source('review', 'question', '1', 'user'), 0, len(question), question),
    selected=[OptionalEvidence(receipt.passage)], model='fixture',
    max_items=3, max_bytes=256, max_request_bytes=4096)
assert prepared.origins == ('governing', 'selected', 'current_input')
if len(sys.argv) == 2:
    print(json.dumps([asdict(receipt), prepared.request.payload]))
else:
    with TurnStore('review.sqlite') as review:
        review.create_session('review')
        runner = DurableStreamingTurnRunner(ResponsesClient(sys.argv[2], timeout=4), review)
        result = runner.run('review', question, model='fixture', prepared_context=prepared, authority=authority)
        print(result.publication['messages'][-1]['content'])
'''

def installed_host(installed_cli, tmp_path):
    bootstrap = f'''import json, sys, runpy
sys.path.insert(0, {str(installed_cli[1])!r})
from unittest import TestCase
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner, DurableStreamingTurnError
'''
    def run(script, *arguments, status=0):
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-B', '-W', 'error', '-c', bootstrap + script, *arguments],
            cwd=tmp_path, env={**os.environ, 'CHAT_KEY': 'loopback-only'}, input=b'',
            capture_output=True, timeout=20,
        )
        assert result.returncode == status, (result.stdout, result.stderr)
        return result
    return run

def respond(handler, arguments=ARGUMENTS, *siblings, followup_id='lost-response', progress=None, parent=None):
    if handler.path == '/review/v1/responses':
        return reply(handler, wire(events('reviewed', 'Current rule: 3.14.')), media_type='text/event-stream')
    assert handler.path == '/lost/v1/responses'
    if not getattr(handler.server, 'first_sent', False):
        handler.server.first_sent = True
        stream = tool_stream(tool_call('read-docs', arguments=json.dumps(arguments)), *siblings, identity='parent')
        if progress is not None:
            stream[0] = progress
        return reply(handler, wire(stream), media_type='text/event-stream')
    prefix = events(followup_id)[:1] if followup_id is not None else []
    if prefix and parent is not None:
        prefix[0]['response']['previous_response_id'] = parent
    body = wire(prefix)
    handler.send_response(200)
    handler.send_header('Content-Type', 'text/event-stream')
    handler.send_header('Content-Length', str(len(body) + 100))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()
    handler.close_connection = True

@pytest.mark.parametrize('boundary', ['INSERT', 'UPDATE OF result_json'])
def test_lost_diagnostic_write(installed_cli, tmp_path, boundary):
    state = tmp_path / 'old.sqlite'
    with TurnStore(state), closing(sqlite3.connect(state)) as db, db:
        db.execute(f"""CREATE TRIGGER interrupt BEFORE {boundary} ON effects
            WHEN json_extract(NEW.tool_call_json,'$.type')='stream_evidence'
            BEGIN SELECT RAISE(ABORT,'interrupted diagnostic'); END""")
    invalid = tool_call('invalid', arguments='{}')
    with provider(lambda handler: respond(handler, ARGUMENTS, invalid)) as (base, requests):
        options = lose_stream(installed_host(installed_cli, tmp_path), tmp_path, base)
    assert len(requests) == 2
    assert json.loads(json.loads(requests[1]['body'])['input'][1]['output'])['error']['code'] == 'invalid_arguments'
    with TurnStore(state, read_only=True) as store:
        turn, = store.recover('old')
        pending = [row['tool_call']['type'] for row in turn['effects'] if row['status'] == 'unknown']
        assert pending == ['stream_publication', 'model_request'] + ([] if boundary == 'INSERT' else ['stream_evidence'])
        assert select_interrupted_file_read(store, **dict(options, max_effects=7)).passage.text == '3.13'
        assert store.recover('old') == [turn] and not store.messages('old')

def lose_stream(host, root, base, original=ORIGINAL, arguments=ARGUMENTS, followup_id='lost-response', one_use=True, input_mode=''):
    source = root / 'docs' / 'versions.txt'
    source.parent.mkdir()
    source.write_bytes(original)
    lost = host(LOST, base + '/lost/v1', json.dumps(arguments), json.dumps(followup_id), json.dumps(one_use), input_mode)
    turn_id, followup_id = json.loads(lost.stdout)
    source.write_bytes(b'New edition: 3.15')
    with closing(sqlite3.connect(root / 'old.sqlite')) as database:
        (read_id,), = database.execute("SELECT effect_id FROM effects WHERE call_id='read-docs'")
    return dict(session_id='old', turn_id=turn_id, read_effect_id=read_id, followup_effect_id=followup_id,
                tool_name='read_file', binding='manual-v1', source_scope='manual', limit=1,
                max_effects=6, max_bytes=100_000, max_selected_bytes=4)

def claims(state):
    with closing(sqlite3.connect(state)) as database:
        return database.execute('SELECT * FROM plaino_grant_receipts ORDER BY revision').fetchall()

def test_installed_reuse_observed_file_excerpt_without_resending_interrupted_turn(installed_cli, tmp_path):
    host = installed_host(installed_cli, tmp_path)
    state, rules = tmp_path / 'old.sqlite', tmp_path / 'rules.sqlite'
    adopt_cli_rule(rules, 'Use Python 3.13.')
    with provider(respond) as (base, requests):
        options = lose_stream(host, tmp_path, base)
        original = saved_state_snapshot(state)
        receipts = claims(state)
        assert len(receipts) == 1 and receipts[0][:2] == (options['read_effect_id'], 'read-docs')
        assert len(requests) == 2
        second = json.loads(requests[1]['body'])
        assert second['previous_response_id'] == 'parent'
        output, = second['input']
        assert output['type'] == 'function_call_output' and output['call_id'] == 'read-docs'
        excerpt = json.loads(output['output'])
        assert excerpt == {'kind': 'evidence', 'source': {
            'path': 'versions.txt', 'revision': PIN, 'encoding': 'utf-8',
            'characters': len(ORIGINAL.decode()), 'bytes': len(ORIGINAL)},
            'start': 12, 'end': 16, 'text': ORIGINAL.decode()[12:16], 'selected_bytes': 4}
        cli = ["runpy.run_module('plaino.cli', run_name='__main__')", '--durable-stream',
               '--state', 'old.sqlite', '--session-id', 'old']
        status, = json.loads(host(*cli, '--state-status').stdout)['turns']
        assert status['status'] == 'needs_reconciliation' and status['turn_id'] == options['turn_id']
        print(status['status'])
        blocked = host(*cli, '--model', 'fixture', '--base-url', base + '/lost/v1',
                       '--api-key-env', 'CHAT_KEY', 'Try again', status=1)
        assert b'no work sent' in blocked.stderr and b'needs_reconciliation' in blocked.stderr
        adopt_cli_rule(rules, 'Use Python 3.14.')
        receipt, payload = json.loads(host(REVIEW, json.dumps(options)).stdout)
        assert len(requests) == 2 and not (tmp_path / 'review.sqlite').exists()
        assert receipt['call_id'] == output['call_id'] and receipt['parent_response_id'] == 'parent'
        assert all(receipt[key] == options[key] for key in ('read_effect_id', 'followup_effect_id'))
        passage = receipt['passage']
        assert passage == {'source': SOURCE, 'start': 12, 'end': 16, 'text': excerpt['text']}
        assert passage['text'].encode() == ORIGINAL[12:16] == b'3.13'
        print(f"{passage['source']['key']}[{passage['start']}:{passage['end']}] {passage['text']}")
        assert payload['instructions'] == 'Use Python 3.14.'
        envelope, prompt = payload['input']
        assert json.loads(envelope['content'][0]['text']) == {'kind': 'evidence', **passage}
        assert prompt['content'][0]['text'] == 'What is current?'
        sent = host(REVIEW, json.dumps(options), base + '/review/v1')
        assert sent.stdout.strip() == b'Current rule: 3.14.'
        print(sent.stdout.decode().strip())
    assert [(request['method'], request['path']) for request in requests] == [
        ('POST', '/lost/v1/responses'), ('POST', '/lost/v1/responses'), ('POST', '/review/v1/responses')]
    assert json.loads(requests[2]['body']) == {**payload, 'stream': True}
    assert 'tools' not in payload and 'previous_response_id' not in payload
    assert (tmp_path / 'reads').read_text().splitlines() == ['versions.txt']
    assert saved_state_snapshot(state) == original and claims(state) == receipts
    with closing(sqlite3.connect(tmp_path / 'review.sqlite')) as review:
        assert review.execute('SELECT count(*) FROM messages').fetchone() == (1,)
        assert review.execute("SELECT json_extract(tool_call_json,'$.type') FROM effects ORDER BY rowid").fetchall() == [
            ('model_request',), ('stream_publication',)]
    artifact = Path('.state/atdd-dropped-read.sqlite').resolve()
    artifact.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state)) as database, closing(sqlite3.connect(artifact)) as snapshot:
        assert database.execute('SELECT response_json FROM turns').fetchall() == [(None,)]
        assert database.execute('SELECT count(*) FROM messages').fetchone() == (0,)
        unknown = database.execute('SELECT effect_id FROM effects WHERE result_json IS NULL').fetchall()
        assert sorted(unknown) == sorted([(receipt['publication_effect_id'],), (receipt['followup_effect_id'],)])
        database.backup(snapshot)

@pytest.mark.parametrize('followup, progress, siblings', [
    ('parent', None, ()), (None, None, ()), ('earlier', None, ()), ('distinct', None, ()),
    ('lost', dict(type='response.created', response_id='parent'), ()),
    ('lost', dict(type='response.created'), ()), ('lost', dict(type='response.created', response_id=None), ()),
    ('lost', dict(type='response.created', response={'id': None}), ()),
    ('lost', dict(type='response.output_item.added', output_index=0, item=tool_call('read-docs', status='in_progress')),
     ({'id': 'reason', 'type': 'reasoning'},)), ('lost', None, ({'id': 'meta', 'tag': 'v2'},)),
], ids=['parent', 'no-id', 'earlier', 'distinct', 'top-level', 'absent', 'null-top', 'null-nested', 'preview', 'metadata'])
def test_stream_identities(installed_cli, tmp_path, followup, progress, siblings):
    extra = followup in ('earlier', 'distinct')
    def rounds(handler):
        if extra and not getattr(handler.server, 'earlier_sent', False):
            handler.server.earlier_sent = True
            denied = tool_call('denied', arguments=json.dumps(ARGUMENTS), id='item-read-docs')
            reply(handler, wire(tool_stream(denied, identity='earlier')), media_type='text/event-stream')
        else:
            respond(handler, ARGUMENTS, *siblings, followup_id=followup, progress=progress)
    with provider(rounds) as (base, requests):
        options = lose_stream(installed_host(installed_cli, tmp_path), tmp_path, base, followup_id=followup)
    expected = [None, 'earlier', 'parent'] if extra else [None, 'parent']
    assert [json.loads(post['body']).get('previous_response_id') for post in requests] == expected
    options['max_effects'] = 8 if extra else 6
    with TurnStore(tmp_path / 'old.sqlite', read_only=True) as store:
        if followup in ('earlier', 'parent'):
            with pytest.raises(ValueError, match='No matching approved read'):
                select_interrupted_file_read(store, **options)
        else:
            output, = json.loads(requests[-1]['body'])['input']
            receipt = select_interrupted_file_read(store, **options)
            assert receipt.parent_response_id == 'parent'
            assert receipt.passage.text == json.loads(output['output'])['text'] == '3.13'

@pytest.fixture(scope='module')
def recorded(installed_cli, tmp_path_factory):
    root = tmp_path_factory.mktemp('unicode')
    original = 'start\r\naéz\n'.encode()
    arguments = dict(ARGUMENTS, start=7, end=10, revision='sha256:' + hashlib.sha256(original).hexdigest())
    sibling = tool_call('denied', arguments=json.dumps(dict(arguments, path='other.txt')))
    repeat = tool_call('repeat', arguments=json.dumps(arguments))
    with provider(lambda handler: respond(handler, arguments, sibling, repeat)) as (base, requests):
        options = lose_stream(installed_host(installed_cli, root), root, base, original, arguments, one_use=False)
    assert len(requests) == 2
    denied = json.loads(requests[1]['body'])['input'][1]
    assert denied['call_id'] == 'denied' and json.loads(denied['output'])['error']['code'] == 'no_grant'
    assert [row[3] for row in claims(root / 'old.sqlite')] == [2, 3]
    return root / 'old.sqlite', dict(options, max_effects=9)

def test_only_one_bounded_page_and_a_whole_utf8_selection(recorded):
    path, options = recorded
    pages = []

    class TracedStore(TurnStore):
        def recovery_page(self, session_id, **bounds):
            pages.append((session_id, bounds))
            return super().recovery_page(session_id, **bounds)

    with TracedStore(path, read_only=True) as store:
        receipt = select_interrupted_file_read(store, **options, after_id=0, upper_id=1)
        assert pages == [('old', dict(limit=1, max_effects=9, max_bytes=100_000, after_id=0, upper_id=1))]
        assert receipt.passage.text == 'aéz'
        denied, = [item for item in store.recover('old')[0]['effects'] if item['call_id'] == 'denied']
        for change in (dict(upper_id=0), dict(after_id=1), dict(max_bytes=1), dict(max_effects=8),
                       dict(max_selected_bytes=3), dict(max_selected_bytes=True), dict(binding='other-root'),
                       dict(session_id='other'), dict(turn_id='missing'), dict(source_scope=' '),
                       dict(read_effect_id=denied['effect_id']),
                       dict(read_effect_id=receipt.admission_effect_id), dict(tool_name='write_file'),
                       dict(followup_effect_id=receipt.parent_effect_id)):
            with pytest.raises(ValueError):
                select_interrupted_file_read(store, **(options | change))

@pytest.fixture
def fault_copy(recorded, tmp_path):
    path, options = recorded
    copy = tmp_path / 'fault.sqlite'
    with closing(sqlite3.connect(path)) as original, closing(sqlite3.connect(copy)) as database:
        original.backup(database)
    with TurnStore(copy, read_only=True) as store:
        turn, = store.recover('old')
    return copy, dict(options), turn['effects']

def rescope(admission, parameters, binding='manual-v1', effect='read'):
    fact = admission['tool_call']['arguments']
    fact['binding'] = binding
    scope = dict(schema='plaino.world.scope/1', name=fact['tool'], effect=effect, binding=binding,
                 parameters=parameters, arguments=fact['arguments'])
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    fact['permission'].update(tool_name=fact['tool'] + '@sha256:' + digest, effect=effect)
    fact['claim']['grant']['proposal'] = fact['permission']
    admission['result']['evidence'] = fact

def test_admitted_path_must_match_schema(fault_copy):
    path, _, effects = fault_copy
    with closing(sqlite3.connect(path)) as database, database:
        proposal = json.loads(database.execute('SELECT request_json FROM turns').fetchone()[0])
        tools = proposal['request']['tools']
        parameters = tools[0]['parameters']
        parameters['properties']['path']['enum'] = ['other.txt']
        database.execute('UPDATE turns SET request_json=?', (json.dumps(proposal),))
    for model in (effects[0], effects[-2]):
        model['tool_call']['arguments']['tools'] = tools
    for admission in (effects[3], effects[6]):
        rescope(admission, parameters)
    check_copy(fault_copy)

@pytest.mark.parametrize('parent, earlier', [('parent', None), ('another-thread', None),
                                            ('parent', 'earlier'), ('parent', 'another-thread')])
def test_installed_followup_reports_parent(installed_cli, tmp_path, parent, earlier):
    def rounds(handler):
        if earlier and not getattr(handler.server, 'earlier_sent', False):
            handler.server.earlier_sent = True
            denied = tool_call('denied', arguments=json.dumps(ARGUMENTS))
            return reply(handler, wire(tool_stream(denied, identity='earlier')), media_type='text/event-stream')
        progress = None if not earlier else dict(type='response.created', response={
            'id': 'parent', 'status': 'in_progress', 'previous_response_id': earlier})
        return respond(handler, parent=parent, progress=progress)
    host = installed_host(installed_cli, tmp_path)
    with provider(rounds) as (base, requests):
        options = lose_stream(host, tmp_path, base)
    assert [json.loads(post['body']).get('previous_response_id') for post in requests] == (
        [None, 'earlier', 'parent'] if earlier else [None, 'parent'])
    options['max_effects'] = 8 if earlier else 6
    state = tmp_path / 'old.sqlite'
    original = saved_state_snapshot(state)
    selected = host('''
from plaino.interrupted_file_read import select_interrupted_file_read
with TurnStore('old.sqlite', read_only=True) as store:
    try:
        print(select_interrupted_file_read(store, **json.loads(sys.argv[1])).passage.text)
    except ValueError:
        print('refused')
''', json.dumps(options))
    assert selected.stdout.strip() == (b'3.13' if parent == 'parent' and earlier != 'another-thread' else b'refused')
    assert saved_state_snapshot(state) == original

@pytest.mark.parametrize('input_mode', ['history', 'prepared'])
def test_installed_original_input_forms(installed_cli, tmp_path, input_mode):
    adopt_cli_rule(tmp_path / 'rules.sqlite', 'Use Python 3.14.')
    with provider(respond) as (base, requests):
        options = lose_stream(installed_host(installed_cli, tmp_path), tmp_path, base, input_mode=input_mode)
    request = json.loads(requests[0]['body'])
    assert len(requests) == 2
    if input_mode == 'history':
        assert request['input'][0] == {'role': 'user', 'content': 'Earlier discussion'}
    else:
        assert request['instructions'] == 'Use Python 3.14.'
        assert request['input'][-1]['content'] == [{'type': 'input_text', 'text': 'Which version is documented?'}]
    with TurnStore(tmp_path / 'old.sqlite', read_only=True) as store:
        assert select_interrupted_file_read(store, **options).passage.text == '3.13'

@pytest.mark.parametrize('fault', ['input', 'model', 'previous_response_id', 'description', 'name', 'cleanup', 'prefix'])
def test_retained_impossible_records(fault_copy, fault):
    path, _, effects = fault_copy
    if fault == 'cleanup':
        effects[0]['result']['cleanup_error'] = 'stream_close_failure'
    elif fault == 'prefix':
        effects[-1]['result'] = None
        effects[-1]['tool_call']['arguments']['observation']['raw_evidence'].append({})
    else:
        with closing(sqlite3.connect(path)) as database, database:
            proposal = json.loads(database.execute('SELECT request_json FROM turns').fetchone()[0])
            initial = proposal['request']
            if fault == 'description':
                initial['tools'][0]['description'] = ' '
            elif fault == 'name':
                initial['tools'][0]['name'] = 'lookup.manual'
                fault_copy[1]['tool_name'] = 'lookup.manual'
                for index in (2, 4, 5):
                    call = effects[index]['tool_call']
                    for target in (call, effects[index]['result']['dispatch']['call'],
                                   effects[0]['result']['raw_evidence'][-1]['response']['output'][(index - 1) // 2]):
                        target['name'] = 'lookup.manual'
                for admission in (effects[3], effects[6]):
                    fact = admission['tool_call']['arguments']
                    fact['tool'] = 'lookup.manual'
                    rescope(admission, initial['tools'][0]['parameters'])
            elif fault == 'input':
                del initial['input']
            else:
                initial[fault] = ' ' if fault == 'model' else 'parent'
            effects[0]['tool_call']['arguments'] = initial
            if fault in ('description', 'name', 'model'):
                key = 'model' if fault == 'model' else 'tools'
                effects[-2]['tool_call']['arguments'][key] = initial[key]
            database.execute('UPDATE turns SET request_json=?', (json.dumps(proposal),))
    check_copy(fault_copy)

@pytest.mark.parametrize('change', ['text', 'overlap', 'characters', 'bytes', 'consistent', 'consistent overlap', 'other pin'])
def test_same_pinned_source_has_consistent_quotes(fault_copy, change):
    effects = fault_copy[2]
    report = json.loads(effects[5]['result']['result']['output'])
    if change in ('text', 'overlap', 'consistent overlap', 'other pin'):
        if change != 'consistent overlap':
            report['text'] = 'b' + report['text'][1:]
        if change != 'text':
            if change == 'other pin':
                report['source']['revision'] = 'sha256:' + '0' * 64
            else:
                report.update(end=9, text=report['text'][:2], selected_bytes=3)
            call = effects[5]['tool_call']
            arguments = json.loads(call['arguments']) | dict(end=report['end'], revision=report['source']['revision'])
            for target in (call, effects[5]['result']['dispatch']['call'],
                           effects[0]['result']['raw_evidence'][-1]['response']['output'][2]):
                target['arguments'] = json.dumps(arguments)
            effects[6]['tool_call']['arguments']['arguments'] = arguments
            claim = effects[6]['tool_call']['arguments']['claim']
            claim['grant'].update(grant_id='separate-range', user_event_id='approve-range')
            claim['revision'] = 2
            rescope(effects[6], effects[-2]['tool_call']['arguments']['tools'][0]['parameters'])
    elif change != 'consistent':
        report['source'][change] += 1
    for output in (effects[5]['result']['result'], effects[5]['result']['dispatch']['result'],
                   effects[-2]['tool_call']['arguments']['input'][2]):
        output['output'] = json.dumps(report)
    accepted = change in ('consistent', 'consistent overlap', 'other pin')
    check_copy(fault_copy, accepted=accepted)
    with TurnStore(fault_copy[0], read_only=True) as store:
        options = fault_copy[1] | dict(read_effect_id=effects[5]['effect_id'])
        if accepted:
            assert select_interrupted_file_read(store, **options).passage.text == report['text']
        else:
            with pytest.raises(ValueError, match='No matching approved read'):
                select_interrupted_file_read(store, **options)

@pytest.mark.parametrize('prefix', ['empty', 'missing id', 'null id', 'usage', 'events', 'text budget'])
def test_partial_diagnostic_admission(fault_copy, prefix):
    path, _, effects = fault_copy
    diagnostic = effects[-1]['tool_call']['arguments']['observation']
    effects[-1]['result'] = None
    if prefix == 'empty':
        diagnostic['raw_evidence'] = []
    elif prefix in ('missing id', 'null id'):
        diagnostic['response_id'] = None
        diagnostic['raw_evidence'] = [dict(type='response.created', response={
            'status': 'in_progress', **({'id': None} if prefix == 'null id' else {})})]
    elif prefix == 'usage':
        diagnostic['raw_evidence'] = events('lost-response')
        diagnostic['raw_evidence'][-1]['response']['usage'] = {'output_tokens': -1}
    else:
        event = dict(type='response.output_text.delta', item_id='answer', output_index=0, content_index=0, delta='xx')
        diagnostic['raw_evidence'] += [event, event] if prefix == 'events' else [event]
        with closing(sqlite3.connect(path)) as database, database:
            proposal = json.loads(database.execute('SELECT request_json FROM turns').fetchone()[0])
            proposal['limits']['max_events' if prefix == 'events' else 'max_output_chars'] = 2 if prefix == 'events' else 1
            database.execute('UPDATE turns SET request_json=?', (json.dumps(proposal),))
    check_copy(fault_copy, accepted=prefix in ('empty', 'missing id', 'null id'))

@pytest.mark.parametrize('binding,effect', [('alt-root', 'read'), ('manual-v1', 'write'), ('manual-v1', 'read')])
def test_one_world_scope_per_name(fault_copy, binding, effect):
    effects, second = fault_copy[2], fault_copy[2][6]
    claim = second['tool_call']['arguments']['claim']
    claim['grant'].update(grant_id='second', user_event_id='another-approval')
    claim['revision'] = 2
    rescope(second, effects[0]['tool_call']['arguments']['tools'][0]['parameters'], binding, effect)
    check_copy(fault_copy, accepted=(binding, effect) == ('manual-v1', 'read'))

@pytest.mark.parametrize('started', [False, True])
def test_admission_requires_started_dispatch(fault_copy, started):
    effects, observed = fault_copy[2], fault_copy[2][5]['result']
    dispatch = observed['dispatch']
    dispatch.update(phase='completed' if started else 'failed', handler_started=started)
    for output in (observed['result'], dispatch['result'], effects[-2]['tool_call']['arguments']['input'][2]):
        output['output'] = json.dumps({'error': {'code': 'stale_revision' if started else 'invalid_arguments'}})
    check_copy(fault_copy, accepted=started)

def check_copy(fault_copy, *, accepted=False):
    copy, options, effects = fault_copy
    with closing(sqlite3.connect(copy)) as database, database:
        for effect in effects:
            result = effect['result']
            database.execute('UPDATE effects SET tool_call_json=?,result_json=? WHERE effect_id=?',
                             (json.dumps(effect['tool_call']), None if result is None else json.dumps(result),
                              effect['effect_id']))
    original = saved_state_snapshot(copy)
    with TurnStore(copy, read_only=True) as store:
        if accepted:
            assert select_interrupted_file_read(store, **options).passage.text == 'aéz'
        else:
            with pytest.raises(ValueError, match='No matching approved read'):
                select_interrupted_file_read(store, **options)
    assert saved_state_snapshot(copy) == original

@pytest.mark.parametrize('item', [
    dict(id='item-read-docs', type='reasoning'), dict(id=' ', type='reasoning'), dict(id='meta', call_id='read-docs'),
    dict(id='extra', type='custom_tool_call', call_id='other', name='fetch', input='record', status='completed'),
    dict(id='extra', type='message', role='user', status='completed', content=[]),
    dict(id='extra', type='message', role='assistant', status='in_progress', content=[]),
], ids=['duplicate', 'blank', 'call-owner', 'custom', 'user', 'unfinished'])
def test_invalid_sibling(fault_copy, item):
    output = fault_copy[2][0]['result']['raw_evidence'][-1]['response']['output']
    assert output[0]['id'] == 'item-read-docs'
    output.append(item)
    check_copy(fault_copy)

@pytest.mark.parametrize('event', [
    dict(type='response.output_item.added', output_index=1, item=tool_call('read-docs')),
    dict(type='response.output_item.added', output_index=3, item=tool_call('read-docs', id='other')),
    dict(type='response.output_item.done', output_index=0, item=tool_call('read-docs')),
    dict(type='response.failed', response=dict(id='parent', status='failed', output=[])),
    dict(type='error'),
], ids=['moved', 'owner', 'finalized', 'failed', 'error'])
def test_contradictory_progress(fault_copy, event):
    fault_copy[2][0]['result']['raw_evidence'].insert(-1, event)
    check_copy(fault_copy)

@pytest.mark.parametrize('summary, raw', [('lost-response', {'response_id': 'parent'}),
                                          (None, {'response': {'id': 'parent'}}),
                                          ('lost-response', {'response': {'id': 'other'}})])
def test_conflicting_diagnostic(fault_copy, summary, raw):
    diagnostic = fault_copy[2][-1]['tool_call']['arguments']['observation']
    diagnostic['response_id'] = summary
    diagnostic['raw_evidence'][0].update(raw)
    check_copy(fault_copy)

@pytest.mark.parametrize('fault', [
    'publication', 'parent', 'duplicate call', 'duplicate output', 'delivery', 'sibling repeats read',
    'claim', 'not read', 'refused', 'pending', 'settled', 'duplicate argument', 'terminal error',
    'sibling dispatch', 'approval owner', 'one-use revision', 'blank name', 'usage', 'progress id', 'terminal id',
    'call_id', 'attempt_id', 'revision', 'diagnostic link', 'diagnostic name', 'diagnostic collision'])
def test_inconsistent_record(fault_copy, fault):
    parent, publication, read, admission, sibling, _, repeat, followup, diagnostic = fault_copy[2]
    raw = parent['result']['raw_evidence']
    response, request = raw[-1]['response'], followup['tool_call']['arguments']
    fact, other = admission['tool_call']['arguments'], repeat['tool_call']['arguments']
    claim, dispatch, call = fact['claim'], sibling['result']['dispatch'], diagnostic['tool_call']
    if fault.startswith('diagnostic'):
        diagnostic['result'] = None
    if fault in ('call_id', 'attempt_id', 'revision'):
        other['claim'][fault] = claim[fault]
        if fault != 'revision':
            other[fault] = claim[fault]
    elif fault == 'duplicate argument':
        for item in (response['output'][0], read['tool_call'], read['result']['dispatch']['call']):
            item['arguments'] = '{"start":1,' + item['arguments'][1:]
    elif fault == 'blank name':
        for item in (response['output'][1], sibling['tool_call'], dispatch['call']):
            item['name'] = '  '
    elif fault == 'one-use revision':
        claim['revision'] = 3
        claim['grant'].update(one_use=True, consumed_at=claim['claimed_at'])
        other['claim']['grant'].update(grant_id='separate', user_event_id='another-approval')
        other['claim']['revision'] = 2
    elif fault == 'not read':
        fact['permission']['effect'] = claim['grant']['proposal']['effect'] = 'write'
    elif fault == 'sibling repeats read':
        sibling['result']['result'] = request['input'][1] = request['input'][0]
    else:
        target, change = {
            'publication': (publication['tool_call']['arguments'], dict(model_effect_id=followup['effect_id'])),
            'parent': (request, dict(previous_response_id='unrelated')),
            'duplicate call': (response, dict(output=response['output'] * 2)),
            'duplicate output': (request, dict(input=request['input'] * 2)),
            'delivery': (request['input'][0], dict(output=request['input'][0]['output'] + ' ')),
            'claim': (claim, dict(attempt_id=parent['effect_id'])),
            'refused': (read['result']['dispatch'], dict(handler_started=False)),
            'pending': (read, dict(result=None)), 'settled': (followup, dict(result=diagnostic['result'])),
            'terminal error': (response, dict(error={'code': 'bad_request'})),
            'sibling dispatch': (dispatch['call'], dict(call_id=read['call_id'])),
            'approval owner': (other['claim']['grant'], dict(grant_id='approval-B')),
            'usage': (response, dict(usage={'input_tokens': -2})),
            'progress id': (raw[0], dict(response_id='other')), 'terminal id': (raw[-1], dict(response_id='other')),
            'diagnostic link': (call['arguments'], dict(model_effect_id=parent['effect_id'])),
            'diagnostic name': (call, dict(name='unknown')),
            'diagnostic collision': (call['arguments']['observation']['raw_evidence'][0], dict(response_id='parent')),
        }[fault]
        target.update(change)
    admission['result']['evidence'], repeat['result']['evidence'] = fact, other
    check_copy(fault_copy)

@pytest.mark.parametrize('change', [
    'refusal', 'duplicate member', dict(revision=PIN), dict(path='other.txt'), dict(start=6, end=9),
    dict(text='abcd'), dict(selected_bytes=3), dict(characters=9), dict(bytes=11), dict(end=10.0),
], ids=['refusal', 'duplicate member', 'pin', 'path', 'range', 'length', 'byte count', 'bounds', 'whole bytes', 'float'])
def test_invalid_excerpt_even_when_dispatch_and_wire_agree(fault_copy, change):
    effects, observed = fault_copy[2], fault_copy[2][2]['result']
    request = effects[-2]['tool_call']['arguments']
    report = json.loads(observed['result']['output'])
    if change == 'refusal':
        report = {'error': {'code': 'stale_revision'}}
    elif isinstance(change, dict):
        target = report if change.keys() <= report.keys() else report['source']
        target.update(change)
    encoded = json.dumps(report)
    if change == 'duplicate member':
        encoded = '{"text":"other",' + encoded[1:]
    for output in (observed['result'], observed['dispatch']['result'], request['input'][0]):
        output['output'] = encoded
    check_copy(fault_copy)
