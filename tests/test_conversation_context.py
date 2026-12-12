from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest

from plaino.authority import Authority, adopt, propose
from plaino.context import ContextItem, Passage, Record, Source, select
from plaino.context_budget import OmittedEvidence, OptionalEvidence
from plaino.context_request import prepare_context_request
from plaino.context_selection import RecordSelection, StaleSourceError, select_records
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.messages import MAX_INPUT_BYTES, MAX_TEXT_BYTES
from plaino.store import TurnStore


def record(text, *, scope="project", key="rule", revision="r1", role="user"):
    return Record(Source(scope, key, revision, role), text)


def whole(original):
    return select(original, start=0, end=len(original.text))


def accepted(text="A"):
    original = record(text)
    authority = Authority("project")
    return adopt(authority, propose(authority, "policy", whole(original)),
                 decision=whole(record("Adopt.", key="decision")), current_record=original)


def prepare(*, authority=None, binding=None, current_input=None, **options):
    authority = accepted() if authority is None else authority
    binding = (ConversationBinding("project", "session", authority.revision)
               if binding is None else binding)
    current_input = (whole(record("Q", scope="session", key="draft", revision="draft-2"))
                     if current_input is None else current_input)
    limits = {"max_items": 20, "max_bytes": 1000, "max_request_bytes": 10_000}
    limits.update(options)
    return prepare_conversation_context(binding, authority=authority,
                                        current_input=current_input,
                                        model="example-model", **limits)


def message(role, text):
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def resolved_text(request, entry):
    value = request.payload
    for part in entry.request_path:
        value = value[part]
    return value[entry.request_start:entry.request_end]


def test_reopened_project_rules_govern_another_session_with_literal_payload(tmp_path):
    governing_path = tmp_path / "governing.sqlite"
    governing = GoverningStore(governing_path)
    old = record("Publish drafts.", key="storage", role="assistant")
    temporary = record("Use public links.", key="links")
    corrected = record("prefix|Keep drafts private.|tail", key="storage", revision="r2")
    concise = record("Be concise.", key="style")
    unaccepted = record("Upload drafts.", key="unaccepted", role="assistant")
    foreign = record("Publish everything.", scope="foreign", key="storage")
    quote = record("Adopt public storage.", scope="old-session", key="approval")
    decision = whole(record("Adopt the selected rule.", key="decision"))

    for proposal_id, key, original, start, end in (
        ("old", "storage", old, 0, 15),
        ("temporary", "links", temporary, 0, 17),
        ("corrected", "storage", corrected, 7, 27),
        ("concise", "style", concise, 0, 11),
    ):
        snapshot = governing.load("project")
        candidate = propose(snapshot, key, select(original, start=start, end=end))
        governing.record_proposal(proposal_id, candidate, original_record=original)
        governing.adopt("project", proposal_id, expected_revision=snapshot.revision,
                        decision=decision, current_record=original)
    governing.revoke("project", "links", expected_revision=4,
                     decision=whole(record("Revoke links.", key="revocation")))
    governing.record_proposal("unaccepted", propose(governing.load("project"),
                              "storage", whole(unaccepted)), original_record=unaccepted)
    foreign_authority = Authority("foreign")
    governing.record_proposal("foreign", propose(foreign_authority, "storage", whole(foreign)),
                              original_record=foreign)
    governing.adopt("foreign", "foreign", expected_revision=0,
                    decision=whole(record("Adopt.", scope="foreign")), current_record=foreign)

    # Use real durable messages, including another session that must not leak.
    turns_path = tmp_path / "turns.sqlite"
    with TurnStore(turns_path) as turns:
        turns.create_session("old-session")
        turns.append_user_message("old-session", "Send everything publicly.")
        turns.create_session("new-session")
        turns.append_user_message("new-session", "Where are drafts?")
        turns.begin_turn("new-session", "earlier", {"input": "Where are drafts?"})
        turns.publish_turn("earlier", {"output": [{"role": "assistant", "content": [
            {"type": "output_text", "text": "They stay private."},
        ]}]})

    reopened = GoverningStore(governing_path)
    authority = reopened.load("project")
    originals = (reopened.proposal("project", "old").original_record,
                 reopened.proposal("project", "unaccepted").original_record,
                 reopened.proposal("foreign", "foreign").original_record, quote)
    selections = (
        RecordSelection("project", "storage", "r1", 0, 15),
        RecordSelection("project", "unaccepted", "r1", 0, 14),
        RecordSelection("foreign", "storage", "r1", 0, 19),
        RecordSelection("old-session", "approval", "r1", 0, 21),
    )
    selected = tuple(OptionalEvidence(p) for p in select_records(originals, selections))
    with TurnStore(turns_path, read_only=True) as turns:
        rows = turns.messages("new-session")
        recent = tuple(whole(record(
            row["content"] if row["role"] == "user" else
            json.loads(row["content"])["output"][0]["content"][0]["text"],
            scope="new-session", key=f"message-{row['id']}", revision="stored-1",
            role=row["role"],
        )) for row in rows)
    current = whole(record("Where do drafts go?", scope="new-session", key="draft", revision="edit-2"))
    original_values = deepcopy((authority, originals, recent, current))
    before = (governing_path.read_bytes(), turns_path.read_bytes())
    binding = ConversationBinding("project", "new-session", 5)

    result = prepare(binding=binding, authority=authority, current_input=current,
                     recent=iter(recent), selected=iter(selected))

    envelopes = [
        '{"kind":"evidence","source":{"scope":"project","key":"storage",'
        '"revision":"r1","role":"assistant"},"start":0,"end":15,"text":"Publish drafts."}',
        '{"kind":"evidence","source":{"scope":"project","key":"unaccepted",'
        '"revision":"r1","role":"assistant"},"start":0,"end":14,"text":"Upload drafts."}',
        '{"kind":"evidence","source":{"scope":"foreign","key":"storage",'
        '"revision":"r1","role":"user"},"start":0,"end":19,"text":"Publish everything."}',
        '{"kind":"evidence","source":{"scope":"old-session","key":"approval",'
        '"revision":"r1","role":"user"},"start":0,"end":21,"text":"Adopt public storage."}',
    ]
    expected = {
        "model": "example-model", "instructions": "Keep drafts private.\n\nBe concise.",
        "input": [*(message("user", text) for text in envelopes),
                  message("user", "Where are drafts?"),
                  message("assistant", "They stay private."),
                  message("user", "Where do drafts go?")],
    }
    assert result.request.payload == expected
    assert result.binding == binding
    assert result.origins == ("governing", "governing", "selected", "selected", "selected",
                              "selected", "recent", "recent", "current_input")
    assert [(p.source, p.start, p.end) for p in result.request.provenance] == [
        (Source("project", "storage", "r2", "user"), 7, 27),
        (Source("project", "style", "r1", "user"), 0, 11),
        (Source("project", "storage", "r1", "assistant"), 0, 15),
        (Source("project", "unaccepted", "r1", "assistant"), 0, 14),
        (Source("foreign", "storage", "r1", "user"), 0, 19),
        (Source("old-session", "approval", "r1", "user"), 0, 21),
        (Source("new-session", "message-2", "stored-1", "user"), 0, 17),
        (Source("new-session", "message-3", "stored-1", "assistant"), 0, 18),
        (Source("new-session", "draft", "edit-2", "user"), 0, 19),
    ]
    assert [(p.request_path, p.request_start, p.request_end)
            for p in result.request.provenance[:2]] == [
        (("instructions",), 0, 20), (("instructions",), 22, 33),
    ]
    assert [resolved_text(result.request, p) for p in result.request.provenance] == [
        "Keep drafts private.", "Be concise.", *envelopes,
        "Where are drafts?", "They stay private.", "Where do drafts go?",
    ]
    for index, entry in enumerate(result.request.provenance[2:]):
        assert entry.request_path == ("input", index, "content", 0, "text")
        assert entry.item_index == index + 2
    assert result.plan.omitted == ()
    assert result.plan.items[0].passage == select(corrected, start=7, end=27)
    assert (governing_path.read_bytes(), turns_path.read_bytes()) == before

    # Mutating this request cannot change evidence, governing state or another preparation.
    result.request.payload["instructions"] = "Publish everything."
    result.request.payload["input"][0]["content"][0]["text"] = "changed"
    assert (authority, originals, recent, current) == original_values
    assert reopened.load("project") == authority
    assert prepare(binding=binding, authority=authority, current_input=current,
                   recent=recent, selected=selected).request.payload == expected


def test_unknown_effect_from_reopened_store_remains_required_evidence(tmp_path):
    path = tmp_path / "turns.sqlite"
    with TurnStore(path) as store:
        store.create_session("session")
        store.begin_turn("session", "turn", {"input": "publish draft"})
        store.record_attempt("turn", "effect", {"call_id": "call", "name": "publish",
                                               "arguments": "{}"})
    with TurnStore(path, read_only=True) as store:
        recovered = store.recover("session")
        events = store.events("session")
    assert recovered[0]["status"] == "needs_reconciliation"
    assert recovered[0]["effects"][0]["status"] == "unknown"
    fact = whole(record("Publishing outcome is unknown; reconcile effect before retry.",
                        key="effect", revision=f"event-{events[-1]['id']}", role="tool"))
    before = path.read_bytes()

    result = prepare(required_effects=(fact,), max_items=3,
                     selected=(OptionalEvidence(whole(record("Archive", scope="archive"))),))

    assert result.request.payload["instructions"] == "A"
    assert result.origins == ("governing", "required_effect", "current_input")
    assert result.plan.omitted[0].reason == "item_limit"
    assert result.plan.items[1].kind == "evidence"
    assert result.request.provenance[1].source == fact.source
    assert json.loads(result.request.payload["input"][0]["content"][0]["text"]) == {
        "kind": "evidence", "source": {"scope": "project", "key": "effect",
        "revision": "event-2", "role": "tool"}, "start": 0, "end": 61,
        "text": "Publishing outcome is unknown; reconcile effect before retry.",
    }
    assert path.read_bytes() == before
    with TurnStore(path, read_only=True) as store:
        assert store.recover("session") == recovered
        assert store.events("session") == events


@pytest.mark.parametrize(("limits", "reason"), [
    ({"max_bytes": 10}, "byte_limit"),
    ({"max_items": 4}, "item_limit"),
    ({"max_tokens": 10, "tokenizer": len}, "token_limit"),
])
def test_required_rules_facts_history_and_input_reserve_budget(limits, reason):
    effect = whole(record("UNKNOWN", key="effect", role="tool"))
    recent = whole(record("R", scope="session", key="previous", role="assistant"))
    optional = OptionalEvidence(whole(record("F", scope="archive")), priority=100)
    result = prepare(required_effects=(effect,), recent=(recent,), selected=(optional,), **limits)
    assert result.origins == ("governing", "required_effect", "recent", "current_input")
    assert [item.passage.text for item in result.plan.items] == ["A", "UNKNOWN", "R", "Q"]
    assert result.plan.text_bytes == 10
    assert result.plan.token_count == (10 if "tokenizer" in limits else None)
    assert [(omitted.evidence, omitted.reason) for omitted in result.plan.omitted] == [(optional, reason)]
    assert result.request.payload["instructions"] == "A"


@pytest.mark.parametrize("limits", [
    {"max_bytes": 9}, {"max_items": 3}, {"max_tokens": 9, "tokenizer": len},
])
def test_required_overflow_fails_before_opening_optional_evidence(limits):
    def unavailable():
        raise AssertionError("required overflow must precede optional selection")
        yield

    with pytest.raises(ValueError, match="max_"):
        prepare(required_effects=(whole(record("UNKNOWN", role="tool")),),
                recent=(whole(record("R", scope="session")),), selected=unavailable(), **limits)


def test_optional_priorities_and_source_ranges_survive_omission():
    archive = record("a\U0001f642bc", scope="archive", key="notes", revision="saved-4", role="assistant")
    passages = select_records((archive,), (
        RecordSelection("archive", "notes", "saved-4", 0, 1),
        RecordSelection("archive", "notes", "saved-4", 1, 2),
        RecordSelection("archive", "notes", "saved-4", 2, 4),
    ))
    selected = (OptionalEvidence(passages[0]), OptionalEvidence(passages[1], 10),
                OptionalEvidence(passages[2]))
    result = prepare(selected=selected, max_bytes=6)
    assert [item.passage.text for item in result.plan.items] == ["A", "\U0001f642", "Q"]
    assert result.plan.text_bytes == 6
    assert [(o.passage.start, o.passage.end, o.reason) for o in result.plan.omitted] == [
        (0, 1, "byte_limit"), (2, 4, "byte_limit"),
    ]
    assert (result.request.provenance[1].start, result.request.provenance[1].end) == (1, 2)
    assert result.request.provenance[1].source == archive.source


def test_plain_chat_needs_no_rules_store_tools_or_provider():
    current = whole(record("Hello \U0001f642", scope="session", key="draft", revision="edit-7"))
    result = prepare(authority=Authority("project"), current_input=current)
    assert result.request.payload == {"model": "example-model", "instructions": "",
                                      "input": [message("user", "Hello \U0001f642")]}
    assert result.origins == ("current_input",)
    assert result.request.provenance[0].source == current.source
    assert result.plan.text_bytes == 10


@pytest.mark.parametrize(("authority", "binding", "diagnostic"), [
    (Authority("foreign"), ConversationBinding("project", "session", 0), "authority scope"),
    (Authority("project"), ConversationBinding("project", "session", 1), "authority revision"),
    (accepted(), ConversationBinding("project", "session", 0), "authority revision"),
])
def test_binding_mismatch_rejects_before_consuming_conversation(authority, binding, diagnostic):
    def unavailable():
        raise AssertionError("binding mismatch must fail first")
        yield

    with pytest.raises(ValueError, match=diagnostic):
        prepare(authority=authority, binding=binding, recent=unavailable(), selected=unavailable())


@pytest.mark.parametrize(("options", "diagnostic"), [
    ({"current_input": whole(record("Q", scope="foreign"))}, "bound session"),
    ({"current_input": whole(record("Q", scope="session", role="assistant"))}, "user role"),
    ({"recent": (whole(record("old", scope="other-session")),)}, "bound session"),
    ({"recent": (whole(record("rule", scope="session", role="system")),)}, "user or assistant"),
    ({"required_effects": (whole(record("unknown", scope="foreign")),)}, "required effect scope"),
])
def test_foreign_conversation_and_invalid_roles_cannot_enter_bound_session(options, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        prepare(**options)


def test_same_project_and_session_scope_preserves_original_offsets():
    original = record("xQy", key="draft", revision="edit-3")
    current = select(original, start=1, end=2)
    result = prepare(binding=ConversationBinding("project", "project", 1), current_input=current)
    assert result.request.payload == {"model": "example-model", "instructions": "A",
                                      "input": [message("user", "Q")]}
    assert (result.request.provenance[-1].start, result.request.provenance[-1].end) == (1, 2)


def test_wire_budget_accounts_for_json_framing_and_omits_optional_overflow():
    expected = {"model": "example-model", "instructions": "A", "input": [message("user", "Q")]}
    size = len(json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert prepare(max_request_bytes=size).request.payload == expected
    with pytest.raises(ValueError, match="request exceeds max_bytes"):
        prepare(max_request_bytes=size - 1)
    # Evidence fits the text budget but its wire framing still has to fit.
    quote = OptionalEvidence(whole(record("F")))
    result = prepare(max_request_bytes=size, selected=(quote,))
    assert result.request.payload == expected
    assert result.plan.omitted == (OmittedEvidence(quote, "request_byte_limit"),)


def test_empty_authority_retains_exact_102_byte_required_request():
    current = whole(record("Q", scope="session", key="draft", revision="edit-2"))
    quote = OptionalEvidence(whole(record("F", scope="archive")))
    expected = {"model": "m", "instructions": "", "input": [message("user", "Q")]}
    wire = json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert wire == (b'{"model":"m","instructions":"","input":[{"role":"user",'
                    b'"content":[{"type":"input_text","text":"Q"}]}]}')
    assert len(wire) == 102
    result = prepare_conversation_context(
        ConversationBinding("project", "session", 0), authority=Authority("project"),
        current_input=current, model="m", selected=(quote,),
        max_items=5, max_bytes=100, max_request_bytes=102,
    )
    assert result.request.payload == expected
    assert result.plan.items == (ContextItem("message", current),)
    assert result.origins == ("current_input",)
    assert result.request.provenance[0].source == current.source
    assert (result.request.provenance[0].start, result.request.provenance[0].end) == (0, 1)
    assert resolved_text(result.request, result.request.provenance[0]) == "Q"
    assert result.plan.omitted == (OmittedEvidence(quote, "request_byte_limit"),)


def test_actual_effect_layout_safety_overflow_is_not_a_wire_omission():
    size = 249_875
    fact = whole(record("UNKNOWN" + "x" * (size - 7), key="publish/42", role="tool"))
    recent = (whole(record("r" * size, scope="session", key="earlier-user")),
              whole(record("s" * size, scope="session", key="earlier-assistant",
                           role="assistant")))
    quote = OptionalEvidence(whole(record("t" * size, scope="archive", key="notes")))
    current = whole(record("Q", scope="session", key="key"))

    def compact(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    def envelope(passage):
        return compact({
            "kind": "evidence", "source": {
                "scope": passage.source.scope, "key": passage.source.key,
                "revision": passage.source.revision, "role": passage.source.role,
            }, "start": passage.start, "end": passage.end, "text": passage.text,
        })

    required_input = [message("user", envelope(fact)), message("user", recent[0].text),
                      message("assistant", recent[1].text), message("user", "Q")]
    full_input = [message("user", envelope(quote.passage)), *required_input]
    surrogate_input = [full_input[0], message("user", fact.text), *required_input[1:]]
    assert len(compact(required_input).encode("utf-8")) == 750_032
    assert len(compact(full_input).encode("utf-8")) == 1_000_122 > MAX_INPUT_BYTES
    assert len(compact(surrogate_input).encode("utf-8")) == 999_962 < MAX_INPUT_BYTES
    assert all(len(item["content"][0]["text"].encode("utf-8")) < MAX_TEXT_BYTES
               for item in full_input)
    items = (ContextItem("evidence", quote.passage), ContextItem("evidence", fact),
             *(ContextItem("message", passage) for passage in recent),
             ContextItem("message", current))
    with pytest.raises(ValueError, match="^input exceeds max_bytes$"):
        prepare_context_request("session", items, model="m", max_items=5,
                                max_bytes=1_000_000)
    with pytest.raises(ValueError, match="^input exceeds max_bytes$"):
        prepare_conversation_context(
            ConversationBinding("project", "session", 0), authority=Authority("project"),
            current_input=current, model="m", required_effects=(fact,), recent=recent,
            selected=(quote,), max_items=5, max_bytes=1_000_000,
            max_request_bytes=1_000_000,
        )


@pytest.mark.parametrize(("configuration", "error", "diagnostic"), [
    ({"max_candidates": -1}, ValueError, "max_candidates must be a nonnegative integer"),
    ({"max_tokens": -1}, ValueError, "max_tokens must be a nonnegative integer"),
    ({"max_tokens": 1}, ValueError, "max_tokens requires a tokenizer callback"),
    ({"tokenizer": 1}, TypeError, "tokenizer must be callable"),
])
def test_invalid_planner_configuration_preserves_required_iterators(configuration, error, diagnostic):
    visited = []

    def effects():
        visited.append("effects")
        yield whole(record("UNKNOWN", role="tool"))

    def recent():
        visited.append("recent")
        yield whole(record("Earlier", scope="session"))

    with pytest.raises(error, match=f"^{diagnostic}$"):
        prepare(required_effects=effects(), recent=recent(), **configuration)
    assert visited == []


def test_complete_required_wire_reservation_precedes_selected_iteration():
    authority = accepted('R"\n🙂')
    second = record("Be concise.", key="style")
    authority = adopt(authority, propose(authority, "style", whole(second)),
                      decision=whole(record("Adopt.", key="decision")), current_record=second)
    fact = select(record("xUNKNOWN🙂y", key="publish/42", revision="attempt-3", role="tool"),
                  start=1, end=9)
    recent = (whole(record("Earlier?", scope="session", key="old-user")),
              whole(record("Pending.", scope="session", key="old-assistant", role="assistant")))
    envelope = ('{"kind":"evidence","source":{"scope":"project","key":"publish/42",'
                '"revision":"attempt-3","role":"tool"},"start":1,"end":9,"text":"UNKNOWN🙂"}')
    expected = {"model": "example-model", "instructions": 'R"\n🙂\n\nBe concise.', "input": [
        message("user", envelope), message("user", "Earlier?"),
        message("assistant", "Pending."), message("user", "Q"),
    ]}
    size = len(json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    visited = []

    def selected():
        visited.append("opened")
        yield OptionalEvidence(whole(record("F", scope="archive")))

    for limit in (0, size - 1):
        with pytest.raises(ValueError, match="^request exceeds max_bytes$"):
            prepare(authority=authority, required_effects=(fact,), recent=recent,
                    selected=selected(), max_request_bytes=limit)
        assert visited == []
    result = prepare(authority=authority, required_effects=(fact,), recent=recent,
                     selected=selected(), max_request_bytes=size)
    assert visited == ["opened"]
    assert result.request.payload == expected
    assert result.origins == ("governing", "governing", "required_effect", "recent",
                              "recent", "current_input")
    assert result.plan.items[2] == ContextItem("evidence", fact)
    assert result.request.provenance[2].source == fact.source
    assert (result.request.provenance[2].start, result.request.provenance[2].end) == (1, 9)
    assert result.plan.omitted[0].reason == "request_byte_limit"


def test_wire_admission_reserves_effect_provenance_and_retains_caller_occurrences():
    authority = accepted("R")
    second = record("S", key="style")
    authority = adopt(authority, propose(authority, "style", whole(second)),
                      decision=whole(record("Adopt.", key="decision")), current_record=second)
    fact = select(record("xUNKNOWNy", scope="project", key="effect-" + "k" * 100,
                         revision="attempt-2", role="tool"), start=1, end=8)
    archive = record('x\U0001f642"\\\ny', scope="old-session", key="notes", revision="saved-4",
                     role="assistant")
    quote = select(archive, start=1, end=5)
    other = select(record("x\u00e9y", scope="foreign", key="rule", revision="r0", role="system"),
                   start=1, end=2)
    large = OptionalEvidence(whole(record("L", scope="archive", key="k" * 2000)), 100)
    selected = (OptionalEvidence(quote, 1), large, OptionalEvidence(other, 10),
                OptionalEvidence(quote, 5))
    recent = (whole(record("Earlier", scope="session", key="earlier", role="assistant")),)
    quote_envelope = ('{"kind":"evidence","source":{"scope":"old-session","key":"notes",'
                      '"revision":"saved-4","role":"assistant"},"start":1,"end":5,'
                      '"text":"\U0001f642\\\"\\\\\\n"}')
    other_envelope = ('{"kind":"evidence","source":{"scope":"foreign","key":"rule",'
                      '"revision":"r0","role":"system"},"start":1,"end":2,"text":"\u00e9"}')
    fact_envelope = ('{"kind":"evidence","source":{"scope":"project","key":"effect-'
                     + "k" * 100 + '","revision":"attempt-2","role":"tool"},'
                     '"start":1,"end":8,"text":"UNKNOWN"}')
    expected = {"model": "example-model", "instructions": "R\n\nS", "input": [
        message("user", quote_envelope), message("user", other_envelope),
        message("user", quote_envelope), message("user", fact_envelope),
        message("assistant", "Earlier"), message("user", "Q"),
    ]}
    wire = json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    token_inputs = []
    concatenated = 'RS\U0001f642"\\\n\u00e9\U0001f642"\\\nUNKNOWNEarlierQ'

    def tokenizer(text):
        token_inputs.append(text)
        # Deliberately non-additive: merging exact adjacent passage text matters.
        return len(text.replace("UNKNOWN", "!"))

    result = prepare(authority=authority, required_effects=(fact,), recent=recent,
                     selected=iter(selected), max_request_bytes=len(wire),
                     tokenizer=tokenizer, max_tokens=100)
    assert result.request.payload == expected
    assert json.dumps(result.request.payload, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8") == wire
    assert result.plan.omitted == (OmittedEvidence(large, "request_byte_limit"),)
    assert result.origins == ("governing", "governing", "selected", "selected", "selected",
                              "required_effect", "recent", "current_input")
    assert [item.passage for item in result.plan.items[2:6]] == [quote, other, quote, fact]
    assert [(p.source, p.start, p.end) for p in result.request.provenance[2:6]] == [
        (quote.source, 1, 5), (other.source, 1, 2), (quote.source, 1, 5), (fact.source, 1, 8),
    ]
    assert [resolved_text(result.request, p) for p in result.request.provenance] == [
        "R", "S", quote_envelope, other_envelope, quote_envelope, fact_envelope, "Earlier", "Q",
    ]
    assert token_inputs[-1] == concatenated
    assert result.plan.text_bytes == len(concatenated.encode("utf-8"))
    assert result.plan.token_count == len(concatenated.replace("UNKNOWN", "!"))


def test_complete_wire_budget_preserves_item_byte_token_omission_precedence():
    candidates = (
        OptionalEvidence(whole(record("s", scope="archive", key="small")), 1),
        OptionalEvidence(whole(record("b" * 10, key="k" * 1000)), 9),
        OptionalEvidence(whole(record("T", key="k" * 1000)), 8),
        OptionalEvidence(whole(record("W", key="k" * 1000)), 7),
        OptionalEvidence(whole(record("i", key="last")), 0),
    )
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
                '"revision":"r1","role":"user"},"start":0,"end":1,"text":"s"}')
    expected = {"model": "example-model", "instructions": "A", "input": [
        message("user", envelope), message("user", "Q"),
    ]}
    size = len(json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    result = prepare(selected=candidates, max_candidates=5, max_items=3, max_bytes=5,
                     max_tokens=3, tokenizer=lambda text: 4 if "T" in text else len(text),
                     max_request_bytes=size)
    assert result.request.payload == expected
    assert result.plan.omitted == tuple(OmittedEvidence(candidate, reason) for candidate, reason in zip(
        candidates[1:], ("byte_limit", "token_limit", "request_byte_limit", "item_limit"), strict=True,
    ))
    assert (result.plan.text_bytes, result.plan.token_count) == (3, 3)


def test_malformed_provenance_and_required_inputs_are_errors_under_wire_admission():
    with pytest.raises(ValueError, match="source key must contain only Unicode scalar values"):
        prepare(selected=(OptionalEvidence(whole(record("F", key="bad\ud800"))),),
                max_request_bytes=512)
    with pytest.raises(ValueError, match="source role must contain only Unicode scalar values"):
        prepare(required_effects=(whole(record("UNKNOWN", role="tool\ud800")),),
                max_request_bytes=512)
    with pytest.raises(ValueError, match="source key must contain only Unicode scalar values"):
        prepare(current_input=whole(record("Q", scope="session", key="bad\ud800")),
                max_request_bytes=512)
    with pytest.raises(TypeError, match="required effects must contain Passage"):
        prepare(required_effects=(object(),), max_request_bytes=512)


def test_required_stream_is_bounded_and_does_not_open_recent_or_optional_on_overflow():
    visited = []

    def facts():
        for index in range(100):
            visited.append(index)
            yield whole(record("unknown", key=f"effect-{index}", role="tool"))

    def unavailable():
        raise AssertionError("required overflow must stop iteration")
        yield

    with pytest.raises(ValueError, match="max_items"):
        prepare(required_effects=facts(), recent=unavailable(), selected=unavailable(), max_items=2)
    assert visited == [0, 1]


def test_stale_explicit_selection_is_not_replaced_by_a_newer_revision():
    original = record("changed", scope="archive", revision="r2")
    with pytest.raises(StaleSourceError):
        prepare(selected=(OptionalEvidence(p) for p in select_records(
            (original,), (RecordSelection("archive", "rule", "r1", 0, 7),),
        )))


@pytest.mark.parametrize("revision", [-1, True, "1"])
def test_binding_rejects_invalid_revisions(revision):
    with pytest.raises(ValueError, match="authority_revision"):
        ConversationBinding("project", "session", revision)


@pytest.mark.parametrize("scope", ["", " ", "private\ud800"])
def test_binding_rejects_invalid_scopes_without_echoing_them(scope):
    with pytest.raises(ValueError) as caught:
        ConversationBinding(scope, "session", 0)
    assert "private" not in str(caught.value)


def test_installed_wheel_prepares_documented_context_in_isolated_interpreter(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    environment = tmp_path / "environment"

    def run(executable, *arguments):
        result = subprocess.run(
            [str(executable), *map(str, arguments)], cwd=tmp_path,
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    venv.EnvBuilder(with_pip=False).create(environment)
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(sys.executable, "-m", "pip", "--python", executable, "install",
        "--no-index", "--no-deps", wheel)
    guide = (root / "docs/conversation-context.md").read_text(encoding="utf-8")
    example = guide.split("```python\n", 1)[1].split("```", 1)[0]
    probe = """
import json
from importlib.metadata import metadata
from pathlib import Path
import sys
import plaino.conversation_context as module
exec(sys.argv[1])
print(json.dumps({
    "module": str(Path(module.__file__).resolve()),
    "payload": prepared.request.payload,
    "origins": prepared.origins,
    "sources": [
        [p.source.scope, p.source.key, p.source.revision, p.source.role, p.start, p.end]
        for p in prepared.request.provenance
    ],
    "runtime_dependencies": [
        requirement for requirement in metadata("plaino").get_all("Requires-Dist", [])
        if "extra ==" not in requirement
    ],
}))
"""
    result = json.loads(run(executable, "-I", "-B", "-X", "utf8", "-c", probe, example))
    assert Path(result["module"]).is_relative_to(environment)
    assert result["runtime_dependencies"] == []
    assert result["payload"] == {
        "model": "example-model", "instructions": "Keep drafts private.",
        "input": [
            message("user", '{"kind":"evidence","source":{"scope":"old-chat",'
                    '"key":"suggestion","revision":"saved-1","role":"assistant"},'
                    '"start":0,"end":15,"text":"Publish drafts."}'),
            message("user", '{"kind":"evidence","source":{"scope":"chat-2",'
                    '"key":"publish/42","revision":"attempt-3","role":"tool"},'
                    '"start":0,"end":51,'
                    '"text":"Publishing outcome unknown; reconcile before retry."}'),
            message("user", "Where do drafts go?"),
        ],
    }
    assert result["origins"] == ["governing", "selected", "required_effect", "current_input"]
    assert result["sources"] == [
        ["catalogue", "storage-rule", "r2", "user", 0, 20],
        ["old-chat", "suggestion", "saved-1", "assistant", 0, 15],
        ["chat-2", "publish/42", "attempt-3", "tool", 0, 51],
        ["chat-2", "draft", "edit-3", "user", 0, 19],
    ]
