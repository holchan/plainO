import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from threading import Event

import pytest

from plaino.tools import ObservationError, ToolRegistry


def parameters():
    return {
        "type": "object", "properties": {"amount": {"type": "integer"}},
        "required": ["amount"], "additionalProperties": False,
    }


def call(call_id="call-1", name="increment", arguments='{"amount":2}'):
    return {"call_id": call_id, "name": name, "arguments": arguments}


def error_code(result):
    assert result["type"] == "function_call_output"
    return json.loads(result["output"])["error"]["code"]


def test_proposal_and_specification_do_not_execute_and_explicit_dispatch_is_correlated():
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        assert observations[-1]["phase"] == "attempted"
        effects.append(amount)
        return {"total": sum(effects), "label": "caf\u00e9"}

    schema = parameters()
    registry.register("increment", "Increment the counter", schema, increment)
    proposal = call()
    assert registry.specifications() == [{
        "type": "function", "name": "increment", "description": "Increment the counter",
        "parameters": parameters(), "strict": False,
    }]
    assert effects == observations == []
    schema["properties"]["amount"]["type"] = "string"
    view = registry.specifications()
    view[0]["parameters"]["required"].clear()
    result = registry.dispatch(proposal)
    assert result == {
        "type": "function_call_output", "call_id": "call-1",
        "output": '{"total":2,"label":"caf\\u00e9"}',
    }
    assert effects == [2]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]
    assert observations[0]["call"] == proposal
    assert observations[1]["result"] == result
    result["output"] = "changed by caller"
    proposal["arguments"] = "changed draft"
    assert json.loads(observations[1]["result"]["output"])["total"] == 2
    assert observations[0]["call"]["arguments"] == '{"amount":2}'


@pytest.mark.parametrize("name,description,handler", [
    ("", "description", lambda: None), ("with space", "description", lambda: None),
    ("x" * 65, "description", lambda: None), ("caf\u00e9", "description", lambda: None),
    (None, "description", lambda: None), ("valid", " ", lambda: None),
    ("valid", None, lambda: None), ("valid", "description", 42),
])
def test_invalid_definitions_are_not_published(name, description, handler):
    registry = ToolRegistry()
    with pytest.raises((ValueError, TypeError)):
        registry.register(name, description, parameters(), handler)
    assert registry.specifications() == []


@pytest.mark.parametrize("schema", [
    None, {}, {"type": "array", "items": {"type": "integer"}},
    {"type": "object", "properties": []},
    {"type": "object", "required": ["missing"]},
    {"type": "object", "required": [[], []]},
    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "a"]},
    {"type": "object", "additionalProperties": {"type": "string"}},
    {"type": "object", "$ref": "unimplemented"},
    {"type": "object", "properties": {"a": {"type": ["string", "null"]}}},
    {"type": "object", "properties": {"a": {"type": "array"}}},
    {"type": "object", "properties": {"a": {"type": "string", "enum": []}}},
    {"type": "object", "properties": {"a": {"type": "string", "enum": [1]}}},
    {"type": "object", "description": 1},
    {"type": "object", "properties": {1: {"type": "string"}}},
])
def test_invalid_or_unsupported_schemas_fail_at_registration(schema):
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="invalid parameters"):
        registry.register("invalid", "Invalid schema", schema, lambda **kwargs: None)
    assert registry.specifications() == []


def test_duplicate_registration_cannot_replace_the_original_handler():
    registry = ToolRegistry()
    registry.register("increment", "Original", parameters(), lambda amount: "original")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("increment", "Replacement", parameters(), lambda amount: "replacement")
    assert json.loads(registry.dispatch(call())["output"]) == "original"


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("field", [
    "tool_description", "schema_description", "property_name", "required_name",
    "nested_description", "enum_value", "enum_key", "schema_keyword",
])
def test_non_scalar_definitions_reject_the_whole_batch_with_safe_diagnostics(surrogate, field):
    marker = "FAKE_PRIVATE_SCHEMA_MARKER"
    text = marker + surrogate
    variants = {
        "tool_description": {"type": "object"},
        "schema_description": {"type": "object", "description": text},
        "property_name": {"type": "object", "properties": {text: {"type": "string"}}},
        "required_name": {"type": "object", "required": [text]},
        "nested_description": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "string", "description": text}},
        }},
        "enum_value": {"type": "object", "enum": [{"nested": [{"value": text}]}]},
        "enum_key": {"type": "object", "enum": [{"nested": [{text: "value"}]}]},
        "schema_keyword": {"type": "object", text: "value"},
    }
    schema = variants[field]
    original = deepcopy(schema)
    effects = []
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: "original")
    before = registry.specifications()
    description = text if field == "tool_description" else "Invalid definition"
    with pytest.raises(ValueError) as failure:
        registry.register_many([
            ("first", "First", parameters(), lambda amount: effects.append(amount)),
            ("second", description, schema, lambda **kwargs: effects.append(kwargs)),
        ])
    expected = "strings must contain only Unicode scalar values"
    if field != "tool_description":
        expected = "invalid parameters: " + expected
    assert str(failure.value) == expected
    diagnostic = "".join(traceback.format_exception(failure.value))
    assert marker not in diagnostic
    assert text not in diagnostic
    assert repr(schema) not in diagnostic
    assert schema == original
    assert registry.specifications() == before
    assert effects == []
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) == "original"


def test_batch_registration_preserves_order_and_detaches_schemas_without_execution():
    effects = []
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: amount)
    schema = parameters()
    assert registry.register_many([
        ("first", "First", schema, lambda amount: effects.append(amount)),
        ("second", "Second", parameters(), lambda amount: amount * 2),
    ]) is None
    schema["properties"]["amount"]["type"] = "string"
    specs = registry.specifications()
    assert [spec["name"] for spec in specs] == ["existing", "first", "second"]
    specs[1]["parameters"]["required"].clear()
    assert effects == []
    assert error_code(registry.dispatch(call("missing", "first", "{}"))) == "invalid_arguments"
    assert json.loads(registry.dispatch(call("execute", "first"))["output"]) is None
    assert effects == [2]
    assert json.loads(registry.dispatch(call("second", "second"))["output"]) == 4


@pytest.mark.parametrize("invalid", [
    ("bad name", "Invalid", parameters(), lambda amount: amount),
    ("second", " ", parameters(), lambda amount: amount),
    ("second", "Invalid schema", {"type": "object", "$ref": "unsupported"}, lambda: None),
    ("second", "Invalid handler", parameters(), None),
    ("second", "Uninspectable handler", parameters(), int),
    ("first", "Duplicate in batch", parameters(), lambda amount: amount),
    ("existing", "Existing name", parameters(), lambda amount: "replacement"),
])
def test_failed_batch_preserves_all_existing_definitions_and_handlers(invalid):
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: "original")
    before = registry.specifications()
    with pytest.raises((ValueError, TypeError)):
        registry.register_many([
            ("first", "First", parameters(), lambda amount: amount), invalid,
        ])
    assert registry.specifications() == before
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) == "original"
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"


def test_batch_iteration_failure_does_not_publish_earlier_definitions():
    registry = ToolRegistry()

    def definitions():
        yield "first", "First", parameters(), lambda amount: amount
        raise RuntimeError("definition source failed")

    with pytest.raises(RuntimeError, match="definition source failed"):
        registry.register_many(definitions())
    assert registry.specifications() == []
    registry.register_many([])
    assert registry.specifications() == []


def test_competing_single_registration_wins_without_partial_batch_publication():
    registry = ToolRegistry()
    preparing, release = Event(), Event()

    def definitions():
        yield "first", "First", parameters(), lambda amount: amount
        preparing.set()
        assert release.wait(5), "test did not release batch preparation"
        yield "second", "Second", parameters(), lambda amount: "batch"

    with ThreadPoolExecutor(max_workers=1) as executor:
        batch = executor.submit(registry.register_many, definitions())
        try:
            assert preparing.wait(5), "batch preparation did not start"
            assert registry.specifications() == []
            registry.register("second", "Competing", parameters(), lambda amount: "single")
            before = registry.specifications()
        finally:
            release.set()
        with pytest.raises(ValueError, match="already registered"):
            batch.result(timeout=5)
    assert registry.specifications() == before
    assert json.loads(registry.dispatch(call(name="second"))["output"]) == "single"
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"


@pytest.mark.parametrize("arguments", [
    None, {}, "", "{", "null", "[]", "2", '"text"',
    '{"amount":true}', '{"amount":2.0}', '{"amount":"2"}', '{}',
    '{"amount":2,"extra":3}', '{"amount":2,"amount":3}',
    '{"amount":NaN}', '{"amount":Infinity}', '{"amount":1e999}',
])
def test_invalid_arguments_retain_failure_without_effect_or_replay(arguments):
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    result = registry.dispatch(call(arguments=arguments))
    assert result["call_id"] == "call-1"
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert [event["phase"] for event in observations] == ["attempted", "failed"]
    assert observations[-1]["handler_started"] is False
    assert observations[-1]["result"] == result
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == []
    assert len(observations) == 2


@pytest.mark.parametrize("bad_call,error", [
    (None, TypeError), ([], TypeError), ({}, ValueError),
    ({"call_id": None}, ValueError), ({"call_id": " "}, ValueError),
    ({"call_id": 1}, ValueError),
])
def test_uncorrelatable_calls_raise_before_observation(bad_call, error):
    observations = []
    registry = ToolRegistry(observe=observations.append)
    with pytest.raises(error):
        registry.dispatch(bad_call)
    assert observations == []


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
def test_non_scalar_call_id_is_rejected_before_identity_reservation_or_observation(surrogate):
    identities_hashed = []

    class Identity(str):
        def __hash__(self):
            identities_hashed.append(self)
            return super().__hash__()

    marker = "FAKE_PRIVATE_IDENTITY_MARKER"
    identity = Identity(marker + surrogate)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    proposal = call(identity)
    for _ in range(2):
        with pytest.raises(ValueError) as failure:
            registry.dispatch(proposal)
        assert str(failure.value) == "strings must contain only Unicode scalar values"
        diagnostic = "".join(traceback.format_exception(failure.value))
        assert marker not in diagnostic
        assert identity not in diagnostic
    assert identities_hashed == []
    assert effects == observations == []
    assert proposal == call(identity)
    assert json.loads(registry.dispatch(call())["output"]) is None
    assert effects == [2]


@pytest.mark.parametrize("surrogate", [
    r"\ud800", r"\udbff", r"\udc00", r"\udfff", "\ud800", "\udfff",
])
@pytest.mark.parametrize("template", [
    '{"outer":[{"value":"%s"}]}',
    '{"outer":[{"%s":"value"}]}',
    '{"outer":["%s"]}',
])
def test_standalone_non_scalar_arguments_fail_without_handler_entry(surrogate, template):
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    arguments = template % surrogate
    proposal = call(name="collect", arguments=arguments)
    original = deepcopy(proposal)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert observations == [
        {"phase": "attempted", "call": original},
        {"phase": "failed", "call": original, "result": result, "handler_started": False},
    ]
    assert proposal == original
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert effects == []
    assert len(observations) == 2
    observations[0]["call"]["arguments"] = "observer mutation"
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    assert observations[1]["call"]["arguments"] == arguments
    assert error_code(observations[1]["result"]) == "invalid_arguments"


@pytest.mark.parametrize("name,code", [(None, "invalid_call"), ([], "invalid_call"),
                                       ("bad name", "invalid_call"), ("absent", "unknown_tool")])
def test_unknown_or_invalid_names_have_correlated_retained_errors(name, code):
    observations = []
    registry = ToolRegistry(observe=observations.append)
    result = registry.dispatch(call(name=name))
    assert result["call_id"] == "call-1"
    assert error_code(result) == code
    assert observations[-1]["result"] == result
    registry.register("increment", "Increment", parameters(), lambda amount: amount)
    assert error_code(registry.dispatch(call())) == "duplicate_call"


def test_nested_schema_optional_arguments_and_provider_metadata():
    registry = ToolRegistry()
    registry.register("collect", "Collect labels", {
        "type": "object", "properties": {
            "labels": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
            "options": {"type": "object", "properties": {"enabled": {"type": "boolean"}},
                        "required": ["enabled"], "additionalProperties": False},
        }, "required": ["labels"], "additionalProperties": False,
    }, lambda labels, options=None: {"labels": labels, "options": options})
    proposed = call("collect-1", "collect", '{"labels":["a","b"]}')
    proposed.update(type="function_call", id="provider-item-id", status="completed")
    assert json.loads(registry.dispatch(proposed)["output"]) == {"labels": ["a", "b"], "options": None}
    for index, arguments in enumerate([
        '{"labels":["c"]}', '{"labels":[1]}',
        '{"labels":[],"options":{}}', '{"labels":[],"options":{"enabled":1}}',
    ]):
        assert error_code(registry.dispatch(call(str(index), "collect", arguments))) == "invalid_arguments"


def test_signature_mismatch_is_rejected_before_handler_entry():
    effects = []
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda: effects.append(1))
    assert error_code(registry.dispatch(call())) == "invalid_arguments"
    assert effects == []


def test_handler_failure_preserves_effect_and_error_without_automatic_retry():
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def fail(amount):
        effects.append(amount)
        raise OSError("private exception details")

    registry.register("increment", "Increment", parameters(), fail)
    result = registry.dispatch(call())
    assert error_code(result) == "handler_error"
    assert json.loads(result["output"])["error"]["exception_type"] == "OSError"
    assert "private exception details" not in json.dumps(observations)
    assert observations[-1]["handler_started"] is True
    assert observations[-1]["result"] == result
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == [2]
    assert len(observations) == 2
    assert error_code(registry.dispatch(call("deliberate-repeat"))) == "handler_error"
    assert effects == [2, 2]


@pytest.mark.parametrize("value", [object(), (1, 2), {1: "coerced key"}, {"nested": float("nan")},
                                  float("inf"), {1, 2}])
def test_invalid_results_retain_failure_after_the_effect(value):
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "Increment", parameters(), increment)
    result = registry.dispatch(call())
    assert error_code(result) == "invalid_result"
    assert observations[-1]["result"] == result
    assert observations[-1]["handler_started"] is True
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == [2]


def test_cyclic_result_is_a_retained_failure():
    value = []
    value.append(value)
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: value)
    assert error_code(registry.dispatch(call())) == "invalid_result"


def list_chain(count, leaf):
    for _ in range(count):
        leaf = [leaf]
    return leaf


@pytest.mark.parametrize("boundary", ["arguments", "result"])
@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "one-excess"])
@pytest.mark.parametrize("shape", [
    "null-nodes", "empty-list-nodes", "empty-object-nodes", "key-nodes",
    "scalar-depth", "empty-list-depth", "empty-object-depth", "key-depth",
])
def test_dispatch_json_structural_limits_charge_every_occurrence(boundary, excess, shape):
    if shape.endswith("nodes"):
        if shape == "key-nodes":
            # Root + payload key + object + 99997 key/value pairs + tail key,
            # tail list and one null = 3 + 199994 + 3 = 200000 nodes.
            entries = {str(index): None for index in range(99997)}
            entries["tail"] = [None] * (1 + excess)
            value = {"payload": entries}
        else:
            # Root + payload key + list + 199997 leaves = 200000 nodes.
            # Empty containers count even though they have no children.
            leaves = {"null-nodes": lambda: None, "empty-list-nodes": list,
                      "empty-object-nodes": dict}
            value = {"payload": [leaves[shape]() for _ in range(199997 + excess)]}
    else:
        if shape == "key-depth":
            # Payload starts at depth 1; the innermost dict is at depth 63,
            # and its key and scalar value are both at depth 64.
            leaf, wrappers = {"leaf": None}, 62
        else:
            leaf = {"scalar-depth": None, "empty-list-depth": [], "empty-object-depth": {}}[shape]
            # Scalar leaves and empty containers at depth 64 are both legal.
            wrappers = 63
        value = {"payload": list_chain(wrappers + excess, leaf)}
    original = deepcopy(value)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def collect(**kwargs):
        effects.append("entered")
        return value if boundary == "result" else {"accepted": True}

    registry.register("collect", "Collect nested evidence", {"type": "object"}, collect)
    arguments = json.dumps(value) if boundary == "arguments" else "{}"
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL", "collect", arguments)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    started = boundary == "result" or not excess
    assert effects == (["entered"] if started else [])
    if excess:
        assert error_code(result) == ("invalid_arguments" if boundary == "arguments" else "invalid_result")
    else:
        assert json.loads(result["output"]) == (value if boundary == "result" else {"accepted": True})
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed" if excess else "completed", "call": proposal,
         "result": result, "handler_started": started},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert observations == retained
    assert effects == (["entered"] if started else [])
    assert value == original


@pytest.mark.parametrize("shape", ["nodes", "depth"])
@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "one-excess"])
def test_parameter_schema_structural_limits_are_applied_to_the_whole_value(shape, excess):
    # Root, type key/value, enum key/list, enum object, payload key/list = 8
    # nodes. For depth, enum object is at 2, payload at 3, scalar leaf at 64.
    payload = [None] * (199992 + excess) if shape == "nodes" else list_chain(61 + excess, None)
    schema = {"type": "object", "enum": [{"payload": payload}]}
    original = deepcopy(schema)
    effects = []
    registry = ToolRegistry()
    if excess:
        with pytest.raises(ValueError) as failure:
            registry.register("collect", "Collect", schema, lambda **kwargs: effects.append(kwargs))
        category = "node count" if shape == "nodes" else "depth"
        assert str(failure.value) == "invalid parameters: JSON value exceeds maximum " + category
        assert registry.specifications() == []
    else:
        registry.register("collect", "Collect", schema, lambda **kwargs: effects.append(kwargs))
        assert registry.specifications()[0]["parameters"] == original
    assert effects == []
    assert schema == original


def rejected_json_graph(shape):
    """Build compact hostile graphs and retain their original adjacency, not an expansion."""
    marker = "FAKE_PRIVATE_RESULT_MARKER"
    containers = []
    if shape == "nodes":
        value = [None] * 200000 + [marker]
        containers.append(value)
        category = "JSON value exceeds maximum node count"
    elif shape in ("depth", "shared-binary"):
        value = marker
        count = 65 if shape == "depth" else 17
        for _ in range(count):
            value = [value] if shape == "depth" else [value, value]
            containers.append(value)
        # Seventeen binary containers expand to 2**18 - 1 = 262143 nodes.
        category = "JSON value exceeds maximum " + ("depth" if shape == "depth" else "node count")
    else:
        value = [marker] if shape == "list-cycle" else {"FAKE_PRIVATE_KEY": marker}
        containers.append(value)
        if shape == "list-cycle":
            value.append(value)
        elif shape == "dict-cycle":
            value["loop"] = value
        else:
            items = [value]
            value["loop"] = items
            containers.append(items)
        category = "JSON value contains a cycle"
    return value, [(container, container.copy()) for container in containers], category


def assert_graph_unchanged(saved):
    # Shallow snapshots retain original identities, including cycles and sharing.
    for container, before in saved:
        if type(container) is dict:
            assert list(container) == list(before)
            assert all(container[key] is before[key] for key in before)
        else:
            assert len(container) == len(before)
            assert all(actual is expected for actual, expected in zip(container, before))


def assert_payload_free_diagnostics(error, caplog, capsys, *extra):
    diagnostics = list(extra)
    if error is not None:
        diagnostics.extend(traceback.format_exception(error))
        while error is not None:
            diagnostics.extend((str(error), repr(error)))
            error = error.__cause__ or error.__context__
    captured = capsys.readouterr()
    diagnostics.extend((caplog.text, captured.out, captured.err))
    for marker in ("FAKE_PRIVATE_KEY", "FAKE_PRIVATE_SCHEMA_DESCRIPTION",
                   "FAKE_PRIVATE_STRUCTURAL_CALL", "FAKE_PRIVATE_RESULT_MARKER"):
        assert all(marker not in diagnostic for diagnostic in diagnostics)


def test_excess_arguments_fail_before_entry_and_preserve_detached_original_facts(caplog, capsys):
    arguments = json.dumps({"FAKE_PRIVATE_KEY": [None] * 199998})  # 200001 nodes
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def collect(**kwargs):
        effects.append(kwargs)
        return {"nested": [kwargs, []]}

    registry.register("collect", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", {"type": "object"}, collect)
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL", "collect", arguments)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    assert_payload_free_diagnostics(None, caplog, capsys, result["output"], repr(result["output"]))
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(proposal["call_id"], "collect", "{}"))) == "duplicate_call"
    assert effects == []
    assert observations == retained
    accepted = registry.dispatch(call("fresh-valid", "collect", '{"items":[{"ok":true}]}'))
    assert json.loads(accepted["output"]) == {"nested": [{"items": [{"ok": True}]}, []]}
    assert effects == [{"items": [{"ok": True}]}]
    assert observations[:2] == retained
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    observations[0]["call"]["arguments"] = "observer mutation"
    assert observations[1] == retained[1]


@pytest.mark.parametrize("first,second", [("depth", "nodes"), ("nodes", "dict-cycle"),
                                          ("dict-cycle", "depth")])
def test_registration_reports_the_first_structural_failure(first, second):
    early, saved, category = rejected_json_graph(first)
    late, later_saved, _ = rejected_json_graph(second)
    registry = ToolRegistry()
    schema = {"type": "object", "enum": [{"first": early, "second": late}]}
    with pytest.raises(ValueError) as failure:
        registry.register("collect", "Collect", schema, lambda **kwargs: kwargs)
    assert str(failure.value) == "invalid parameters: " + category
    assert registry.specifications() == []
    assert_graph_unchanged(saved + later_saved)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle", "mixed-cycle"])
def test_structural_parameter_rejection_keeps_mixed_batches_atomic_and_diagnostics_safe(
    shape, position, caplog, capsys,
):
    value, saved, category = rejected_json_graph(shape)
    # An object enum with undeclared properties is supported; structure alone
    # rejects this otherwise valid schema, including the shared binary graph.
    schema = {"type": "object", "description": "FAKE_PRIVATE_SCHEMA_DESCRIPTION",
              "enum": [{"FAKE_PRIVATE_KEY": value}]}
    saved.extend((container, container.copy()) for container in (schema, schema["enum"], schema["enum"][0]))
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def existing(amount):
        effects.append(("existing", amount))
        return "original"

    def new(**kwargs):
        effects.append(("new", kwargs))
        return kwargs

    registry.register("existing", "Existing", parameters(), existing)
    before = registry.specifications()
    definitions = [("first", "First", {"type": "object"}, new),
                   ("second", "Second", {"type": "object"}, new)]
    definitions.insert(position, ("rejected", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", schema, new))
    with pytest.raises(ValueError) as failure:
        registry.register_many(definitions)
    assert str(failure.value) == "invalid parameters: " + category
    assert_payload_free_diagnostics(failure.value, caplog, capsys)
    assert registry.specifications() == before
    assert effects == observations == []
    assert_graph_unchanged(saved)
    assert json.loads(registry.dispatch(call("existing-fresh", "existing"))["output"]) == "original"
    registry.register("first", "Deliberate valid registration", {"type": "object"}, new)
    assert json.loads(registry.dispatch(call("new-fresh", "first", '{"nested":[{},[]]}'))["output"]) == {
        "nested": [{}, []],
    }
    assert effects == [("existing", 2), ("new", {"nested": [{}, []]})]


@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle", "mixed-cycle"])
def test_structural_result_rejection_retains_effect_and_detached_facts_without_retry(shape, caplog, capsys):
    value, saved, _ = rejected_json_graph(shape)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", parameters(), increment)
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL")
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_result"
    assert effects == [2]
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert_payload_free_diagnostics(None, caplog, capsys, result["output"], repr(result["output"]))
    assert_graph_unchanged(saved)
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(proposal["call_id"], arguments='{"amount":9}'))) == "duplicate_call"
    assert effects == [2]
    assert observations == retained
    # A later valid result and fresh identity do not alter the earlier facts.
    value = {"nested": [{}, [], {"ok": True}]}
    assert json.loads(registry.dispatch(call("deliberate-fresh", arguments='{"amount":3}'))["output"]) == value
    assert effects == [2, 3]
    assert observations[:2] == retained
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    observations[0]["call"]["arguments"] = "observer mutation"
    assert observations[1] == retained[1]


def test_small_shared_subtrees_expand_into_equal_independent_json_occurrences():
    shared = [{"value": "kept"}, []]
    value = {"left": shared, "right": shared}
    schema = {"type": "object", "enum": [value]}
    effects = []
    registry = ToolRegistry()

    def echo(**kwargs):
        effects.append(kwargs)
        return value

    registry.register("echo", "Echo shared evidence", schema, echo)
    specification = registry.specifications()[0]["parameters"]
    expected = {"left": [{"value": "kept"}, []], "right": [{"value": "kept"}, []]}
    assert specification == {"type": "object", "enum": [expected]}
    assert specification["enum"][0]["left"] is not specification["enum"][0]["right"]
    output = registry.dispatch(call(name="echo", arguments=json.dumps(expected)))
    decoded = json.loads(output["output"])
    assert decoded == expected
    assert decoded["left"] is not decoded["right"]
    assert decoded["left"][0] is not decoded["right"][0]
    assert effects == [expected]
    assert effects[0]["left"] is not effects[0]["right"]
    assert value["left"] is value["right"] is shared
    assert shared == [{"value": "kept"}, []]
    decoded["left"][0]["value"] = "changed"
    assert decoded["right"] == [{"value": "kept"}, []]
    assert shared == [{"value": "kept"}, []]


def test_nested_json_admission_preserves_default_direct_tool_continuation():
    from plaino.session import ToolObservations, TurnRunner

    # A deterministic Responses protocol peer; the registry and direct runner
    # remain real. This verifies local continuation, not provider conformance.
    requests, effects = [], []
    raw_call = {"type": "function_call", "call_id": "nested-call", "name": "collect",
                "arguments": '{"labels":[{"text":"caf\\u00e9","selected":true}]}'}
    message = {"type": "message", "role": "assistant",
               "content": [{"type": "output_text", "text": "Collected."}]}
    responses = iter([
        {"id": "r1", "status": "completed", "output": [raw_call]},
        {"id": "r2", "status": "completed", "output": [message]},
    ])

    class Client:
        def create(self, payload):
            requests.append(deepcopy(payload))
            return next(responses)

    observations = ToolObservations()
    registry = ToolRegistry(observe=observations)

    def collect(labels):
        effects.append(deepcopy(labels))
        return {"collected": labels, "metadata": {"empty": [], "optional": None}}

    schema = {"type": "object", "properties": {
        "labels": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "selected": {"type": "boolean"},
        }, "required": ["text", "selected"], "additionalProperties": False}},
    }, "required": ["labels"], "additionalProperties": False}
    registry.register("collect", "Collect selected labels", schema, collect)
    result = TurnRunner(Client(), registry, tool_observations=observations).run("direct", "Collect labels")
    assert effects == [[{"text": "caf\u00e9", "selected": True}]]
    assert requests[0]["tools"] == requests[1]["tools"] == registry.specifications()
    assert requests[0]["tools"][0]["parameters"] == schema
    assert requests[1]["previous_response_id"] == "r1"
    assert requests[1]["input"] == [{
        "type": "function_call_output", "call_id": "nested-call",
        "output": '{"collected":[{"text":"caf\\u00e9","selected":true}],"metadata":{"empty":[],"optional":null}}',
    }]
    assert result.response_ids == ("r1", "r2")
    assert result.messages[-1] == {"role": "assistant", "content": "Collected."}
    assert [event["phase"] for event in observations.events()] == ["attempted", "completed"]


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("location", ["value", "key"])
def test_non_scalar_results_retain_actual_failure_and_effect_without_retry(surrogate, location):
    value = {"nested": [{"value": surrogate} if location == "value" else {surrogate: "value"}]}
    original_value = deepcopy(value)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "Increment", parameters(), increment)
    proposal = call()
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_result"
    assert effects == [2]
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert value == original_value
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert effects == [2]
    assert len(observations) == 2
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    assert observations[0]["call"]["arguments"] == '{"amount":2}'
    assert observations[1]["call"]["arguments"] == '{"amount":2}'
    assert error_code(observations[1]["result"]) == "invalid_result"


@pytest.mark.parametrize("arguments,decoded,encoded", [
    ('{"value":"\U0001f600"}', "\U0001f600", r'{"value":"\ud83d\ude00"}'),
    (r'{"value":"\ud834\uDD1E"}', "\U0001d11e", r'{"value":"\ud834\udd1e"}'),
    (r'{"value":"\ud800\udc00\uDBFF\uDFFF"}', "\U00010000\U0010ffff",
     r'{"value":"\ud800\udc00\udbff\udfff"}'),
    ('{"value":"e\u0301"}', "e\u0301", r'{"value":"e\u0301"}'),
    (r'{"value":"\\ud800"}', r"\ud800", r'{"value":"\\ud800"}'),
    ('{"value":""}', "", '{"value":""}'),
])
def test_scalar_unicode_preserves_definitions_arguments_results_and_observations(
    arguments, decoded, encoded,
):
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    schema = {"type": "object", "properties": {
        "value": {"type": "string", "description": decoded, "enum": [decoded]},
    }, "required": ["value"]}
    original_schema = deepcopy(schema)

    def echo(value):
        effects.append(value)
        return {"value": value}

    registry.register("echo", "Echo " + decoded, schema, echo)
    proposal = call("identity-\U0001f600", "echo", arguments)
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": proposal["call_id"], "output": encoded}
    assert json.loads(result["output"]) == {"value": decoded}
    assert effects == [decoded]
    assert schema == original_schema
    assert registry.specifications()[0]["parameters"] == original_schema
    assert proposal["arguments"] == arguments
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "completed", "call": proposal, "result": result, "handler_started": True},
    ]


def test_scalar_keys_survive_schema_snapshot_dispatch_and_result_encoding():
    value = {"": "e\u0301", r"\ud800": "\U0010ffff"}
    schema = {"type": "object", "properties": {
        "\U0001f600": {"type": "object", "enum": [value]},
    }, "required": ["\U0001f600"]}
    original_schema = deepcopy(schema)
    received = []
    registry = ToolRegistry()

    def echo(**kwargs):
        received.append(deepcopy(kwargs))
        return kwargs

    registry.register("echo", "Echo scalar keys", schema, echo)
    arguments = r'{"\uD83D\uDE00":{"":"e\u0301","\\ud800":"\uDBFF\uDFFF"}}'
    output = registry.dispatch(call(name="echo", arguments=arguments))
    assert output["output"] == r'{"\ud83d\ude00":{"":"e\u0301","\\ud800":"\udbff\udfff"}}'
    assert received == [{"\U0001f600": value}]
    assert schema == original_schema
    schema["properties"].clear()
    specifications = registry.specifications()
    assert specifications[0]["parameters"] == original_schema
    specifications[0]["parameters"]["required"].clear()
    assert registry.specifications()[0]["parameters"] == original_schema


@pytest.mark.parametrize("value", [None, False, 3, 2.5, "", [], {}, [1, "two", None], {"nested": [True]}])
def test_json_results_are_encoded_without_a_success_wrapper(value):
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: value)
    assert json.loads(registry.dispatch(call())["output"]) == value


@pytest.mark.parametrize("phase", ["attempted", "completed", "failed"])
def test_observer_failure_is_visible_and_does_not_replay_handler(phase):
    effects = []

    def observe(event):
        if event["phase"] == phase:
            event["call"]["arguments"] = "observer mutation"
            raise OSError("observer unavailable")

    registry = ToolRegistry(observe=observe)

    def increment(amount):
        effects.append(amount)
        if phase == "failed":
            raise RuntimeError("handler failed")
        return amount

    registry.register("increment", "Increment", parameters(), increment)
    with pytest.raises(ObservationError) as failure:
        registry.dispatch(call())
    observation = failure.value.observation
    assert observation["phase"] == phase
    assert observation["call"]["arguments"] == '{"amount":2}'
    assert isinstance(failure.value.__cause__, OSError)
    assert effects == ([] if phase == "attempted" else [2])
    if phase == "completed":
        assert json.loads(observation["result"]["output"]) == 2
    elif phase == "failed":
        assert error_code(observation["result"]) == "handler_error"
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == ([] if phase == "attempted" else [2])


def test_concurrent_duplicate_is_rejected_while_original_handler_is_running():
    entered, release = Event(), Event()
    effects = []
    registry = ToolRegistry()

    def increment(amount):
        effects.append(amount)
        entered.set()
        assert release.wait(5), "test did not release handler"
        return amount

    registry.register("increment", "Increment", parameters(), increment)
    with ThreadPoolExecutor(max_workers=1) as executor:
        original = executor.submit(registry.dispatch, call())
        try:
            assert entered.wait(5), "handler did not start"
            assert error_code(registry.dispatch(call())) == "duplicate_call"
        finally:
            release.set()
        assert json.loads(original.result(timeout=5)["output"]) == 2
    assert effects == [2]


def test_registry_instances_have_independent_call_id_scopes():
    registries = [ToolRegistry(), ToolRegistry()]
    for registry in registries:
        registry.register("increment", "Increment", parameters(), lambda amount: amount)
        assert json.loads(registry.dispatch(call())["output"]) == 2


def test_async_handlers_are_not_advertised():
    async def handler(amount):
        return amount

    registry = ToolRegistry()
    with pytest.raises(TypeError, match="synchronous"):
        registry.register("increment", "Increment", parameters(), handler)
    assert registry.specifications() == []


@pytest.fixture(params=["coroutine", "async_generator", "generator"])
def deferred_handlers(request):
    effects = []

    async def coroutine(amount):
        effects.append(amount)
        return amount

    async def async_generator(amount):
        effects.append(amount)
        yield amount

    def generator(amount):
        effects.append(amount)
        yield amount

    class Coroutine:
        async def __call__(self, amount):
            effects.append(amount)
            return amount

    class AsyncGenerator:
        async def __call__(self, amount):
            effects.append(amount)
            yield amount

    class Generator:
        def __call__(self, amount):
            effects.append(amount)
            yield amount

    functions = {"coroutine": coroutine, "async_generator": async_generator, "generator": generator}
    instances = {"coroutine": Coroutine(), "async_generator": AsyncGenerator(), "generator": Generator()}
    return functions[request.param], instances[request.param], effects


@pytest.mark.parametrize("form", [
    "function", "bound_method", "instance", "partial_function", "partial_bound_method", "partial_instance",
    "subclass", "subclass_bound_method", "partial_subclass", "inherited_subclass",
    "transparent_subclass",
])
@pytest.mark.parametrize("registration", ["single", "batch_first", "batch_last"])
def test_deferred_definitions_are_rejected_without_publication_or_execution(
    deferred_handlers, form, registration,
):
    function, instance, deferred_effects = deferred_handlers
    marker = "FAKE_PRIVATE_HANDLER_MARKER"
    function.__name__ = function.__qualname__ = marker
    instance.private = marker
    type(instance).__repr__ = lambda self: self.private
    def wrapped(amount):
        deferred_effects.append(("wrapped", amount))
        return amount

    class DeferredPartial(partial):
        __call__ = type(instance).__call__

    class InheritedPartial(DeferredPartial):
        pass

    class TransparentPartial(partial):
        pass

    subclass = DeferredPartial(wrapped)
    subclass.private = marker
    DeferredPartial.__repr__ = lambda self: self.private
    handlers = {
        "function": function, "bound_method": instance.__call__, "instance": instance,
        "subclass": subclass, "subclass_bound_method": subclass.__call__,
        "inherited_subclass": InheritedPartial(wrapped),
        "transparent_subclass": TransparentPartial(function),
    }
    handler = handlers[form.removeprefix("partial_")]
    if form.startswith("partial_"):
        handler = partial(handler, amount=2)

    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("existing", "Existing", parameters(), lambda amount: effects.append(("existing", amount)))
    before = registry.specifications()
    invalid = ("deferred", "Deferred", parameters(), handler)
    valid = ("new", "New", parameters(), lambda amount: effects.append(("new", amount)))
    with pytest.raises(TypeError) as failure:
        if registration == "single":
            registry.register(*invalid)
        else:
            registry.register_many([invalid, valid] if registration == "batch_first" else [valid, invalid])
    assert str(failure.value) == "handler must be a synchronous callable"
    assert marker not in "".join(traceback.format_exception(failure.value))
    assert registry.specifications() == before == [{
        "type": "function", "name": "existing", "description": "Existing",
        "parameters": parameters(), "strict": False,
    }]
    assert deferred_effects == effects == observations == []
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) is None
    assert effects == [("existing", 2)]
    assert deferred_effects == []
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


@pytest.mark.parametrize("form", [
    "function", "bound_method", "instance", "partial_instance", "transparent_subclass", "builtin",
])
def test_synchronous_handler_forms_remain_usable(form):
    effects, observations = [], []

    def __call__(amount):
        effects.append(amount)
        return amount * 2

    class Handler:
        def __call__(self, amount):
            return __call__(amount)

    class TransparentPartial(partial):
        pass

    instance = Handler()
    handlers = {
        "function": __call__, "bound_method": instance.__call__, "instance": instance,
        "partial_instance": partial(instance, amount=2), "builtin": pow,
        "transparent_subclass": TransparentPartial(__call__),
    }
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", {"type": "object"}, handlers[form])
    assert [tool["name"] for tool in registry.specifications()] == ["increment"]
    assert effects == observations == []
    arguments = '{"base":2,"exp":2}' if form == "builtin" else '{"amount":2}'
    assert json.loads(registry.dispatch(call(arguments=arguments))["output"]) == 4
    assert effects == ([] if form == "builtin" else [2])
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


@pytest.mark.parametrize("form", ["instance", "bound_method", "partial_instance", "inherited_instance"])
@pytest.mark.parametrize("registration", ["single", "batch"])
def test_synchronous_partial_override_can_materialize_generator_results(form, registration):
    effects, observations = [], []

    def rows(amount):
        effects.append(("row", amount))
        yield {"amount": amount}

    class CollectRows(partial):
        def __call__(self, amount):
            effects.append(("collect", amount))
            return list(super().__call__(amount=amount))

    class InheritedCollectRows(CollectRows):
        pass

    instance = CollectRows(rows)
    # Keep the instance state so partial() preserves this callable rather than
    # flattening it to rows and discarding the materializing override.
    instance.description = "Collect rows"
    handlers = {
        "instance": instance, "bound_method": instance.__call__,
        "partial_instance": partial(instance, amount=2),
        "inherited_instance": InheritedCollectRows(rows),
    }
    registry = ToolRegistry(observe=observations.append)
    definition = ("increment", instance.description, parameters(), handlers[form])
    if registration == "single":
        registry.register(*definition)
    else:
        registry.register_many([definition])
    assert registry.specifications() == [{
        "type": "function", "name": "increment", "description": "Collect rows",
        "parameters": parameters(), "strict": False,
    }]
    assert effects == observations == []
    assert json.loads(registry.dispatch(call())["output"]) == [{"amount": 2}]
    assert effects == [("collect", 2), ("row", 2)]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


def test_caller_can_retain_attempt_and_failed_outcome_in_real_json_lines(tmp_path):
    journal = tmp_path / "observations.jsonl"
    effect_file = tmp_path / "effect.txt"

    def retain(observation):
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(observation) + "\n")

    def increment(amount):
        effect_file.write_text(str(amount), encoding="utf-8")
        raise OSError("failed after writing")

    registry = ToolRegistry(observe=retain)
    registry.register("increment", "Increment", parameters(), increment)
    output = registry.dispatch(call())
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [record["phase"] for record in records] == ["attempted", "failed"]
    assert records[-1]["result"] == output
    assert error_code(output) == "handler_error"
    assert effect_file.read_text(encoding="utf-8") == "2"
    retained = journal.read_bytes()
    assert error_code(registry.dispatch(call(arguments='{"amount":9}'))) == "duplicate_call"
    assert journal.read_bytes() == retained
    assert effect_file.read_text(encoding="utf-8") == "2"


def test_reentrant_dispatch_during_attempt_cannot_invoke_handler_twice():
    duplicates = []
    effects = []

    def observe(event):
        if event["phase"] == "attempted":
            duplicates.append(registry.dispatch(event["call"]))

    registry = ToolRegistry(observe=observe)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    assert json.loads(registry.dispatch(call())["output"]) is None
    assert error_code(duplicates[0]) == "duplicate_call"
    assert effects == [2]


def test_enum_uses_structural_json_equality_and_preserves_boolean_types():
    registry = ToolRegistry()
    registry.register("choose", "Choose", {
        "type": "object", "properties": {
            "value": {"type": "object", "enum": [{"a": 1, "b": [False]}]},
        }, "required": ["value"], "additionalProperties": False,
    }, lambda value: value)
    output = registry.dispatch(call("one", "choose", '{"value":{"b":[false],"a":1.0}}'))
    assert json.loads(output["output"]) == {"b": [False], "a": 1.0}
    output = registry.dispatch(call("two", "choose", '{"value":{"b":[0],"a":1}}'))
    assert error_code(output) == "invalid_arguments"


def test_coroutine_returned_by_sync_handler_is_rejected_without_running_it():
    effects = []

    async def deferred(amount):
        effects.append(amount)

    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: deferred(amount))
    assert error_code(registry.dispatch(call())) == "invalid_result"
    assert effects == []


@pytest.mark.parametrize("deferred_handlers", ["coroutine", "async_generator", "generator"], indirect=True)
def test_sync_wrapper_keeps_its_effect_when_deferred_result_is_rejected(deferred_handlers, tmp_path):
    deferred, _, deferred_effects = deferred_handlers
    effect_file = tmp_path / "effects.txt"
    observations = []

    def increment(amount):
        with effect_file.open("a", encoding="utf-8") as stream:
            stream.write(f"{amount}\n")
        return deferred(amount)

    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), increment)
    assert not effect_file.exists()
    assert observations == []
    result = registry.dispatch(call())
    assert error_code(result) == "invalid_result"
    assert effect_file.read_text(encoding="utf-8") == "2\n"
    assert deferred_effects == []
    assert [event["phase"] for event in observations] == ["attempted", "failed"]
    assert observations[-1]["handler_started"] is True
    assert observations[-1]["result"] == result
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(arguments='{"amount":9}'))) == "duplicate_call"
    assert observations == retained
    assert effect_file.read_text(encoding="utf-8") == "2\n"
    assert deferred_effects == []


def test_async_callable_observer_cannot_silently_skip_retention():
    effects = []

    class Observer:
        async def __call__(self, observation):
            effects.append(observation)

    registry = ToolRegistry(observe=Observer())
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    with pytest.raises(ObservationError) as failure:
        registry.dispatch(call())
    assert failure.value.observation["phase"] == "attempted"
    assert effects == []


def test_documented_example_runs():
    # Exercise the maintained public example rather than maintaining another copy.
    from pathlib import Path

    guide = Path(__file__).resolve().parents[1] / "docs" / "tools.md"
    for block in guide.read_text(encoding="utf-8").split("```python\n")[1:]:
        example = block.split("```", 1)[0]
        exec(compile(example, str(guide), "exec"), {})
