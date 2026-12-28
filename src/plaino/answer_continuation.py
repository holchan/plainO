"""Opt-in Responses presentation for one tool batch followed by an answer."""

from .providers import ResponsesProvider


class AnswerContinuation(ResponsesProvider):
    """Use with max_tool_rounds=1 on an endpoint that retains response parents."""

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Preview the detached request used by create or stream, without sending."""
        request = super().validate_request(payload, streaming=streaming)
        inputs = request["input"]
        if "previous_response_id" not in request:
            if isinstance(inputs, list) and any(
                item.get("type") == "function_call_output" for item in inputs
            ):
                raise ValueError("function results require a response parent")
            return request

        if not isinstance(inputs, list) or not inputs:
            raise ValueError("an answer requires a nonempty batch of function results")
        seen: set[str] = set()
        for item in inputs:
            if item.keys() != {"type", "call_id", "output"}:
                raise ValueError("an answer accepts only canonical function result fields")
            if item.get("type") != "function_call_output" or not isinstance(item.get("output"), str):
                raise ValueError("an answer accepts only string function results")
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
                raise ValueError("function results require unique nonblank call IDs")
            seen.add(call_id)
        request.pop("tools", None)
        return request
