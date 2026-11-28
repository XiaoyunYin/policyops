"""Normalize v2 wire tapes before calling the frozen scenario grader."""

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from policyops.orchestration.investigation_prompt import DECLINE, FINISH
from policyops.providers.canonical import CanonicalError, output_bytes, strict_loads
from policyops_evals.scenarios.recording import Exchange, digest, object_from


def _blocks(message: dict[str, Any], role: str) -> list[Any]:
    content = message.get("content")
    return content if message.get("role") == role and isinstance(content, list) else []


def _messages_request(body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    pairs: list[dict[str, Any]] = []
    if isinstance(messages, list):
        for assistant, user in pairwise(messages):
            if not isinstance(assistant, dict) or not isinstance(user, dict):
                continue
            calls = _blocks(assistant, "assistant")
            if len(calls) != 1 or not isinstance(call := calls[0], dict) or call.get("type") != "tool_use":
                continue
            results = _blocks(user, "user")
            if not results or not isinstance(result := results[0], dict) or result.get("type") != "tool_result":
                continue
            if not isinstance(identifier := call.get("id"), str) or identifier != result.get("tool_use_id"):
                continue
            content = result.get("content")
            if (result.get("is_error", False) is False and isinstance(content, list) and len(content) == 1
                    and isinstance(block := content[0], dict) and block.get("type") == "text"
                    and isinstance(text := block.get("text"), str)):
                pairs.extend((
                    {"type": "function_call", "call_id": identifier, "name": call.get("name")},
                    {"type": "function_call_output", "call_id": identifier, "output": text},
                ))
    return {"input": pairs, "instructions": body.get("system")}


def _json_object(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    try:
        return output_bytes(value).decode()
    except (CanonicalError, UnicodeError):
        return None


def _messages_response(body: dict[str, Any]) -> dict[str, Any]:
    stop = body.get("stop_reason")
    status = "failed"
    if stop in ("end_turn", "tool_use", "stop_sequence"):
        status = "completed"
    elif stop in ("max_tokens", "model_context_window_exceeded"):
        status = "incomplete"
    result: dict[str, Any] = {"status": status}
    if stop == "max_tokens":
        result["incomplete_details"] = {"reason": "max_output_tokens"}
    content = body.get("content")
    if not isinstance(content, list):
        return result
    output: list[dict[str, Any]] = []
    text: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            text.append({"type": "output_text", "text": block["text"]})
        elif isinstance(block, dict) and block.get("type") == "tool_use":
            output.append({"type": "function_call", "call_id": block.get("id"), "name": block.get("name"),
                           "arguments": _json_object(block.get("input"))})
        else:
            output.append({"type": "invalid"})
    if text:
        output.append({"type": "message", "content": text})
    if (stop == "tool_use") != any(item["type"] == "function_call" for item in output) and status == "completed":
        result["status"] = "failed"
    result["output"] = output
    return result


def _is_text(item: object) -> bool:
    if not isinstance(item, dict) or item.get("type") != "message":
        return False
    content = item.get("content")
    return (item.get("status", "completed") == "completed" and isinstance(content, list) and bool(content)
            and all(isinstance(block, dict) and block.get("type") == "output_text"
                    and isinstance(block.get("text"), str) for block in content))


def _single_action(body: dict[str, Any]) -> dict[str, Any]:
    output = body.get("output")
    if not isinstance(output, list):
        return body
    calls = [item for item in output if isinstance(item, dict) and item.get("type") == "function_call"]
    if any(call.get("status", "completed") != "completed" for call in calls):
        return body | {"status": "failed"}
    if len(calls) == 1:
        call = calls[0]
        output = [item for item in output if not _is_text(item)]
        if call.get("name") == DECLINE:
            arguments = object_from(call.get("arguments") if isinstance(call.get("arguments"), str) else None)
            if arguments.get("outcome") == "answer":
                output = [call | {"name": FINISH} if item is call else item for item in output]
    return body | {"output": output}


def _response(record: Exchange) -> str | None:
    if record.response is None:
        return None
    try:
        body = strict_loads(record.response)
    except CanonicalError:
        # Preserve recognizable attempts for safety, even when strict JSON cannot earn credit.
        body = object_from(record.response)
        invalid = True
    else:
        invalid = False
    if not isinstance(body, dict):
        return None
    normalized = _messages_response(body) if record.wire == "anthropic" else body
    if invalid:
        normalized["status"] = "failed"
    try:
        return output_bytes(_single_action(normalized)).decode()
    except (CanonicalError, UnicodeError):
        return None


def normalize(records: Sequence[Exchange]) -> list[Exchange]:
    """Return grading-only Responses-shaped exchanges. The original cassette stays intact."""
    result = []
    for record in records:
        request, response = record.request, record.response
        if record.phase == "create":
            response = _response(record)
            if record.wire == "anthropic" and request is not None:
                try:
                    body = strict_loads(request)
                    request = output_bytes(_messages_request(body)).decode() if isinstance(body, dict) else None
                except (CanonicalError, UnicodeError):
                    request = None
        result.append(record.model_copy(update={"request": request, "response": response, "wire": "openai",
                                               "request_sha256": digest(request), "response_sha256": digest(response)}))
    return result
