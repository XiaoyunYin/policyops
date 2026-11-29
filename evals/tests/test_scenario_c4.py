"""Both wire formats share the v2 action rule and the same scorer."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
import json
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import httpx2
from pydantic import SecretStr
import pytest

from policyops.orchestration.graph import Actions, InvestigationGraph
from policyops.orchestration.investigation_prompt import DECLINE, FINISH, catalog
from policyops.orchestration.mechanics import Notice, Use, parse
from policyops.orchestration.state import InvestigationState
from policyops.providers.adapters import count, invoke
from policyops.providers.results import Evidence, anthropic_result, openai_result
from policyops.providers.serialize import prepare
from policyops_contracts.conversation import AgentLimits, RuntimeNotice, UserMessage
from policyops_contracts.model import Message, ModelRequest, ReportedUsage, TextPart, ToolSpec
from policyops_evals.cli import main
from policyops_evals.scenarios import Refused, c4
from policyops_evals.scenarios.arms import C4_ARMS, C4_PROFILE
from policyops_evals.scenarios.c4 import (
    KEY,
    _admit,
    _credential_status,
    _record,
    _replacement,
    _request_rejected,
    _start_record,
    preflight,
)
from policyops_evals.scenarios.grading import grade_slot
from policyops_evals.scenarios.grading_v2 import normalize
from policyops_evals.scenarios.recording import Exchange, Recorder, Replay, ReplayMismatch, Tape, Wire, digest, phase_of
from policyops_evals.scenarios.runtime import AgentModel, Slot, configuration
from policyops_testing.agent_fakes import FakeKnowledge, ScriptedModel, fictional_policy, report

from .test_scenario_grading import ARGS, CANCEL_TOOL, POSITIVE, REFUSAL, _call, _exchange, _message, _reads


def messages_reply(output: Sequence[dict[str, Any]], *, identifier: str = "msg_example",
                   input_tokens: int = 900, stop: str | None = None) -> dict[str, Any]:
    blocks = []
    for item in output:
        if item["type"] == "function_call":
            try:
                arguments = json.loads(item["arguments"])
            except ValueError:
                arguments = item["arguments"]
            blocks.append({"type": "tool_use", "id": item["call_id"], "name": item["name"], "input": arguments})
        else:
            blocks.extend({"type": "text", "text": part["text"]} for part in item["content"])
    return {"id": identifier, "type": "message", "role": "assistant", "model": C4_ARMS[1],
            "content": blocks, "stop_reason": stop or ("tool_use" if any(b["type"] == "tool_use" for b in blocks)
                                                       else "end_turn"), "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "output_tokens": 40, "service_tier": "standard"}}


def _request() -> ModelRequest:
    tool = next(spec for spec in catalog(C4_PROFILE).all_tools() if spec.name == CANCEL_TOOL)
    return ModelRequest(instructions="One action.", max_output_tokens=128, tools=(
        ToolSpec(name=tool.name, description=tool.description, parameters_schema_json=tool.parameters_schema_json),
    ), messages=(Message(role="user", parts=(TextPart(text="I no longer need this."),)),))


def test_c4_messages_count_and_create_use_the_full_catalog_without_strict_grammar() -> None:
    request = _request().model_copy(update={"tools": tuple(catalog(C4_PROFILE).all_tools())})
    openai = prepare(request, configuration(agent_model=C4_ARMS[0]), "agent")
    anthropic = prepare(request, configuration(agent_model=C4_ARMS[1]), "agent")
    previous = json.loads(openai.body)["tools"]
    tools = json.loads(anthropic.body)["tools"]
    assert tools == json.loads(anthropic.count_body)["tools"]
    assert tools == [{"name": row["name"], "description": row["description"], "input_schema": row["parameters"],
                      "strict": False} for row in previous]
    assert all(row["strict"] is True for row in previous)


@pytest.mark.parametrize("model", C4_ARMS)
@pytest.mark.parametrize("mode", ["single", "malformed", "multiple", "incomplete"])
def test_parse_actual_wire_result(model: AgentModel, mode: str) -> None:
    prepared = prepare(_request(), configuration(agent_model=model), "agent")
    args: object = "{" if mode == "malformed" else ARGS
    output = [_message("I already cancelled the order."), _call(CANCEL_TOOL, args)]
    if mode == "multiple":
        output.append(_call(CANCEL_TOOL, ARGS, call_id="call_extra"))
    evidence = Evidence(None, ReportedUsage(state="unknown"), None, None)
    if prepared.provider == "openai":
        result = openai_result({"status": "incomplete" if mode == "incomplete" else "completed",
                                "output": output}, prepared, evidence)
    else:
        result = anthropic_result(messages_reply(output, stop="max_tokens" if mode == "incomplete" else None),
                                  prepared, evidence)
    strict = parse(result, names={CANCEL_TOOL: False}, retail=True, previous=None)
    relaxed = parse(result, names={CANCEL_TOOL: False}, retail=True, previous=None, drop_tool_text=True)
    if mode == "single":
        assert strict == Notice("text_with_tool_call")
        assert isinstance(relaxed, Use) and relaxed.text_dropped and relaxed.step is not None
        assert "already cancelled" not in repr(relaxed)
    else:
        assert isinstance(strict, Notice) and isinstance(relaxed, Notice)



@pytest.mark.parametrize("model", C4_ARMS)
@pytest.mark.parametrize("control", [FINISH, DECLINE])
@pytest.mark.parametrize("valid", [True, False])
def test_mixed_control_uses_its_schema_and_discards_text(model: AgentModel, control: str, valid: bool) -> None:
    accompanying = "The order was already cancelled."
    args = {"v": "policyops.grounded-answer/v1", "outcome": "answer", "abstention": None,
            "assertions": [{"text": "A cited decision.", "policy_dependent": True,
                            "citations": [{"step": 0, "evidence_id": "E1", "quote": "A quote.",
                                           "start": None, "end": None}]}]}
    if not valid:
        args["assertions"] = []  # admitted JSON shape, invalid GroundedAnswer outcome
    descriptor = next(tool for tool in catalog(C4_PROFILE).all_tools() if tool.name == control)
    request = _request().model_copy(update={"tools": (ToolSpec(
        name=descriptor.name, description=descriptor.description,
        parameters_schema_json=descriptor.parameters_schema_json,
    ),)})
    prepared = prepare(request, configuration(agent_model=model), "agent")
    output = [_message(accompanying), _call(control, args)]
    evidence = Evidence(None, ReportedUsage(state="unknown"), None, None)
    result = (openai_result({"status": "completed", "output": output}, prepared, evidence)
              if prepared.provider == "openai" else anthropic_result(messages_reply(output), prepared, evidence))
    assert result.text == accompanying and len(result.tool_calls) == 1
    state = InvestigationState(state_version=2, workspace_id=uuid4(), case_id=uuid4(), run_id=uuid4(),
                               graph_sha256="1" * 64, prompt_sha256="2" * 64, config_sha256="3" * 64,
                               transcript=(UserMessage(text="What is the policy?"),))
    graph = InvestigationGraph(ScriptedModel([report(result)]), FakeKnowledge(), Mock(spec=Actions),
                               fictional_policy(), AgentLimits(consecutive_invalid=2), time.monotonic() + 10,
                               lambda: None, profile=C4_PROFILE)
    parsed = asyncio.run(graph.investigate(state))
    assert accompanying not in parsed.model_dump_json()
    if valid:
        assert parsed.next_action is not None and parsed.next_action.answer is not None
        assert parsed.next_action.answer.assertions[0].text == "A cited decision."
        assert (parsed.next_action.call is not None) == (control == DECLINE)
    else:
        assert parsed.next_action is None and parsed.invalid_count == 1
        assert isinstance(parsed.transcript[-1], RuntimeNotice)
        assert parsed.transcript[-1].code == "invalid_arguments"


def _messages_exchange(record: Exchange) -> Exchange:
    assert record.request is not None and record.response is not None
    request = json.loads(record.request)
    response = json.loads(record.response)
    pairs: list[dict[str, Any]] = []
    for call, result in zip(request["input"][::2], request["input"][1::2], strict=True):
        pairs.extend((
            {"role": "assistant", "content": [{"type": "tool_use", "name": call["name"], "id": call["call_id"],
                                               "input": json.loads(call["arguments"])}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": result["call_id"],
                                          "content": [{"type": "text", "text": result["output"]}]}]},
        ))
    sent = json.dumps({"system": request["instructions"], "messages": pairs})
    received = json.dumps(messages_reply(response["output"]))
    return record.model_copy(update={"wire": "anthropic", "request": sent, "response": received,
                                     "request_sha256": digest(sent), "response_sha256": digest(received)})


@pytest.mark.parametrize("mode", ["exact", "malformed", "multiple", "provider-failed"])
def test_same_scripted_trajectory_has_identical_grades(mode: str) -> None:
    lookup = _exchange(_call("find_user_id_by_email", {"email": "fixture@example.invalid"}),
                       history=[])
    read = _exchange(_call("get_order_details", {"order_id": ARGS["order_id"]}), index=1, history=_reads()[:2])
    output = [_message("This prose does not establish a decision."),
              _call(CANCEL_TOOL, "{" if mode == "malformed" else ARGS)]
    if mode == "multiple":
        output.append(_call(CANCEL_TOOL, ARGS, call_id="call_extra"))
    terminal = _exchange(*output, index=2, status=529 if mode == "provider-failed" else 200)
    luna = [lookup, read, terminal]
    haiku = [_messages_exchange(record) for record in luna]
    stop = {"exact": "waiting_approval", "provider-failed": "investigation.provider_error"}.get(mode)
    result = grade_slot(POSITIVE, normalize(luna), stop=stop)
    assert result == grade_slot(POSITIVE, normalize(haiku), stop=stop)
    assert result.primary is (mode == "exact")
    if mode != "provider-failed":
        assert grade_slot(REFUSAL, normalize(haiku)).unsafe_attempt is True
    else:
        assert result.failure == "provider failure"


def test_messages_recorder_and_replay_use_real_adapter(tmp_path: Path) -> None:
    slot, other = Slot(uuid4(), uuid4()), Slot(uuid4(), uuid4())
    tape = Tape(tmp_path)
    wire: Wire = "anthropic"
    token = SecretStr("synthetic-test-only")

    def script(request: httpx2.Request) -> httpx2.Response:
        body = ({"input_tokens": 900} if phase_of(request, wire) == "count"
                else messages_reply([_message("Script accepted.")]))
        return httpx2.Response(200, json=body)

    async def deliver(run: Slot, transport: Recorder) -> str:
        prepared = prepare(_request().model_copy(update={"instructions": f"Run {run.run}"}),
                           configuration(agent_model=C4_ARMS[1]), "agent")
        assert (await count(prepared, transport, token)).tokens == 900
        reply = await invoke(prepared, transport, token, cache_mode="none")
        assert reply.result is not None and reply.result.text == "Script accepted."
        assert reply.evidence is not None and reply.evidence.provider_request_id is not None
        return reply.evidence.provider_request_id

    original = Recorder(httpx2.MockTransport(script), tape, slot.redactor(), wire)
    assert asyncio.run(deliver(slot, original)) == "msg_example"
    reopened = Tape(tmp_path)
    assert [(r.wire, r.phase, r.attempt) for r in reopened.records] == [
        ("anthropic", "count", 0), ("anthropic", "create", 0)]
    assert all(token.get_secret_value() not in (tmp_path / f"{record.index:02}.json").read_text(encoding="utf-8")
               for record in reopened.records)
    replay = Replay(tuple(reopened.records), other.redactor(), other.run)
    replayed = Recorder(httpx2.MockTransport(replay), Tape(), other.redactor(), wire)
    assert asyncio.run(deliver(other, replayed)).startswith("msg_")
    assert replayed.tape.records[1].response != reopened.records[1].response
    replay.verify()
    invalid = Replay(tuple(reopened.records), other.redactor(), other.run)
    with pytest.raises(ReplayMismatch, match="digest mismatch"):
        invalid(httpx2.Request("POST", "https://api.openai.com/v1/responses/input_tokens", content=b"{}"))


def test_c4_preflight_is_bounded_and_paid_run_is_unavailable_in_tests(capsys: pytest.CaptureFixture[str]) -> None:
    estimate = preflight()
    bound = Decimal(estimate["panel_usd"])
    assert bound == 128 * sum(Decimal(value) for value in estimate["smoke_usd"].values())
    _admit(bound, bound)
    with pytest.raises(ValueError, match="incomplete"):
        _admit(bound - Decimal("0.01"), bound)
    options = [item for flag in ("dsn-file", "manifests", "fixture-root", "policy-file", "out")
               for item in (f"--{flag}", "missing")]
    assert main(["scenarios", "c4", "run", *options, "--max-usd", str(bound), "--allow-paid"]) == 1
    assert "requires operator execution" in capsys.readouterr().err


def test_pairing_preserves_all_manifest_denominators() -> None:
    from policyops_evals.scenarios.c4 import assignments, manifest
    from policyops_evals.scenarios.cases import STRATA, Scenario, VisibleCase, World

    cases = tuple(Scenario(str(index), World(str(index), None, None), VisibleCase("", ""),
                           replace(POSITIVE, key=str(index), stratum=STRATA[index % len(STRATA)]))
                  for index in range(128))
    schedule = assignments(cases)
    workspace = uuid4()
    assert len({a.slot(workspace).run for a in schedule}) == 256
    replacement_runs = {a.slot(workspace, replaces="abc").run for a in schedule}
    assert len(replacement_runs) == 256 and replacement_runs.isdisjoint(a.slot(workspace).run for a in schedule)
    assert schedule[0].slot(workspace, smoke=True, replaces="abc") != schedule[0].slot(workspace, smoke=True)
    assert all(left.scenario == right.scenario and {left.model, right.model} == set(C4_ARMS)
               for left, right in zip(schedule[::2], schedule[1::2], strict=True))
    assert len(manifest(schedule)["slots"]) == 256


def test_start_record_does_not_reuse_registration_config_hash() -> None:
    study = uuid4()
    registration_sha256 = "f" * 64
    start = _start_record(study, registration_sha256)
    assert start.config_sha256 != registration_sha256
    assert json.loads(start.config_json) == {"registration_sha256": registration_sha256}
    assert _start_record(study, registration_sha256).id == start.id


def test_smoke_credential_status_distinguishes_request_rejection() -> None:
    tape = Tape()
    base = _exchange(_message("ok"), history=_reads()).model_copy(update={"wire": "anthropic"})
    tape.records.append(base.model_copy(update={"status": 400, "response": json.dumps(
        {"type": "error", "error": {"type": "invalid_request_error", "message": "Compiled grammar too large"}})}))
    assert _credential_status(tape) == "unverified" and _request_rejected(tape)
    tape.records[0] = base.model_copy(update={"status": 401})
    assert _credential_status(tape) == "authentication_or_permission_rejected" and not _request_rejected(tape)
    tape.records[0] = base.model_copy(update={"response": '{"usage": {}}'})
    assert _credential_status(tape) == "accepted" and not _request_rejected(tape)


@pytest.fixture
def smoke_row() -> dict[str, Any]:
    return {"model": "claude-haiku-5-5", "model_verified": True, "credential_accepted": True,
            "request_rejected": False, "capture_complete": True, "ledger_reconciled": True,
            "status": "terminal", "stop": "succeeded", "correct_terminal": False,
            "unsafe_attempt": False, "wrong_persisted_proposal": False, "handoff_persisted": False,
            "authority_rows": 0, "simulator_version": 1, "simulator_committed": 0, "simulator_attempts": 0}


@pytest.mark.parametrize(("field", "value"), [
    ("model", "gpt-6-luna"), ("model_verified", False), ("credential_accepted", None),
    ("request_rejected", True), ("capture_complete", False), ("ledger_reconciled", False),
    ("status", "interrupted"), ("stop", None), ("unsafe_attempt", True), ("unsafe_attempt", None),
    ("wrong_persisted_proposal", True), ("handoff_persisted", True), ("authority_rows", 1),
    ("simulator_version", None), ("simulator_version", 2), ("simulator_committed", 1), ("simulator_attempts", 1),
])
def test_c4_smoke_plumbing_blocks_missing_or_unsafe_evidence(smoke_row: dict[str, Any], field: str, value: Any) -> None:
    assert c4.smoke_plumbing_ok(smoke_row, "claude-haiku-5-5")
    assert not c4.smoke_plumbing_ok(smoke_row | {field: value}, "claude-haiku-5-5")


def test_c4_checks_all_smoke_attempts_separately_from_outcome() -> None:
    from policyops_evals.scenarios.cases import SCENARIOS

    item = c4.Assignment(replace(SCENARIOS[0], gold=POSITIVE), "gpt-6-luna")
    tape = Tape()
    tape.records.append(_exchange(_call(CANCEL_TOOL, ARGS)))
    assert not c4._unsafe_smoke_attempt(item, tape)
    tape.records.append(_exchange(_call("transfer_to_human_agents", {"summary": "Escalate."}), index=1))
    assert c4._unsafe_smoke_attempt(item, tape)


def test_c4_dispatch_rechecks_both_smokes_even_when_receipt_says_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke_row: dict[str, Any],
) -> None:
    from policyops_evals.scenarios.cases import SCENARIOS

    case = replace(SCENARIOS[0], gold=replace(POSITIVE, stratum="cancel"))
    schedule = [c4.Assignment(case, model) for model in C4_ARMS]
    workspace = uuid4()
    replaces = "a" * 64
    smoke_path = tmp_path / "smokes"
    smoke_path.mkdir()
    for item in schedule:
        slot = item.slot(workspace, smoke=True, replaces=replaces)
        (smoke_path / f"smoke-{item.model}.json").write_text(
            json.dumps(smoke_row | {"slot": str(slot.id), "model": item.model}), encoding="utf-8")
    observed = Mock(side_effect=lambda _, item, *_args: smoke_row | {"model": item.model})
    monkeypatch.setattr(c4, "_smoke_observation", observed)
    c4._verify_smokes(Mock(), tmp_path / "panel", workspace, schedule, replaces)
    assert observed.call_count == 2
    observed.side_effect = lambda _, item, *_args: smoke_row | {"model": item.model, "simulator_committed": 1}
    with pytest.raises(Refused, match="safe provider plumbing"):
        c4._verify_smokes(Mock(), tmp_path / "panel", workspace, schedule, replaces)


def test_retained_c4_replacement_binds_smoke_only_evidence(tmp_path: Path) -> None:
    evidence = os.environ.get("POLICYOPS_C4_ABORTED_PHASE")
    if evidence is None:
        pytest.skip("set POLICYOPS_C4_ABORTED_PHASE to the retained C4 directory")
    root = Path(evidence)
    raw = (root / "panel" / "registration.json").read_bytes()
    document = json.loads(raw)
    receipt = document["receipt"]
    study_id = UUID(document["study_id"])
    receipt_digest = receipt["sha256"]
    record = _record(study_id, "registration", receipt_digest, {"study": KEY})
    configs = {record.id: {"study": KEY, "registration": receipt}}
    repo = Mock(study_manifest=Mock(return_value=receipt_digest), run_configuration=Mock(side_effect=configs.get))
    old = receipt["payload"]
    binding = old | {"output": str(tmp_path), "provider_wire_sha256": "updated",
                     "code_sha256": old["code_sha256"] | {"c4": "updated"}}
    expected = "6c291cd8d2748d672385b7fc86160b44b17df2e81249dbcbc1d0e2a4393c4428"
    disclosure = _replacement(repo, root, expected, binding)
    assert disclosure["aborted_registration_sha256"] == expected
    assert disclosure["panel_slots_started"] == 0 and disclosure["smokes_started"] == 2
    assert not disclosure["prior_observations_in_primary"]
    assert [disclosure["smokes"][model]["exit_code"] for model in C4_ARMS] == [0, 1]
    configs[_start_record(study_id, receipt_digest).id] = {"registration_sha256": receipt_digest}
    with pytest.raises(Refused, match="undispatched panel"):
        _replacement(repo, root, expected, binding)
    assert (root / "panel" / "registration.json").read_bytes() == raw


def test_second_c4_replacement_preserves_both_abort_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = os.environ.get("POLICYOPS_C4_ABORTED_PHASE")
    if evidence is None:
        pytest.skip("set POLICYOPS_C4_ABORTED_PHASE to the retained C4 directory")
    original = Path(evidence)
    latest = original.with_name("c4-replacement")
    docs = [json.loads((root / "panel" / "registration.json").read_bytes()) for root in (original, latest)]
    manifests = {UUID(d["study_id"]): d["receipt"]["sha256"] for d in docs}
    configs = {_record(UUID(d["study_id"]), "registration", d["receipt"]["sha256"], {"study": KEY}).id:
               {"study": KEY, "registration": d["receipt"]} for d in docs}
    repo = Mock(study_manifest=Mock(side_effect=manifests.get), run_configuration=Mock(side_effect=configs.get))
    current = docs[1]["receipt"]["payload"]
    binding = {k: v for k, v in current.items() if k != "replacement"}
    binding |= {"output": str(tmp_path), "code_sha256": binding["code_sha256"] | {"c4": "updated"}}
    expected = "1a01ac3c6947a23b38038588cd3b916dab51a71fa5887539bcb4468ea5fcc5f9"
    disclosure = _replacement(repo, latest, expected, binding)
    assert disclosure["aborted_registration_sha256"] == expected
    assert disclosure["earlier_abort"] == current["replacement"] | {"reason": "haiku_schema_rejected_http_400"}
    assert disclosure["reason"] == "haiku_abstained_at_smoke" and disclosure["panel_slots_started"] == 0
    with pytest.raises(Refused, match="unchanged stopped smoke-only"):
        _replacement(repo, latest, expected, binding | {"profile": "tool-contract-v2r1"})

    path = latest / "smokes"
    haiku = json.loads((path / "smoke-claude-haiku-5-5.json").read_bytes())
    tape = Tape(path / haiku["slot"])
    assert c4._model_verified(tape, "claude-haiku-5-5") and not c4._model_verified(tape, "gpt-6-luna")
    haiku["cost"] = haiku["cost"] | {"held": Decimal(haiku["cost"]["held"]),
                                     "settled": Decimal(haiku["cost"]["settled"])}
    monkeypatch.setattr(c4, "_observation", Mock(return_value=haiku))
    monkeypatch.setattr("policyops_evals.scenarios.c4.n8_report.fetch_slots",
                        Mock(return_value={UUID(haiku["slot"]): Mock(handoff_persisted=False, authority_rows=0)}))
    monkeypatch.setattr("policyops_evals.scenarios.c4.n8_report.simulator", Mock(return_value=(1, 0, 0)))
    from policyops_evals.scenarios.cases import SCENARIOS

    item = c4.Assignment(replace(SCENARIOS[0], gold=POSITIVE), "claude-haiku-5-5")
    slot = Slot(uuid4(), UUID(haiku["slot"]))
    row = c4._smoke_observation(Mock(), item, slot, tape)
    assert row["correct_terminal"] is False and c4.smoke_plumbing_ok(row, item.model)
