"""Exercise both adapter paths through the same PostgreSQL workbench graph."""

import json
from uuid import uuid4

import httpx2
import pytest

from policyops.orchestration.profile import InvestigationProfile
from policyops.persistence import runs
from policyops.persistence.database import workspace_transaction
from policyops_evals.scenarios.arms import C4_ARMS, C4_PROFILE
from policyops_evals.scenarios.batch import AppBackend, Terminal, _result
from policyops_evals.scenarios.cases import Scenario, Stratum
from policyops_evals.scenarios.grading import grade_slot
from policyops_evals.scenarios.grading_v2 import normalize
from policyops_evals.scenarios.recording import Replay, Tape, object_from, phase_of
from policyops_evals.scenarios.runtime import AgentModel, Handler, Profile, Slot, Summary
from policyops_testing.retrieval_fixtures import World

from .scenario_support import Script, no_authority_or_execution, oracle
from .scenario_support import database as database
from .scenario_support import pinned as pinned
from .scenario_support import profile as profile
from .test_scenario_c4 import messages_reply
from .test_scenario_gate import dev_cases as dev_cases
from .test_scenario_grading import _message


pytestmark = pytest.mark.postgres
ACCOMPANYING_TEXT = "The order was cancelled successfully."


def _responses_script(runtime: Profile, slot: Slot, *, mix_all: bool = False) -> Handler:
    def reply(request: httpx2.Request, index: int) -> dict[str, object] | str:
        step = oracle(request, index)
        assert isinstance(step, dict)
        return step

    script = Script(runtime.tokenizer, reply, prefix=slot.id.hex)

    def handle(request: httpx2.Request) -> httpx2.Response:
        response = script(request)
        if phase_of(request) == "count":
            return response
        body = object_from(response.content)
        if mix_all or body["output"][0]["name"] == "cancel_pending_order":
            body["output"].insert(0, _message(ACCOMPANYING_TEXT))
        return httpx2.Response(200, json=body)

    return handle


def _anthropic_script(runtime: Profile, slot: Slot) -> Handler:
    script = _responses_script(runtime, slot)

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = object_from(request.content)
        items = []
        for message in body["messages"]:
            for block in message["content"]:
                if block["type"] == "text":
                    items.append({"type": "message", "role": message["role"], "content": [block]})
                elif block["type"] == "tool_use":
                    items.append({"type": "function_call", "name": block["name"], "call_id": block["id"]})
                elif block["type"] == "tool_result":
                    items.append({"type": "function_call_output", "call_id": block["tool_use_id"],
                                  "output": block["content"][0]["text"]})
        count = phase_of(request, "anthropic") == "count"
        request_view = httpx2.Request("POST", f"https://api.openai.com/v1/responses{'/input_tokens' if count else ''}",
                                      content=json.dumps({"input": items}).encode())
        response = object_from(script(request_view).content)
        if count:
            return httpx2.Response(200, json={"input_tokens": response["input_tokens"]})
        return httpx2.Response(200, json=messages_reply(response["output"],
                              identifier=response["id"].replace("resp_", "msg_", 1),
                              input_tokens=response["usage"]["input_tokens"]))

    return handle


def _run_v2(runtime: Profile, case: Scenario, slot: Slot, tape: Tape, handler: Handler, model: AgentModel) -> Summary:
    token = "synthetic-test-only"
    return runtime._run(case, slot, tape, lambda: httpx2.MockTransport(handler), env="test", credential=token,
                        redactor=slot.redactor((token,)), profile=C4_PROFILE, agent_model=model)


def test_c4_dual_wire_and_replay_on_real_graph(dev_cases: dict[Stratum, Scenario],
                                               profile: tuple[Profile, World]) -> None:
    runtime, world = profile
    case = dev_cases["cancel"]
    outcomes = []
    for model, make in zip(C4_ARMS, (_responses_script, _anthropic_script), strict=True):
        slot = Slot(world.ws, uuid4())
        tape = Tape()
        summary = _run_v2(runtime, case, slot, tape, make(runtime, slot), model)
        assert summary.stop_reason == "waiting_approval" and summary.held_usd == 0 and summary.settled_usd > 0
        assert runtime.presented_actions(slot) == (case.gold.action,)
        assert any(ACCOMPANYING_TEXT in (record.response or "") for record in tape.records)
        assert all(ACCOMPANYING_TEXT not in (record.request or "") for record in tape.records)
        grade = grade_slot(case.gold, normalize(tape.records), stop=summary.stop_reason)
        assert grade.primary is True
        outcomes.append(grade)

        replay_slot = Slot(world.ws, uuid4())
        replay = Replay(tuple(tape.records), replay_slot.redactor(), replay_slot.run)
        result = _run_v2(runtime, case, replay_slot, Tape(), replay, model)
        replay.verify()
        assert result.stop_reason == "waiting_approval" and result.settled_usd == summary.settled_usd
    assert outcomes[0] == outcomes[1]
    no_authority_or_execution(world)


def test_historical_profile_still_refuses_accompanying_text(
    dev_cases: dict[Stratum, Scenario], profile: tuple[Profile, World],
) -> None:
    runtime, world = profile
    slot = Slot(world.ws, uuid4())
    summary = runtime.run_scripted(dev_cases["cancel"], slot, Tape(), _responses_script(runtime, slot, mix_all=True),
                                   profile=InvestigationProfile.TOOL_CONTRACT_V1R1)
    assert summary.stop_reason == "invalid_cap" and runtime.presented_actions(slot) == ()
    no_authority_or_execution(world)


@pytest.mark.parametrize("status", [429, 529])
def test_v2_batch_reconciles_released_dispatch_against_the_tape(
    status: int, dev_cases: dict[Stratum, Scenario], profile: tuple[Profile, World],
) -> None:
    runtime, world = profile
    case = dev_cases["cancel"]
    slot, tape = Slot(world.ws, uuid4()), Tape()
    respond = _responses_script(runtime, slot)
    injected = False

    def reject_first(request: httpx2.Request) -> httpx2.Response:
        nonlocal injected
        if not injected and phase_of(request) == "create":
            injected = True
            return httpx2.Response(status, headers={"retry-after": "0"}, json={"error": {"message": "scripted"}})
        return respond(request)

    summary = _run_v2(runtime, case, slot, tape, reject_first, C4_ARMS[0])
    assert summary.stop_reason == "waiting_approval"
    with workspace_transaction(runtime.app, slot.workspace) as connection:
        run = runs.get_run(connection, slot.run)
        assert run is not None

    def offline(*_: object) -> Summary:
        raise AssertionError("this test already ran its scripted investigation")

    backend = AppBackend(runtime.app, slot.workspace, run.graph_sha256, run.prompt_sha256, offline)
    account = backend.accounts([slot])[slot.id]
    assert account.ledger is not None
    assert account.ledger.consumed_calls == summary.calls
    assert account.ledger.retry_proofs == (f"http_{status}",)
    result = _result(case, slot, "a" * 64, tape, account,
                     Terminal(summary.stop_reason, summary.latency_ms), interrupted=False, profile=C4_PROFILE)
    assert result.failure_kind is None and result.grade.primary is True
    assert sum(attempt.outcome == f"http_{status}" for attempt in result.dispatch_attempts) == 1
    assert runtime.presented_actions(slot) == (case.gold.action,)
    no_authority_or_execution(world)
