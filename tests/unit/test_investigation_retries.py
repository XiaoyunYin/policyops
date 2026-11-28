"""C6 through the compiled graph, the real SDK adapter, and the real ledger rules over an offline store."""

import asyncio
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
import json
import time
from typing import Literal
from uuid import UUID, uuid5

import httpx2
from pydantic import SecretStr
import pytest

from policyops.budget.config import Configuration
from policyops.budget.ledger import Attempt, Ledger, OperationBinding, Settled, Settlement
from policyops.orchestration.graph import InvestigationGraph
from policyops.orchestration.minimal import AGENT_NAMESPACE, AGENT_OPERATION
from policyops.orchestration.ports import agent_model_port
from policyops.orchestration.profile import InvestigationProfile, InvestigationProfileV2
from policyops.orchestration.state import AwaitingApproval, InvestigationFailed, InvestigationStopped, state_from_json
from policyops.orchestration.stops import stop_reason
from policyops.providers.calls import Providers
from policyops.providers.transport import BoundedTransport
from policyops_contracts.conversation import AgentLimits
from policyops_contracts.stops import StopReason
from policyops_testing.agent_fakes import FakeKnowledge, fictional_policy
from policyops_testing.retrieval_fixtures import Handler, Scripted, count_reply, luna_reply
from tests.unit.test_bedrock import MemoryStore
from tests.unit.test_investigation_graph import Actions, RecordingSaver, initial


class RecordingStore(MemoryStore):
    def __init__(self, cap: int) -> None:
        super().__init__()
        self.scope = replace(self.scope, cap_calls=cap, cap_counts=cap)
        self.settlements: list[UUID] = []

    def record_usage(self, attempt: Attempt, settlement: Settlement, now: datetime) -> None:
        self.settlements.append(attempt.id)


class RecordingLedger(Ledger):
    def __init__(self, store: RecordingStore) -> None:
        super().__init__(store, Configuration())
        self.settlement_calls: list[UUID] = []

    def settle(self, attempt_id: UUID, settlement: Settlement) -> Settled:
        self.settlement_calls.append(attempt_id)
        return super().settle(attempt_id, settlement)


def reject(status: int, retry_after: str = "0") -> Handler:
    return lambda request: httpx2.Response(status, request=request, headers={"retry-after": retry_after},
                                           json={"error": {"message": "Scripted rejection"}})


def disconnect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("Scripted disconnect after the transport took the request", request=request)


PROPOSAL = luna_reply("", output=[{"type": "function_call", "call_id": "call_cancel", "name": "cancel_pending_order",
    "arguments": json.dumps({"order_id": "#W1234567", "reason": "no longer needed"})}])


@pytest.mark.parametrize("script,pre_send,legacy,cap,wire,proofs,expected", [
    ([PROPOSAL], True, False, 8, ["count", "count", "create"], ["transport_not_sent", None], "proposal"),
    ([reject(429), PROPOSAL], False, False, 8, ["count", "create"] * 2, ["http_429", None], "proposal"),
    ([reject(529), PROPOSAL], False, False, 8, ["count", "create"] * 2, ["http_529", None], "proposal"),
    ([reject(429), reject(529)], False, False, 8, ["count", "create"] * 2, ["http_429", "http_529"], "failed"),
    ([reject(429, "300")], False, False, 8, ["count", "create"], ["http_429"], StopReason.ACTIVE_TIME),
    ([reject(429, "7200")], False, False, 8, ["count", "create"], ["http_429"], StopReason.ACTIVE_TIME),
    ([reject(529, "Fri, 27 Nov 2099 12:00:00 GMT")], False, False, 8, ["count", "create"], ["http_529"],
     StopReason.ACTIVE_TIME),
    ([reject(429), disconnect], False, False, 8, ["count", "create"] * 2, ["http_429", None],
     StopReason.USAGE_UNCONFIRMED),
    ([disconnect], False, False, 8, ["count", "create"], [None], StopReason.USAGE_UNCONFIRMED),
    ([reject(503)], False, False, 8, ["count", "create"], [None], StopReason.USAGE_UNCONFIRMED),
    ([reject(429)], False, True, 8, ["count", "create"], [None], StopReason.USAGE_UNCONFIRMED),
    ([reject(429)], False, False, 1, ["count", "create"], ["http_429"], StopReason.CALL_CAP),
])
def test_retry_dispositions_on_the_real_graph(
        script: list[Handler], pre_send: bool, legacy: bool, cap: int, wire: list[str], proofs: list[str | None],
        expected: Literal["proposal", "failed"] | StopReason, monkeypatch: pytest.MonkeyPatch) -> None:
    if pre_send:
        original = BoundedTransport.handle_async_request
        injected = False

        async def before_send(transport: BoundedTransport, request: httpx2.Request) -> httpx2.Response:
            nonlocal injected
            if request.url.path.endswith("/responses") and not injected:
                injected = True
                assert not transport.sent
                raise httpx2.ConnectError("Scripted failure before dispatch to the inner transport", request=request)
            return await original(transport, request)

        monkeypatch.setattr(BoundedTransport, "handle_async_request", before_send)

    store = RecordingStore(cap)
    ledger, binding = RecordingLedger(store), OperationBinding("test", "c6")
    key = SecretStr("synthetic-test-credential-0000")
    routes = Scripted(counts=[count_reply(1200)] * wire.count("count"), creates=script)
    profile = InvestigationProfile.TOOL_CONTRACT_V1R1 if legacy else InvestigationProfileV2.TOOL_CONTRACT_V2
    model = agent_model_port(ledger, binding, lambda: Providers({"openai": key}, lambda _: routes),
                             profile=profile, detailed_tool_errors=profile.tool_contract)
    actions = Actions()
    started = time.monotonic()
    graph = InvestigationGraph(model, FakeKnowledge(), actions, fictional_policy(), AgentLimits(model_calls=8),
        started + 5, lambda: None, lambda: stop_reason(reason) if (reason := ledger.exhaustion(binding)) else None,
        profile=profile)
    state = initial()
    raw = asyncio.run(graph.compile(RecordingSaver()).ainvoke({"state": state.model_dump(mode="json")},
        {"configurable": {"thread_id": "c6"}, "recursion_limit": 18}, durability="sync"))
    elapsed = time.monotonic() - started
    final = state_from_json(raw["state"])
    assert final.model_calls == 1
    assert routes.seen == wire and not routes.counts and not routes.creates
    assert store.scope.calls_consumed == store.scope.counts_used == len(proofs)
    assert store.scope.calls_held == 0

    rows = list(store.attempts.values())
    logical_key = uuid5(AGENT_NAMESPACE, f"{state.run_id}:0")
    assert [row.id for row in rows] == [uuid5(logical_key, f"{AGENT_OPERATION}.r0.a{i}") for i in range(len(proofs))]
    assert len({row.intent.request_sha256 for row in rows}) == 1
    assert [row.diagnostic.codes[0] if row.diagnostic else None for row in rows] == proofs
    fates = ["released" if proof else "settled" if expected == "proposal" else "unresolved" for proof in proofs]
    assert [row.state for row in rows] == fates
    assert ledger.settlement_calls == store.settlements == [row.id for row in rows if row.state == "settled"]
    assert store.scope.held_usd == sum((row.intent.reserved_usd for row in rows if row.state == "unresolved"),
                                       Decimal(0))
    assert store.scope.spent_usd == sum((row.actual_usd or Decimal(0) for row in rows), Decimal(0))
    if expected == "proposal":
        assert isinstance(final.terminal, AwaitingApproval) and actions.nodes == ["propose"]
        assert [entry.kind for entry in final.transcript].count("tool_call") == 1
        if routes.kinds("create") == 2:
            assert routes.bodies[1] == routes.bodies[3]
    else:
        assert not actions.nodes
        assert [entry.kind for entry in final.transcript] == ["user"]
        if expected == "failed":
            assert isinstance(final.terminal, InvestigationFailed) and final.terminal.kind == "provider_error"
        else:
            assert isinstance(final.terminal, InvestigationStopped) and final.terminal.details.reason is expected
            assert final.terminal.details.usage_unconfirmed == (expected is StopReason.USAGE_UNCONFIRMED)
        if expected is StopReason.ACTIVE_TIME:
            assert elapsed < 5  # stops while the deadline still has time left
