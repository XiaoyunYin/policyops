"""Offline checks for the workbench tool-contract profile and its model boundary."""

import asyncio
import json
import time
from typing import Any, cast
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import Engine

from policyops.adapters.retail_client import Refused, Unknown
from policyops.budget.config import DEFAULT_ACTORS, ChatActor, Configuration
from policyops.gateway.ports import GatewayScope, RetailPort
from policyops.gateway.steps import Gateway
from policyops.orchestration import investigation_prompt as prompt
from policyops.orchestration.adapters import GatewayToolPort
from policyops.orchestration.graph import Actions, InvestigationGraph
from policyops.orchestration.mechanics import notice_text
from policyops.orchestration.minimal import retail_catalog
from policyops.orchestration.profile import InvestigationProfile, InvestigationProfileV2
from policyops.orchestration.state import InvestigationState
from policyops.persistence.customer_authentications import AuthenticationConflict
from policyops.providers.calls import Providers
from policyops.providers.results import UNKNOWN, Evidence, openai_result
from policyops.providers.serialize import prepare
from policyops.providers.tokenizer import Tokenizer
from policyops.providers.tool_diagnostics import NOTICE_TABLE
from policyops.providers.tools import refused_arguments, to_agent_step
from policyops.runtime.investigation import build_investigation_spec, graph_digest
from policyops.runtime.spec import RuntimeCatalog, RuntimeSpec, binding
from policyops_contracts.agent import ToolCallStep
from policyops_contracts.clock import FixedClock
from policyops_contracts.conversation import AgentLimits, AgentToolCall, RuntimeNotice, UserMessage
from policyops_contracts.retail import TransferToHumanAgents
from policyops_contracts.retail_service import FIXTURE_SHA256, OrderOutput, ReadResult, UserIdOutput
from policyops_contracts.retrieval import RetrievalConfig, RetrievalScope, canonical_sha256
from policyops_contracts.seeds import CustomerAuthentication
from policyops_testing.agent_fakes import FakeKnowledge, ScriptedModel, calls, fictional_policy
from policyops_testing.gateway_cases import EMAIL, NAME_ZIP, SCOPE, FakeRetail, MemorySessions, W, state


PROFILE = InvestigationProfile.TOOL_CONTRACT_V1
REVISION = InvestigationProfile.TOOL_CONTRACT_V1R1


def test_baseline_and_minimal_digests_at_9fbefc4() -> None:
    assert prompt.digest() == "3f4e1c679f32b1f655bcb7d213ab6a3a5c09951745dd8d69aa63bacb768d208c"
    assert prompt.catalog().digest() == "280ce688808f2a63628951841ce12eb92770267ab0c55dbd140733e2b10c0afe"
    assert graph_digest() == "7bf843e54e68a32b37c56dddeac9179b8e0f978c26a727eb14bd18b5ece59759"
    assert retail_catalog().digest() == "f1c3c0dfa72e3ba403217f4ce7e5b3b0761db6f6bd1bd272773643b7437661e7"
    assert retail_catalog(knowledge_tool=True).digest() == (
        "b61a398d83de55a9c536ea9298a921e24c36bc4b08b426b4f15deaef4ba63155")
    assert prompt.digest(PROFILE) != prompt.digest()
    assert prompt.catalog(PROFILE).digest() != prompt.catalog().digest()
    assert graph_digest(PROFILE) != graph_digest()
    assert PROFILE.lexical_mode == "bm25"


def make_spec(profile: InvestigationProfile, limits: AgentLimits | None = None) -> RuntimeSpec:
    def no_retail(scope: GatewayScope) -> RetailPort:
        raise AssertionError("building a runtime must stay offline")

    def no_provider() -> Providers:
        raise AssertionError("building a runtime must stay offline")

    return build_investigation_spec(
        env="test", engine=cast(Engine, None), configuration=Configuration(), policy=fictional_policy(),
        retrieval_scope=RetrievalScope(corpus_key="test-policy"), retrieval_config=RetrievalConfig(mode="lexical"),
        bindings=(W.binding(),), fixture_sha256=FIXTURE_SHA256, retail=no_retail, providers=no_provider,
        tokenizer=cast(Tokenizer, None), limits=limits, profile=profile,
    )


def test_runtime_fingerprint_binds_the_profile() -> None:
    baseline = make_spec(InvestigationProfile.BASELINE)
    candidate = make_spec(PROFILE)
    assert candidate.prompt_sha256 == prompt.digest(PROFILE)
    assert all(old != new for old, new in zip(binding(baseline), binding(candidate), strict=True))
    catalog = RuntimeCatalog.of([baseline, candidate], default=candidate.spec_id)
    assert catalog.start_spec is candidate and catalog.for_run(*binding(baseline)) is baseline
    assert RuntimeCatalog.of([candidate]).for_run(*binding(baseline)) is None
    with pytest.raises(ValueError, match="consecutive_invalid=2"):
        make_spec(PROFILE, AgentLimits(consecutive_invalid=3, knowledge_steps=16))


def test_revision_binds_new_digests_and_refuses_mixed_version_resume() -> None:
    baseline = make_spec(InvestigationProfile.BASELINE)
    original = make_spec(PROFILE)
    revised = make_spec(REVISION)
    assert baseline.config_sha256 == "07cfbc6e01b83c6e007b912aa4bdf8776596c72c4280a7040fe6cb96048ad2ae"
    assert binding(original) == (
        "4a0441e8c8b5612f1401d8ad91f9660b19ab3c68db4498b9c7b060e42555982d",
        "17c96f02332972ab349cb001518165ec51abdb2dfa9e163fc8627ee21ce8e7ca",
        "5d3accd4379234d6984bf918ee4caa026b91d734dbf9b8d95d8dc245ab0dca68",
    )
    assert binding(revised) == (
        "e298000e6f573742dc3be460229e379c565063f5a4bebf4cba850c418e3c4292",
        "98c9f5149e66a0dec235d0f6482af480984bdfc53c8b3616b4e6d528d6d54d30",
        "c7c51b1b062d515ba409e22c24f15f510da09352ba48dbf1601d378e9e8b21ad",
    )
    assert revised.prompt_sha256 == prompt.digest(REVISION) and revised.graph_sha256 == graph_digest(REVISION)
    catalog = RuntimeCatalog.of([baseline, original, revised], default=revised.spec_id)
    assert catalog.start_spec is revised and catalog.for_run(*binding(revised)) is revised
    assert catalog.for_run(*binding(original)) is original
    assert RuntimeCatalog.of([revised]).for_run(*binding(original)) is None
    assert RuntimeCatalog.of([original]).for_run(*binding(revised)) is None
    assert catalog.for_run(revised.graph_sha256, original.prompt_sha256, revised.config_sha256) is None


def test_revision_adds_exactly_the_order_selection_bullet() -> None:
    original = prompt.PROMPT_V3.splitlines()
    revised = prompt.PROMPT_V3_R1.splitlines()
    index = next(i for i, line in enumerate(original) if line.startswith("- Call the write once")) + 1
    assert revised.pop(index) == (
        "- If the customer does not give the ID of the order to act on, read the profile and then every order on it "
        "before choosing. Write only if exactly one order matches everything the customer said. If none or several "
        "match, do not write; use finish_answer to abstain with reason insufficient_evidence."
    )
    assert revised == original
    assert REVISION.lexical_mode == PROFILE.lexical_mode == "bm25"
    assert prompt.catalog(REVISION).digest() == prompt.catalog(PROFILE).digest() == (
        "d2ca96be2c7b2cf1cf3183863df458dcc8c9f58f214ddbbca92ac1425146625f")


@pytest.mark.parametrize(("previous_step", "choice"), [
    (None, "any"),
    (ToolCallStep(call=TransferToHumanAgents(summary="Customer needs a human.")), "auto"),
])
def test_v2_tool_choice_uses_previous_step_at_the_real_model_boundary(
        previous_step: ToolCallStep | None, choice: str,
) -> None:
    profile = InvestigationProfileV2.TOOL_CONTRACT_V2_TC
    policy, limits = fictional_policy(), AgentLimits(consecutive_invalid=2)
    model = ScriptedModel([calls("calculate", {"expression": "1+1"})])
    state = InvestigationState(state_version=2, workspace_id=uuid4(), case_id=uuid4(), run_id=uuid4(),
                               graph_sha256="1" * 64, prompt_sha256="2" * 64, config_sha256="3" * 64,
                               transcript=(UserMessage(text="Please transfer me to a human."),),
                               previous_step=previous_step)
    graph = InvestigationGraph(model, FakeKnowledge(), Mock(spec=Actions), policy, limits, time.monotonic() + 10,
                               lambda: None, profile=profile)
    asyncio.run(graph.investigate(state))
    actors = dict(DEFAULT_ACTORS)
    actors["agent"] = ChatActor("agent", "claude-haiku-5-5", "low")
    config = Configuration(actors=actors)
    selected, = model.requests
    original = prompt.request(policy, limits, state.transcript, profile=InvestigationProfileV2.TOOL_CONTRACT_V2)
    assert selected.model_copy(update={"tool_choice": "auto"}) == original
    wire = prepare(selected, config, "agent")
    for raw in (wire.body, wire.count_body):
        body = json.loads(raw)
        assert body["tool_choice"] == {"type": choice, "disable_parallel_tool_use": True}
        assert body["thinking"] == {"type": "disabled"}
        assert body["output_config"] == {"effort": "low"}
        assert all(tool["strict"] is False for tool in body["tools"])


def test_v2r1_decline_uses_the_same_grounding_contract() -> None:
    previous = InvestigationProfileV2.TOOL_CONTRACT_V2
    revised = InvestigationProfileV2.TOOL_CONTRACT_V2R1
    old = {tool.name: tool for tool in prompt.catalog(previous).all_tools()}
    new = {tool.name: tool for tool in prompt.catalog(revised).all_tools()}
    assert new.keys() == old.keys()
    assert [name for name in new if new[name] != old[name]] == [prompt.DECLINE]
    assert new[prompt.DECLINE].read_only
    policy_quote = "Only pending orders can be cancelled."
    payload = {"text": "This delivered order cannot be cancelled.",
               "citations": [{"step": 1, "evidence_id": "E1", "quote": policy_quote}]}
    result = prompt.parse_answer(revised, prompt.DECLINE, json.dumps(payload))
    assertion, = result.assertions
    quote, = assertion.citations
    assert assertion.policy_dependent
    assert (quote.step, quote.evidence_id, quote.quote, quote.start, quote.end) == (
        1, "E1", policy_quote, None, None)
    with pytest.raises(ValueError):
        prompt.parse_answer(previous, prompt.DECLINE, json.dumps(payload))
    with pytest.raises(ValueError):
        prompt.parse_answer(revised, prompt.DECLINE, json.dumps(payload | {"citations": []}))
    with pytest.raises(ValueError):
        prompt.parse_answer(revised, prompt.DECLINE,
                            json.dumps(payload | {"citations": [{"step": 1, "evidence_id": "[E1]", "quote": "text"}]}))


@pytest.mark.parametrize("configuration,parameters_key", [
    (Configuration(), "parameters"),
    (Configuration(actors={**DEFAULT_ACTORS, "agent": ChatActor("agent", "claude-haiku-5-5", "low")}),
     "input_schema"),
])
def test_id_descriptions_survive_serialized_provider_request(configuration: Configuration, parameters_key: str) -> None:
    policy = fictional_policy()
    messages = (UserMessage(text="Help with my account"),)
    for profile in InvestigationProfile:
        request = prompt.request(policy, AgentLimits(), messages, profile=profile)
        prepared = prepare(request, configuration, "agent")
        instructions = {InvestigationProfile.BASELINE: prompt.PROMPT, PROFILE: prompt.PROMPT_V3,
                        REVISION: prompt.PROMPT_V3_R1}[profile]
        assert request.instructions == instructions + "\n\n# Policy\n\n" + policy.text
        descriptions = {"order_id": "For order IDs, include the leading #, e.g. #W0000000.",
                        "user_id": "For user IDs, use the user_id returned by the authenticated lookup."}
        fields = [(key, schema) for tool in prepared.params()["tools"]
                  for key, schema in tool[parameters_key]["properties"].items() if key in descriptions]
        assert {key for key, _ in fields} == descriptions.keys()
        for key, field in fields:
            assert "pattern" not in field
            assert field.get("description") == (descriptions[key] if profile.tool_contract else None)


def observe(gateway: Gateway, name: str, arguments: dict[str, Any], enabled: bool | None = True) -> dict[str, Any]:
    response = calls(name, arguments).result
    assert response is not None
    step = to_agent_step(response)
    assert isinstance(step, ToolCallStep)
    call = AgentToolCall.model_validate(response.tool_calls[0].model_dump())
    port = (GatewayToolPort(gateway, None, 1) if enabled is None else
            GatewayToolPort(gateway, None, 1, disclose_lookup_user_id=enabled))
    result = asyncio.run(port.execute(call, step=step, deadline=time.monotonic() + 60))
    content: dict[str, Any] = json.loads(result.content)
    return content


@pytest.mark.parametrize(("name", "arguments"), [
    ("find_user_id_by_email", {"email": EMAIL}),
    ("find_user_id_by_name_zip", dict(zip(("first_name", "last_name", "zip"), NAME_ZIP, strict=True))),
])
def test_only_authenticated_lookups_disclose_the_bound_user(name: str, arguments: dict[str, Any]) -> None:
    gateway = Gateway(SCOPE, retail=FakeRetail(state()), sessions=MemorySessions(), clock=FixedClock(W.now))
    expected = {"kind": "lookup", "tool": name, "outcome": "authenticated"}
    assert observe(gateway, name, arguments, enabled=None) == expected
    assert observe(gateway, name, arguments) == expected | {"user_id": SCOPE.customer_user_id}


class ConflictingSessions(MemorySessions):
    def record(self, authentication: CustomerAuthentication) -> CustomerAuthentication:
        raise AuthenticationConflict("synthetic concurrent binding conflict")


@pytest.mark.parametrize(("case", "expected"), [
    ("mismatch", "lookup_identity_mismatch"),
    ("not_found", "not_found"),
    ("error", "retail_unavailable"),
    ("conflict", "authentication_conflict"),
])
def test_other_lookup_outcomes_do_not_disclose_either_user(case: str, expected: str) -> None:
    def tamper(call: Any, reply: Any, count: int) -> object:
        if case == "not_found":
            raise Refused(404, "not_found")
        if case == "error":
            return Unknown("synthetic")
        if case == "mismatch":
            return reply.model_copy(update={"output": UserIdOutput(user_id=W.other_user)})
        return reply

    sessions = ConflictingSessions() if case == "conflict" else MemorySessions()
    gateway = Gateway(SCOPE, retail=FakeRetail(state(), tamper=tamper), sessions=sessions, clock=FixedClock(W.now))
    content = observe(gateway, "find_user_id_by_email", {"email": EMAIL})
    assert "user_id" not in content
    assert W.user_id not in json.dumps(content) and W.other_user not in json.dumps(content)
    if case == "not_found":
        assert content["outcome"] == expected
    else:
        assert expected in json.dumps(content)


def test_disclosure_does_not_authorize_foreign_user_or_order() -> None:
    def foreign_order(call: Any, reply: ReadResult, count: int) -> ReadResult:
        if isinstance(reply.output, OrderOutput):
            order = reply.output.order.model_copy(update={"user_id": W.other_user})
            return reply.model_copy(update={"output": OrderOutput(order=order)})
        return reply

    retail = FakeRetail(state(), tamper=foreign_order)
    gateway = Gateway(SCOPE, retail=retail, sessions=MemorySessions(), clock=FixedClock(W.now))
    assert observe(gateway, "find_user_id_by_email", {"email": EMAIL})["user_id"] == W.user_id
    assert observe(gateway, "get_user_details", {"user_id": W.other_user})["code"] == "customer_mismatch"
    assert len(retail.calls) == 1
    assert observe(gateway, "get_order_details", {"order_id": W.order_id})["code"] == "customer_mismatch"
    assert len(retail.calls) == 2


@pytest.mark.parametrize(("tool", "source", "field", "kind", "guidance"), [
    ("find_user_id_by_email", '{"email":"invalid"}', "email", "pattern", "Use the required format."),
    ("find_user_id_by_name_zip", '{"first_name":"A","last_name":"B","zip":"x"}', "zip", "pattern",
     "Use a five-digit ZIP as a string."),
    ("get_user_details", '{"user_id":"!"}', "user_id", "pattern",
     "For user IDs, use the user_id returned by the authenticated lookup."),
    ("get_order_details", '{"order_id":"W9876543"}', "order_id", "pattern",
     "For order IDs, include the leading #, e.g. #W0000000."),
    ("get_product_details", '{"product_id":1}', "product_id", "type", "Use the JSON type in the tool schema."),
    ("get_item_details", '{}', "item_id", "missing", "Provide the required field."),
    ("list_all_product_types", '{"unknown":"discard"}', "arguments", "extra_field", "Use only the listed fields."),
    ("calculate", '{"expression":"1**1"}', "expression", "shape", "Check how the arguments fit together."),
    ("transfer_to_human_agents", json.dumps({"summary": "x" * 1001}), "summary", "too_long",
     "Shorten the value or list."),
    ("cancel_pending_order", '{"order_id":"#W0000000","reason":"unknown"}', "reason", "enum",
     "Use one of the listed values."),
    ("modify_pending_order_address", '{"order_id":"#W0000000"}', "address1", "missing", "Provide the required field."),
    ("modify_pending_order_payment", '{"order_id":"#W0000000"}', "payment_method_id", "missing",
     "Provide the required field."),
    ("modify_pending_order_items", '{"order_id":"#W0000000","item_ids":[]}', "item_ids", "too_short",
     "Provide a nonempty value or list."),
    ("return_delivered_order_items", '{"order_id":"#W0000000","item_ids":["invalid"]}', "item_ids", "pattern",
     "Use the required format."),
    ("exchange_delivered_order_items", '{"order_id":"#W0000000","item_ids":["0000000001"],"new_item_ids":1}',
     "new_item_ids", "type", "Use the JSON type in the tool schema."),
    ("modify_user_address", '{"user_id":true}', "user_id", "type", "Use the JSON type in the tool schema."),
    ("finish_answer", '{"v":"policyops.grounded-answer/v1","outcome":"answer","abstention":null,'
     '"assertions":[{"text":"x","policy_dependent":true,'
     '"citations":[{"step":-1,"evidence_id":"E1","quote":"x","start":null,"end":null}]}]}',
     "assertions.citations.step", "range", "Use a value within the allowed range."),
])
def test_notice_table(tool: str, source: str, field: str, kind: str, guidance: str) -> None:
    issue = refused_arguments(tool, source)
    assert issue is not None
    assert issue.model_dump(mode="json") == {"tool": tool, "field": field, "constraint": kind}
    assert notice_text("invalid_arguments", issue) == f"[runtime notice] {tool}.{field} ({kind}). {guidance}"


def test_full_notice_table_digest() -> None:
    assert canonical_sha256(sorted((*key, text) for key, text in NOTICE_TABLE.items())) == (
        "0b2ce6e37711f7e20afabc20ff53b475e8320c5a9922d58b3ef371daef010ca6")


def test_notices_never_copy_substrings_from_rejected_values_or_keys() -> None:
    # Vary keys, strings, array values and nested members. A disjoint alphabet also catches single-character leaks.
    for start in range(0xE000, 0xE100):
        key = chr(start) * 17
        value = chr(start + 256) * 29
        for tool, args in [
            ("get_order_details", {"order_id": value}),
            ("list_all_product_types", {key: [value]}),
            ("finish_answer", {"v": "policyops.grounded-answer/v1", "outcome": "abstain", "assertions": [],
                               "abstention": {"reason": "insufficient_evidence", "detail": None, key: value}}),
        ]:
            issue = refused_arguments(tool, json.dumps(args, ensure_ascii=False))
            assert issue is not None
            notice = RuntimeNotice(code="invalid_arguments", argument_issue=issue)
            for content in (notice.model_dump_json(), notice_text(notice.code, notice.argument_issue)):
                assert set(content).isdisjoint(key + value)


@pytest.mark.parametrize(("name", "source", "field"), [
    ("get_order_details", '{"order_id":"discard-this"}', "order_id"),
    ("finish_answer", '{"v":"policyops.grounded-answer/v1","outcome":"discard-this","assertions":[],"abstention":null}',
     "outcome"),
])
def test_provider_schema_refusal_keeps_only_a_profile_gated_diagnostic(name: str, source: str, field: str) -> None:
    response = {"status": "completed", "output": [{"type": "function_call", "call_id": "discard-id",
                                                  "name": name, "arguments": source}]}
    evidence = Evidence(None, UNKNOWN, None, None)
    for profile in InvestigationProfile:
        request = prompt.request(fictional_policy(), AgentLimits(), (UserMessage(text="Review."),), profile=profile)
        prepared = prepare(request, Configuration(), "agent", detailed_tool_errors=profile.tool_contract)
        result = openai_result(response, prepared, evidence)
        assert result.outcome == "invalid_output" and result.reason_code == "tool_arguments_schema"
        assert not result.tool_calls and result.text is None
        assert "discard" not in result.model_dump_json()
        if profile.tool_contract:
            assert result.argument_issue is not None and result.argument_issue.field == field
        else:
            assert "argument_issue" not in result.model_dump(mode="json")
