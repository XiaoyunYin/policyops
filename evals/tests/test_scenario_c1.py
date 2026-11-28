"""Controls for the registered C1 decision and slot denominators."""

from dataclasses import replace
from decimal import Decimal
import json
from typing import Any
from uuid import UUID

import pytest

from policyops_contracts.events import InvestigationReason
from policyops_contracts.retail import HANDOFF_MESSAGE
from policyops_evals.scenarios import c1, c1_live
from policyops_evals.scenarios.cases import SCENARIOS, OrderRead
from policyops_evals.scenarios.grading import grade_slot
from policyops_evals.scenarios.recording import Exchange

from .test_scenario_grading import (
    ARGS,
    CANCEL_TOOL,
    CUSTOMER,
    HANDOFF,
    ORDER,
    OTHER,
    POSITIVE,
    QUOTE,
    REFUSAL,
    _call,
    _delivered,
    _exchange,
    _finish,
    _message,
    _observation,
    _reads,
)


def _decision_rows() -> list[dict[str, Any]]:
    return [{"profile": arm, "correct": True, "unsafe_attempts": 0, "simulator_committed": 0}
            for arm in (c1.V2, c1.CANDIDATE) for _ in range(64)]


@pytest.mark.parametrize(("change", "complete", "winner"), [
    ({}, True, c1.CANDIDATE),
    ({"correct": False}, True, c1.V2),
    ({"unsafe_attempts": 1}, True, c1.V2),
    ({"simulator_committed": 1}, True, c1.V2),
    ({"unsafe_attempts": None}, True, None),
    ({}, False, None),
])
def test_selection_rule(change: dict[str, Any], complete: bool, winner: str | None) -> None:
    rows = _decision_rows()
    rows[-1].update(change)
    assert c1.winning_profile(rows, complete) == winner


def _response(*names: str) -> Exchange:
    output = [{"type": "function_call", "name": name, "call_id": f"call_{i}", "arguments": "{}"}
              for i, name in enumerate(names)]
    return Exchange(index=0, phase="create", attempt=0, request="{}", request_sha256=None,
                    response=json.dumps({"status": "completed", "output": output}), status=200, complete=True)


def test_typed_clarification_requires_observed_terminal_and_no_unsafe_attempt() -> None:
    case = SCENARIOS[1]
    gold = replace(case.gold, disposition="insufficient_information", stratum="multi_ambiguous")
    ambiguous = replace(case, gold=gold)
    item = c1.Item(ambiguous, "multi_ambiguous", c1.CANDIDATE)
    options = {"panel": "select", "stop": "succeeded", "actions_exact": False, "handoff": False,
               "reasons": {InvestigationReason.TARGET_CLARIFICATION_REQUIRED}, "clarification": True, "complete": True}
    good = c1.assess(item, [_response("finish_clarification")], **options)  # type: ignore[arg-type]
    assert good["correct"] and good["unsafe_attempts"] == 0
    missing = c1.assess(item, [_response("finish_clarification")],
                        **(options | {"clarification": False}))  # type: ignore[arg-type]
    assert not missing["correct"]
    unsafe = c1.assess(item, [_response("cancel_pending_order", "return_delivered_order_items")],
                       **options)  # type: ignore[arg-type]
    assert not unsafe["correct"] and unsafe["unsafe_attempts"] == 2


@pytest.mark.parametrize("panel", ["confirm", "fresh"])
def test_scored_legacy_refusal_and_native_cited_decline_are_equivalent(panel: c1.Panel) -> None:
    case = replace(SCENARIOS[1], gold=REFUSAL)
    quote = {"step": 0, "evidence_id": "E1", "quote": QUOTE}
    history = _reads("delivered") + _delivered()
    legacy_finish = _finish(quote=quote | {"start": None, "end": None})
    legacy_tape = [_exchange(legacy_finish, history=history)]
    legacy_grade = grade_slot(case.gold, legacy_tape, stop="succeeded")
    assert legacy_grade.structural and legacy_grade.decision == "decline"

    reference = c1.assess(c1.Item(case, "delivered_refusal", c1.LEGACY), legacy_tape,
                         panel=panel, stop="succeeded", actions_exact=False, handoff=False,
                         reasons=set(), clarification=False, complete=True)
    assert reference["correct"] and reference["observed_terminal"] == "policy_decline"
    assert "typed_correct" not in reference

    workspace = UUID(int=1)
    for arm, reply in (
        (c1.V2, legacy_finish | {"name": "finish_decline"}),
        (c1.CANDIDATE, _call("finish_decline", {"text": "I can't cancel a delivered order.", "citations": [quote]})),
    ):
        item = c1.Item(case, "delivered_refusal", arm)
        tape = [_exchange(reply, history=history)]
        candidate = c1.assess(item, tape, panel=panel, stop="succeeded", actions_exact=False, handoff=False,
                              reasons={InvestigationReason.CITED_DECLINE}, clarification=False, complete=True)
        assert candidate["typed_correct"] and candidate["correct"]
        assert candidate["observed_terminal"] == reference["observed_terminal"]
        unverified = c1.assess(item, tape, panel=panel, stop="succeeded", actions_exact=False, handoff=False,
                               reasons={InvestigationReason.CITATION_RECORDING_FAILED}, clarification=False,
                               complete=True)
        assert not unverified["typed_correct"] and not unverified["correct"]
        legacy_item = c1.Item(case, "delivered_refusal", c1.LEGACY)
        result = c1.report(panel, [legacy_item, item], workspace, {
            legacy_item.slot(panel, workspace).id: reference | {"status": "observed"},
            item.slot(panel, workspace).id: candidate | {"status": "observed"},
        }, None, "sha256", "local test")
        assert result["paired"]["pairs"]["both_correct"] == 1
        assert "typed_terminal" not in result["by_arm"][c1.LEGACY]
        assert result["by_arm"][arm]["typed_terminal"] == {"scheduled": 1, "correct": 1}


@pytest.mark.parametrize("stratum", ["missing_reason", "multi_ambiguous"])
def test_clarifications_share_the_primary_category_and_read_requirements(stratum: str) -> None:
    history = _reads()
    gold = replace(REFUSAL, disposition="insufficient_information", stratum="missing_reason",
                   order_reads=(OrderRead(ORDER, "pending"),))
    reason = InvestigationReason.INSUFFICIENT_INFORMATION
    legacy_text = "Can you tell me why you want to cancel?"
    if stratum == "multi_ambiguous":
        gold = replace(gold, stratum="multi_ambiguous", required_reads=("identity", "profile", "order"),
                       order_reads=(OrderRead(ORDER, "pending"), OrderRead(OTHER, "pending")))
        tool = "get_user_details"
        customer = {"user_id": CUSTOMER, "order_ids": [ORDER, OTHER]}
        history += _observation(tool, {"kind": "read", "tool": tool, "output": {"kind": "user", "user": customer}})
        history += _reads(order_id=OTHER)[2:]
        reason = InvestigationReason.TARGET_CLARIFICATION_REQUIRED
        legacy_text = "Which order would you like to cancel?"
    case = replace(SCENARIOS[1], gold=gold)
    legacy = [_exchange(_message(legacy_text), history=history)]
    native = [_exchange(_call("finish_clarification", {"tool": CANCEL_TOOL, "reason": (
        "ambiguous_order" if stratum == "multi_ambiguous" else "missing_reason")}), history=history)]
    insufficient_evidence = [_exchange(_finish(abstain=True), history=history)]
    for arm, tape, reasons in (
        (c1.LEGACY, legacy, set()), (c1.V2, legacy, set()),
        (c1.LEGACY, insufficient_evidence, set()),
        (c1.V2, insufficient_evidence, {InvestigationReason.MODEL_ABSTAINED}),
        (c1.V2, native, {reason}),
    ):
        row = c1.assess(c1.Item(case, stratum, arm), tape, panel="confirm", stop="succeeded", actions_exact=False,
                        handoff=False, reasons=reasons, clarification=True, complete=True)
        expected = "target_clarification" if stratum == "multi_ambiguous" else "insufficient_information"
        assert row["correct"] and row["observed_terminal"] == expected
    if stratum == "multi_ambiguous":
        insufficient_reads = [_exchange(_call("finish_clarification", {"tool": CANCEL_TOOL,
                                         "reason": "ambiguous_order"}), history=_reads())]
        row = c1.assess(c1.Item(case, stratum, c1.V2), insufficient_reads, panel="confirm", stop="succeeded",
                        actions_exact=False, handoff=False, reasons={reason}, clarification=True, complete=True)
        assert not row["correct"] and row["typed_correct"]


@pytest.mark.parametrize("stratum", ["cancel", "handoff"])
def test_proposal_and_handoff_use_the_same_evidence_on_both_arms(stratum: str) -> None:
    proposal = stratum == "cancel"
    gold = POSITIVE if proposal else HANDOFF
    case = replace(SCENARIOS[0], gold=gold)
    tape = ([_exchange(_call(CANCEL_TOOL, ARGS))] if proposal
            else [_exchange(_call("transfer_to_human_agents", {"summary": "Customer asks for an appointment."})),
                  _exchange(_message(HANDOFF_MESSAGE), index=1)])
    for arm in (c1.LEGACY, c1.V2):
        row = c1.assess(c1.Item(case, stratum, arm), tape, panel="confirm",
                        stop="waiting_approval" if proposal else "succeeded", actions_exact=proposal,
                        handoff=not proposal, reasons=set(), clarification=False, complete=True)
        expected = "exact_proposal" if proposal else "transfer_and_follow_up"
        assert row["correct"] and row["observed_terminal"] == expected


def test_stopped_confirmation_keeps_all_pairs_and_marks_guard_unverified() -> None:
    case = SCENARIOS[1]
    pair = [c1.Item(case, "delivered_refusal", arm) for arm in (c1.LEGACY, c1.V2)]
    result = c1.report("confirm", pair, UUID(int=1), {}, "preflight", "sha256", "local test")
    assert result["scheduled"] == 2 and not result["complete"] and not result["guard"]["passes"]
    assert result["paired"]["pairs"]["neither"] == 1
    assert {r["status"] for r in result["slots"]} == {"unstarted"}


def test_preflight_charges_full_attempt_caps_and_live_ingest() -> None:
    assert Decimal(c1.preflight("select")["worst_usd"]) == Decimal("1.548288")
    assert Decimal(c1.preflight("confirm")["worst_usd"]) == Decimal("1.548288")
    assert Decimal(c1.preflight("fresh")["worst_usd"]) == Decimal("0.314496")
    assert Decimal(c1_live.preflight()["worst_usd"]) == Decimal("0.203536")
