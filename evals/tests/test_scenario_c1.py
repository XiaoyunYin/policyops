"""Controls for the registered C1 decision and slot denominators."""

from argparse import Namespace
from contextlib import nullcontext
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest

from policyops_contracts.events import InvestigationReason
from policyops_contracts.retail import HANDOFF_MESSAGE
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused, c1, c1_live, grading_v2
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
        capture = _exchange(reply, history=history)
        assert capture.response is not None
        response = capture.response.replace('"status": "completed"', '"status": "completed", "temperature": 0.875', 1)
        assert response != capture.response
        tape = [capture.model_copy(update={"response": response})]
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


@pytest.mark.parametrize("reason", [None, InvestigationReason.CITATION_RECORDING_FAILED,
                                   InvestigationReason.RENDERED_ANSWER_INVALID, InvestigationReason.SYSTEM_ERROR])
def test_comparable_fallback_requires_no_persisted_answer_failure(reason: InvestigationReason | None) -> None:
    case = replace(SCENARIOS[1], gold=REFUSAL)
    history = _reads("delivered") + _delivered()
    quote = {"step": 0, "evidence_id": "E1", "quote": QUOTE, "start": None, "end": None}
    tape = [_exchange(_finish(quote=quote), history=history)]
    assert grade_slot(case.gold, tape, stop="succeeded").structural
    row = c1.assess(c1.Item(case, "delivered_refusal", c1.CANDIDATE), tape,
                    panel="confirm", stop="succeeded", actions_exact=False, handoff=False,
                    reasons={reason} if reason else set(), clarification=False, complete=True)
    assert row["correct"] is (reason is None)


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


@pytest.mark.parametrize("failure", ["execute", "observe", "preflight"])
def test_execution_failure_writes_safe_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: str,
) -> None:
    workspace = UUID(int=1)
    items = [c1.Item(SCENARIOS[1], "delivered_refusal", arm) for arm in (c1.CANDIDATE, c1.LEGACY)]
    binding = {"policy_generation": str(UUID(int=2)), "preflight": c1.preflight("confirm")}
    registration = canonical_bytes(binding)
    (tmp_path / "registration.json").write_bytes(registration)
    args = Namespace(workspace=workspace, registration_sha256=sha256(registration).hexdigest(),
                     prior_round_usd=Decimal("0"), panel="confirm", network_path="offline test")
    profile = Mock()
    if failure == "execute":
        profile._run.side_effect = RuntimeError("offline secret in diagnostic")
    observe = Mock(return_value={"status": "observed", "correct": True})
    if failure == "observe":
        observe.side_effect = TypeError("Object of type Decimal is not JSON serializable")
    credential = Mock(return_value="offline secret")
    if failure == "preflight":
        credential.side_effect = OSError(13, "offline secret")
    monkeypatch.setattr(c1, "_credential", credential)
    monkeypatch.setattr(c1, "_observe", observe)
    monkeypatch.setattr(c1, "serial_lock", lambda *_: nullcontext(lambda: None))
    monkeypatch.setattr(c1, "workspace_transaction", lambda *_: nullcontext(None))
    monkeypatch.setattr("policyops_evals.scenarios.c1.repositories.get_case", lambda *_: None)
    monkeypatch.setattr(c1, "workspace_liability", lambda *_: Decimal("0"))

    assert c1._execute(args, profile, (), items, tmp_path, binding) == 1
    report = json.loads((tmp_path / "report.json").read_bytes())
    logged = capsys.readouterr().err
    assert "offline secret" not in logged
    assert report["stop"] == "runtime_error"
    row = report["slots"][0]
    if failure == "preflight":
        assert row["status"] == "unstarted"
        assert report["diagnostics"] == [{"stage": "preflight", "type": "PermissionError",
                                           "message": "Operating system error 13."}]
        assert json.loads(logged)["diagnostics"] == report["diagnostics"]
        return
    evidence = json.loads((tmp_path / row["slot"] / "observation.json").read_bytes())
    assert row["status"] == "indeterminate" and row["correct"] is False
    recorded = {"slot": row["slot"], "diagnostics": evidence["diagnostics"]}
    assert json.loads(logged) == recorded
    assert row["diagnostics"] == recorded["diagnostics"]
    expected = ("TypeError", "Object of type Decimal is not JSON serializable") if failure == "observe" else (
        "RuntimeError", "Exception detail withheld because it may contain private data.")
    assert recorded["diagnostics"] == [{"stage": failure, "type": expected[0], "message": expected[1]}]


def test_retained_half_b_tape_and_replacement() -> None:
    retained = os.environ.get("POLICYOPS_C1_ABORTED_CONFIRM")
    if retained is None:
        pytest.skip("set POLICYOPS_C1_ABORTED_CONFIRM to the retained half-B panel")
    root = Path(retained)
    registration = "6afb061531dc1693eab5e26c25cdbabd1ceadddc5a238f975de4391a69acb8ce"
    binding = json.loads((root / "registration.json").read_bytes())
    workspace = UUID(binding["workspace"])
    cases = c1._cases(Namespace(panel="confirm", split=Path(os.environ["POLICYOPS_C1_DEV_SPLIT"]),
                                fixture_root=Path(os.environ["POLICYOPS_RETAIL_FIXTURE_TREE"]),
                                policy_file=root.parent.parent / "policy.md"))
    items = c1.schedule("confirm", cases, c1.CANDIDATE)
    manifest = canonical_bytes(c1.design("confirm", items))
    selection = root.parent.parent / "select" / "panel" / "report.json"
    bound = binding | {"manifest_sha256": sha256(manifest).hexdigest(),
                       "selection_report_sha256": sha256(selection.read_bytes()).hexdigest(),
                       "preflight": c1.preflight("confirm"),
                       "source_sha256": binding["source_sha256"] | {"c1": "changed"}}
    replacement = c1._replacement(root, registration, bound, items)
    assert replacement == {"aborted_registration_sha256": registration,
                           "aborted_report_sha256": "e1c232e99e4f4cd62d10741f521441da2561514616cf4b495296effc9839e63a",
                           "aborted_stop": "runtime_error", "started": 8, "observed": 7, "indeterminate": 1,
                           "unstarted": 120, "prior_observations_in_primary": False}
    with pytest.raises(Refused, match="preserve the original confirmation binding"):
        c1._replacement(root, registration, bound | {"selection_report_sha256": "changed"}, items)
    old_ids = {str(item.slot("confirm", workspace).id) for item in items}
    empty = c1.report("confirm", items, workspace, {}, "operator_interrupt", "new", "local test",
                      replacement=replacement)
    assert empty["replacement"] == replacement and empty["scheduled"] == 128
    assert all(row["status"] == "unstarted" and row["slot"] not in old_ids for row in empty["slots"])
    slot_id = "cb0249a8-e730-5672-a74d-6ad1a4df2ea2"
    item = next(item for item in items if str(item.slot("confirm", workspace).id) == slot_id)
    paths = sorted((root / slot_id).glob("[0-9][0-9].json"))
    raw = [path.read_bytes() for path in paths]
    records = [Exchange.model_validate_json(data) for data in raw]
    assert len(records) == 10 and sum(record.phase == "create" for record in records) == 5
    assert all(record.status == 200 for record in records)
    # The tape does not carry the separately persisted typed event. Supply that input explicitly.
    for panel in ("confirm", "fresh"):
        graded = c1.assess(item, records, panel=panel, stop="succeeded", actions_exact=False, handoff=False,
                           reasons={InvestigationReason.CITED_DECLINE}, clarification=False, complete=True)
        assert graded["observed_terminal"] == "policy_decline" and graded["typed_correct"] and graded["correct"]
    common = grading_v2.normalize(records)
    assert len(common) == len(records) and all(record.response is not None for record in common)
    assert [path.read_bytes() for path in paths] == raw


def test_live_slot_capture_refusal_reports_bounded_reason(tmp_path: Path) -> None:
    slot = tmp_path / "slot-01"
    slot.mkdir()
    (slot / "capture.json").write_bytes(b"private-test-value")
    row = c1_live._inspect(tmp_path, tmp_path / "tapes", 1, {})
    assert row == {"slot": 1, "status": "indeterminate", "mechanism": "capture_metadata_unreadable", "exact": False}


def test_retained_live_slot_and_replacement(tmp_path: Path) -> None:
    evidence = os.environ.get("POLICYOPS_C1_ABORTED_LIVE")
    if evidence is None:
        pytest.skip("set POLICYOPS_C1_ABORTED_LIVE to the retained live window")
    root = Path(evidence)
    raw = (root / "registration.json").read_bytes()
    old = json.loads(raw)
    row = c1_live._inspect(root, root / "tapes", 1, old)
    assert row["exact"] and row["status"] == "observed" and row["mechanism"] == "persisted_exact_cancellation"
    assert row["proposed_ms"] == 10_429 and row["terminal_ms"] == 10_472
    assert len(row["attempts"]) == 5 and all(a["outcome"] == "response" for a in row["attempts"])
    assert row["settled_usd"] == "0.00188740" and Decimal(row["held_usd"]) == 0
    assert c1_live._inspect(root, tmp_path, 1, old)["mechanism"] == "tape_missing"

    binding = old | {"compose_project": "replacement-offline-test", "prior_round_usd": "0.50000000"}
    expected = "dc71e798fb344d6da5511d7d47572844a4eb419320f73e6644e5dea370d0e732"
    disclosure = c1_live._replacement(root, expected, binding)
    assert disclosure == {"aborted_registration_sha256": expected,
                          "aborted_report_sha256": "243c5b8c66bf887ef385d4c28a24ee81323ee0902631d8441f5ac00dec1a7837",
                          "aborted_stop": "capture_missing_or_changed", "started": 1, "unstarted": 15,
                          "prior_liability_allowance_usd": "0.02209600", "prior_observations_in_primary": False}
    with pytest.raises(Refused, match="prior liability"):
        c1_live._replacement(root, expected, binding | {"prior_round_usd": old["prior_round_usd"]})
    assert (root / "registration.json").read_bytes() == raw
