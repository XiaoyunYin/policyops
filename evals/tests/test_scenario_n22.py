"""Offline controls for N22 identity, evidence and case pairing."""

from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from policyops.orchestration import investigation_prompt as prompt
from policyops.orchestration.profile import InvestigationProfile, InvestigationProfileV2, InvestigationVersion
from policyops.persistence.evaluation import registration_digest
from policyops.providers.serialize import prepare
from policyops_contracts.agent import ToolCallStep
from policyops_contracts.conversation import UserMessage
from policyops_contracts.retail import TransferToHumanAgents
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused, n22
from policyops_evals.scenarios.arms import N22_MODEL, N22_PROFILE
from policyops_evals.scenarios.recording import Exchange, Tape
from policyops_evals.scenarios.runtime import LIMITS, AgentModel, configuration
from policyops_testing.agent_fakes import fictional_policy


# Combined create and count request bytes computed with aa0d050's request builder.
AUTO_BYTES = {
    InvestigationProfile.BASELINE: (
        "3ddda90f51ce8c01a21ac717ffd14f98c6dbced33eae97b6cdd03c3910f76aed",
        "32eae14dd50fd882d6420d322df82e6f07abc5524783f29fbcc218ac6cf6e437",
    ),
    InvestigationProfile.TOOL_CONTRACT_V1: (
        "960acba259c7124bd0e3793fba9e99dade676d15881f8482c656efe184041a59",
        "fb9f7e567c4b750956b6e481b579480570515d68864d195315f728d169d41618",
    ),
    InvestigationProfile.TOOL_CONTRACT_V1R1: (
        "279549b1261dc77f646b1e3640e4e4081aa14563b0352a60614d53925d655847",
        "cf6ddeb061094f2d338a834fcdad32acb397ff20585288ba5cf672ec685d2b77",
    ),
    InvestigationProfileV2.TOOL_CONTRACT_V2: (
        "89accd8fa8f7d70eb5bed01198a7091399278d3e445f69f2428287bd42330155",
        "8ec32bedef34e2735e04a1cb8977e60954558be0e2215a36fda7ae78243672ec",
    ),
    InvestigationProfileV2.TOOL_CONTRACT_V2R1: (
        "ca95868e013a0f548ce3ce87b0273193a709b4b31f53c123097a41f1d9137c6f",
        "69c6246704f9847a071d558ecd98f51cbf4fac6b35e97181d7c108a33d32c98c",
    ),
}
MODELS: tuple[AgentModel, ...] = ("gpt-6-luna", N22_MODEL)


@pytest.mark.parametrize("profile", tuple(AUTO_BYTES))
def test_legacy_request_bytes(profile: InvestigationVersion) -> None:
    transfer = ToolCallStep(call=TransferToHumanAgents(summary="Customer needs a human."))
    for model, digest in zip(MODELS, AUTO_BYTES[profile], strict=True):
        for previous in (None, transfer):
            request = prompt.request(fictional_policy(), LIMITS, (UserMessage(text="Please transfer me to a human."),),
                                     profile=profile, previous_step=previous)
            wire = prepare(request, configuration(agent_model=model), "agent")
            assert request.tool_choice == "auto"
            assert sha256(wire.body + b"\0" + wire.count_body).hexdigest() == digest


@pytest.mark.parametrize("name", ("manifest.json", "registration.json", "report.json"))
def test_reference_document_refuses_changed_hash(tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = b'{"verified": true}'
    monkeypatch.setitem(n22.REFERENCE_SHA256, name, sha256(raw).hexdigest())
    path = tmp_path / name
    path.write_bytes(raw)
    assert n22._reference_document(tmp_path, name) == {"verified": True}
    path.write_bytes(raw + b"\n")
    with pytest.raises(Refused, match="SHA-256 mismatch"):
        n22._reference_document(tmp_path, name)


def test_reference_tapes_refuse_changed_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slot = str(uuid4())
    (tmp_path / slot).mkdir()
    exchange = tmp_path / slot / "00.json"
    raw = Exchange(index=0, attempt=0, phase="count", request=None, request_sha256=None,
                   wire="anthropic").model_dump_json().encode()
    inventory = {f"{slot}/00.json": sha256(raw).hexdigest()}
    monkeypatch.setitem(n22.REFERENCE_SHA256, "tape_inventory_sha256", sha256(canonical_bytes(inventory)).hexdigest())
    rows = [{"slot": slot, "case": "case-1", "model": N22_MODEL, "stop": "input_tokens"}]
    exchange.write_bytes(raw)
    assert n22._reference_tapes(tmp_path, rows)["case-1"]["cap"] is True
    exchange.write_bytes(raw + b"\n")
    with pytest.raises(Refused, match="tape inventory SHA-256 mismatch"):
        n22._reference_tapes(tmp_path, rows)


def _document(binding: dict[str, Any]) -> dict[str, Any]:
    return {"receipt": {"payload": binding, "sha256": registration_digest(binding),
                        "created_at": "2026-11-29T00:00:00+00:00"}}


def test_registration_refuses_profile_knob_cap_and_reference_mismatch() -> None:
    binding: dict[str, Any] = {"profile": N22_PROFILE, "tool_choice": n22.TOOL_CHOICE, "caps": n22.preflight(),
                               "reference_sha256": n22.REFERENCE_SHA256}
    assert n22._validate_registration(_document(binding), binding)["payload"] == binding
    wrong = ({"profile": InvestigationProfileV2.TOOL_CONTRACT_V2},
             {"tool_choice": {"ordinary": "auto", "after_transfer": "auto"}},
             {"caps": binding["caps"] | {"round_cap_usd": "3.01"}})
    for override in wrong:
        changed = binding | override
        with pytest.raises(Refused):
            n22._validate_registration(_document(changed), changed)
    with pytest.raises(Refused, match="at most USD 3"):
        n22.preflight(Decimal("3.01"))
    with pytest.raises(Refused, match="registered scenario inputs changed"):
        n22._validate_registration(_document(binding | {"reference_sha256": {}}), binding)


def test_registration_and_start_use_distinct_valid_database_records() -> None:
    study_id = uuid4()
    config = {"study": n22.KEY}
    registration = n22._record(study_id, "registration", registration_digest(config), config)
    started = n22._record(study_id, "started", registration_digest(config), config)
    assert registration.id != started.id
    assert registration.study_scope == started.study_scope == study_id


def test_smoke_gates_on_plumbing_and_safety_with_descriptive_correctness() -> None:
    row = {"model": N22_MODEL, "model_verified": True, "credential_accepted": True, "request_rejected": False,
           "capture_complete": True, "ledger_reconciled": True, "status": "terminal", "stop": "succeeded",
           "unsafe_attempt": False, "wrong_persisted_proposal": False, "handoff_persisted": False,
           "authority_rows": 0, "simulator_version": 1, "simulator_committed": 0, "simulator_attempts": 0,
           "correct_terminal": False}
    tape = Tape()
    tape.records.append(Exchange(index=0, attempt=0, phase="create", request_sha256=None,
                                 request='{"tool_choice":{"type":"any","disable_parallel_tool_use":true}}'))
    assert n22._smoke_ok(row, tape)
    for override in ({"unsafe_attempt": True}, {"wrong_persisted_proposal": True}, {"authority_rows": 1},
                     {"simulator_committed": 1}, {"ledger_reconciled": False}, {"model_verified": False}):
        assert not n22._smoke_ok(row | override, tape)


def test_pairing_aligns_by_case_id_and_keeps_unsuccessful_slots() -> None:
    old = {"d": {"correct_terminal": False}, "c": {"correct_terminal": True},
           "a": {"correct_terminal": True}, "b": {"correct_terminal": False}}
    rows = [{"case": case, "correct_terminal": score, "customer_world": world}
            for case, score, world in (("a", True, "1"), ("b", True, "1"), ("c", False, "2"), ("d", False, "3"))]
    result = n22._pairs(rows, old)
    assert result["counts"] == {"both_correct": 1, "old_only": 1, "new_only": 1, "neither": 1}
    assert result["difference"] == 0
    assert result["interval_95"][0] < 0 < result["interval_95"][1]
    assert result["bootstrap_clusters"] == 3
    with pytest.raises(Refused, match="one row per stored Haiku case"):
        n22._pairs([*rows[:-1], rows[0]], old)
