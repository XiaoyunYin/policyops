"""Synthetic retained tapes for the two development panel layouts."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import pytest

from policyops_contracts.policy import RETAIL_POLICY
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused
from policyops_evals.scenarios import n23_evidence as n23


WORKSPACE = UUID(int=1)
CASE = "synthetic-case"
CANCEL = "cancel_pending_order"
INTERVALS = {
    "cancel.pending_only": (5, 20),
    "cancel.order_and_reason": (30, 50),
    "cancel.effect": (995, 1005),
}
POLICY = "é" * 1050 + "b" * 35
SEARCH = {"type": "function_call", "name": "search_policy", "call_id": "retrieval"}
WRITE = {
    "type": "function_call", "name": CANCEL, "call_id": "write",
    "arguments": json.dumps({"order_id": "#W1234567", "reason": "ordered by mistake"}),
}


def _save(path: Path, document: dict[str, Any]) -> str:
    raw = canonical_bytes(document)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _exchange(index: int, history: list[dict[str, Any]], output: list[dict[str, Any]]) -> dict[str, Any]:
    request = json.dumps({"input": history})
    response = json.dumps({"status": "completed", "output": output})
    return {
        "index": index, "phase": "create", "complete": True, "status": 200,
        "request": request, "request_sha256": sha256(request.encode()).hexdigest(),
        "response": response, "response_sha256": sha256(response.encode()).hexdigest(),
    }


def _delivery(start: int, end: int) -> dict[str, Any]:
    return {
        "type": "function_call_output", "call_id": "retrieval",
        "output": f"Retrieval step 0\n[E1] tau2:retail/policy version 1 | Section | chars {start}-{end}\n"
        + POLICY[start:end],
    }


@pytest.mark.parametrize("layout", ["c1", "c4"])
def test_panels_use_registered_schedule_exactness_and_final_write(tmp_path: Path, layout: str) -> None:
    profile = n23.V1R1 if layout == "c1" else n23.V2
    arms = {"profile": profile} if layout == "c1" else {"model": n23.LUNA}
    item = {"case": CASE, "stratum": "multi_resolvable", "customer_world": "world", **arms}
    manifest: dict[str, Any] = {"slots": [item]}
    binding = {"workspace": str(WORKSPACE)}
    observation = {"status": "observed", "stop": "waiting_approval", "exact_first_proposal": True,
                   "timestamps": {"proposal_persisted_at": "time"}}
    if layout == "c1":
        name = f"policyops:c1/n21-v1/confirm/{profile}/{CASE}"
        binding["panel"] = "confirm"
        manifest.update(panel="confirm", policy_sha256=RETAIL_POLICY.sha256)
    else:
        name = f"n19-c4-paired-v2/panel/{n23.LUNA}/{CASE}"
        binding.update(profile=profile, policy_sha256=RETAIL_POLICY.sha256)
        manifest.update(profile=profile, schema="n19-c4-paired-v2")
        other_name = f"n19-c4-paired-v2/panel/other-model/{CASE}"
        other_arm: dict[str, Any] = item | {"model": "other-model", "slot": str(uuid5(WORKSPACE, other_name))}
        manifest["slots"].append(other_arm)
    binding["manifest_sha256"] = _save(tmp_path / "manifest.json", manifest)
    if layout == "c1":
        seal = _save(tmp_path / "registration.json", binding)
    else:
        seal = sha256(canonical_bytes(binding)).hexdigest()
        _save(tmp_path / "registration.json",
              {"study_id": str(UUID(int=2)), "receipt": {"payload": binding, "sha256": seal}})
    slot_id = uuid5(WORKSPACE, name)
    directory = tmp_path / str(slot_id)
    directory.mkdir()
    row = {"case": CASE, "stratum": item["stratum"], "slot": str(slot_id), **arms}
    if layout == "c1":
        _save(directory / "observation.json", observation)
        rows = [row | observation | {"run": str(uuid5(slot_id, "workbench-run"))}]
    else:
        rows = [row | {"status": "terminal", "stop": "waiting_approval", "exact_persisted_proposal": False,
                       "grade": {"stop": "waiting_approval", "primary": True}}, other_arm]
    _save(tmp_path / "report.json", {"complete": True, "registration_sha256": seal, "slots": rows})
    _save(directory / "00.json", _exchange(0, [], [WRITE]))
    _save(directory / "01.json", _exchange(1, [], [SEARCH]))
    _save(directory / "02.json", _exchange(2, [SEARCH, _delivery(0, 1050)], [{"type": "message"}, WRITE]))
    (slot,) = n23.panel_slots(tmp_path, layout, (profile,))
    scored = n23.score(slot, POLICY, INTERVALS)
    assert slot.shown and slot.exact == (layout == "c1")
    assert scored.evidence.exchange == 2
    assert scored.decisions["AUDIT"].supported
    assert not scored.decisions["STRICT"].supported
    assert scored.decisions["STRICT"].reason == "quote truncated at 1000 code points"
    metrics = n23.metrics([scored])
    assert metrics["strata"] == {"multi_resolvable": 1}
    assert metrics["tables"]["STRICT"]["handoff"] == {"count": 1, "denominator": 1}
    assert metrics["tables"]["AUDIT"]["completion"] == {"count": int(slot.exact), "denominator": 1}
    assert metrics["disagreements"]["count"] == 1


def test_retrieval_after_write_cannot_earn_coverage(tmp_path: Path) -> None:
    _save(tmp_path / "00.json", _exchange(0, [], [WRITE]))
    _save(tmp_path / "01.json", _exchange(1, [SEARCH, _delivery(0, 1050)], [{"type": "message"}]))
    slot = n23.Slot("slot", CASE, "world", "cancel", n23.V1R1, True, True, tmp_path)
    scored = n23.score(slot, POLICY, INTERVALS)
    assert scored.decisions["AUDIT"].reason == "no retrieval before write"
    _save(tmp_path / "01.json", _exchange(1, [SEARCH, _delivery(1050, 1080)], [WRITE]))
    assert n23.score(slot, POLICY, INTERVALS).decisions["AUDIT"].reason == "wrong section or no delivered section"


def test_slot_and_chunk_integrity(tmp_path: Path) -> None:
    record = _exchange(0, [SEARCH, _delivery(0, 1050)], [WRITE])
    _save(tmp_path / "00.json", record)
    slot = n23.Slot("slot", CASE, "world", "cancel", n23.V1R1, True, True, tmp_path)
    with pytest.raises(Refused, match="bind uniquely"):
        n23.score(slot, "x" * len(POLICY), INTERVALS)
    _save(tmp_path / "00.json", record | {"request_sha256": "unbound"})
    with pytest.raises(Refused, match="body digest"):
        n23.score(slot, POLICY, INTERVALS)
