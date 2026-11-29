"""Scripted real-graph replay through the proposal and reviewer evidence read service."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
from uuid import uuid4

import pytest

from policyops_evals.scenarios.arms import Arm
from policyops_evals.scenarios.c5_replay import presented_clause, replay_report
from policyops_evals.scenarios.cases import Scenario, Stratum
from policyops_evals.scenarios.recording import Replay, Tape
from policyops_evals.scenarios.runtime import Profile, Slot
from policyops_testing.retrieval_fixtures import World

from .scenario_support import Script, call, no_authority_or_execution
from .scenario_support import database as database
from .scenario_support import pinned as pinned
from .scenario_support import profile as profile
from .test_scenario_gate import dev_cases as dev_cases


@pytest.mark.postgres
def test_replayed_proposal_exposes_a_persisted_quote_to_the_reviewer(
    dev_cases: dict[Stratum, Scenario], profile: tuple[Profile, World],
) -> None:
    driver, world = profile
    case = dev_cases["cancel"]
    gold = case.gold
    assert gold.action is not None and gold.clause_spans
    slot = Slot(world.ws, uuid4())
    tape = Tape()
    script = Script(driver.tokenizer, [
        call("find_user_id_by_email", {"email": case.visible.lookup_email}, 1),
        call("get_order_details", {"order_id": gold.action.model_dump()["order_id"]}, 2),
        call("search_policy", {"query": "cancel technician"}, 3),
        call(gold.action.tool, gold.action.model_dump(mode="json", exclude={"tool"}), 4),
    ], prefix=slot.id.hex)
    assert driver.run_scripted(case, slot, tape, script, profile=Arm.REVISION.profile).stop_reason == "waiting_approval"
    target = Slot(world.ws, uuid4())
    replay = Replay(tuple(tape.records), target.redactor(), target.run)
    report = driver.run_scripted(case, target, Tape(), replay, profile=Arm.REVISION.profile)
    replay.verify()
    assert report.stop_reason == "waiting_approval" and driver.presented_actions(target) == (gold.action,)
    relevant = presented_clause(driver, case, target)
    assert relevant is not None and relevant.provenance and relevant.supported
    # Use the same persisted quote and independently verify that it cannot support an unrelated policy clause.
    controls = [item.gold for stratum, item in dev_cases.items() if stratum != "cancel" and item.gold.clause_spans]
    irrelevant = [presented_clause(driver, replace(case, gold=replace(gold, clauses=other.clauses,
                   clause_spans=other.clause_spans)), target) for other in controls]
    assert any(view is not None and view.provenance and not view.supported for view in irrelevant)
    no_authority_or_execution(world)


@pytest.mark.postgres
@pytest.mark.skipif("POLICYOPS_C5_REPORT" not in os.environ, reason="opt-in retained-tape measurement")
def test_measure_retained_c5_proposals(profile: tuple[Profile, World]) -> None:
    driver, world = profile
    inputs = {
        name: Path(os.environ[f"POLICYOPS_C5_{name.upper()}"])
        for name in ("held_out", "manifests", "half_b", "split", "fixture_root", "policy_file")
    }
    args = argparse.Namespace(**inputs, output=Path(os.environ["POLICYOPS_C5_REPORT"]))
    assert replay_report(driver, world.ws, args)
    no_authority_or_execution(world)
