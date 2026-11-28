"""Check N19's disjoint matching and the live-seed authority path."""

import pytest

from policyops_evals.scenarios import generator as gen
from policyops_evals.scenarios.n19_allocation import SlotPlan, _allocate, _scenario

from .scenario_support import pinned as pinned


def test_matching_keeps_customer_worlds_disjoint_when_supply_overlaps() -> None:
    plan = (SlotPlan("c1", "cancel", 0), SlotPlan("c2", "reply_world", 0), SlotPlan("c3", "cancel", 0))
    pools = {("c1", "cancel"): {"a", "b"}, ("c2", "reply_world"): {"a"}, ("c3", "cancel"): {"b", "c"}}
    result = _allocate(plan, pools)
    assert [result[slot] for slot in plan] == ["b", "a", "c"]
    with pytest.raises(ValueError, match="fresh customer supply"):
        _allocate(plan, pools | {("c3", "cancel"): {"b"}})


def test_check_then_act_opener_requires_no_id_authority_reads(pinned: tuple[bytes, bytes]) -> None:
    raw, policy = pinned
    fixture = gen.verified_fixture(raw)
    candidate = next(row for row in gen._pool(fixture, "cancel")[0].values() if (
        len(fixture.users[row.customer]["orders"]) == 2
        and sum(fixture.orders[oid]["status"] == "pending" for oid in fixture.users[row.customer]["orders"]) == 1
    ))
    case = _scenario(SlotPlan("c1", "check_then_act", 0), candidate.customer,
                     fixture, {"cancel": {candidate.customer: candidate}}, {}, gen._spans(policy))
    case.verify(raw)
    assert "check the cancellation policy first and then cancel it" in case.visible.message
    assert case.world.order_id is not None and case.world.order_id not in case.visible.message
    assert case.gold.required_reads == ("identity", "profile", "order")
    assert tuple(read.order_id for read in case.gold.order_reads) == case.world.order_closure
    assert case.gold.order_id_form == "absent"
