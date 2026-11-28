"""Offline preflight and recovery-panel denominator checks."""

from decimal import Decimal

from policyops_evals.scenarios import c2


def test_registered_bound_covers_every_physical_attempt_including_retry() -> None:
    estimate = c2.preflight()
    assert estimate["scheduled_turns_max"] == 9
    assert estimate["physical_calls_per_turn"] == 8
    assert Decimal(estimate["worst_usd"]) == Decimal("0.108864")


def test_unavailable_and_unstarted_branches_remain_in_denominators() -> None:
    report = c2.report({"valid": {"resolvable": True, "first_clarification": True, "receipt": "verified"}},
                       "a" * 64, "provider_unavailable")
    assert report["scheduled"] == 7
    assert report["resolvable_scheduled"] == 2
    assert report["first_turn_clarifications_among_resolvable"] == report["verified_receipts_among_resolvable"] == 1
    assert len(report["branches"]) == 7
    assert report["assent_and_approval"] == "scripted"
