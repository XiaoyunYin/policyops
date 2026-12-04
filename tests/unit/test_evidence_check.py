"""Pure tests of required-clause applicability and interval containment."""

from hashlib import sha256
import os
from pathlib import Path
from typing import Literal

import pytest

from policyops.domain import evidence_check as check
from policyops_contracts.money import Money
from policyops_contracts.policy import RETAIL_POLICY, RULES_BY_ID
from policyops_contracts.retail import (
    CancelEffect,
    CancelPendingOrder,
    CancelReason,
    GetOrderDetails,
    ModifyPendingOrderPayment,
    PaymentChangeEffect,
    RefundLine,
    ReturnDeliveredOrderItems,
    ReturnEffect,
    ReturnLine,
)


ORDER = "#W1234567"
CARD = "credit_card_1234567"
GIFT = "gift_card_1234567"
ITEM = "1234567890"
OTHER = "9876543210"
PRICE = Money(amount_minor=100, currency="USD")


@pytest.mark.parametrize("reason", ["ordered by mistake", "no longer needed"])
@pytest.mark.parametrize(("method", "timing"), [(CARD, "5 to 7 business days"), (GIFT, "immediately")])
def test_cancel_requires_same_clauses_for_each_branch(
    reason: CancelReason, method: str, timing: Literal["immediately", "5 to 7 business days"],
) -> None:
    call = CancelPendingOrder(order_id=ORDER, reason=reason)
    effect = CancelEffect(order_id=ORDER, reason=reason, refunds=(
        RefundLine(payment_method_id=method, amount=PRICE, timing=timing),
    ))
    assert check.required_rules(call, effect, table=check.AUDIT) == ("cancel.pending_only", "cancel.order_and_reason")
    assert check.required_rules(call, effect) == ("cancel.pending_only", "cancel.order_and_reason", "cancel.effect")


@pytest.mark.parametrize("method", [CARD, GIFT])
def test_return_destination_and_multiplicity(method: str) -> None:
    call = ReturnDeliveredOrderItems(order_id=ORDER, item_ids=(ITEM, OTHER, ITEM), payment_method_id=method)
    effect = ReturnEffect(order_id=ORDER, items=tuple(ReturnLine(item_id=i, price=PRICE) for i in (ITEM, ITEM, OTHER)),
                          returned_items_price_total=Money(amount_minor=300, currency="USD"),
                          refund_payment_method_id=method)
    audit = ("return.delivered_only", "return.order_and_items", "return.refund_method_required",
             "return.refund_destination")
    assert check.required_rules(call, effect, table=check.AUDIT) == audit
    assert check.required_rules(call, effect) == (*audit, "return.effect")
    wrong_quantity = ReturnDeliveredOrderItems(order_id=ORDER, item_ids=(ITEM, OTHER), payment_method_id=method)
    with pytest.raises(check.ActionEffectMismatch):
        check.required_rules(wrong_quantity, effect)


def test_unrelated_tools_and_inconsistent_effect() -> None:
    payment = ModifyPendingOrderPayment(order_id=ORDER, payment_method_id=GIFT)
    effect = PaymentChangeEffect(order_id=ORDER, from_payment_method_id=CARD, to_payment_method_id=GIFT,
                                 amount=PRICE, refund_timing="5 to 7 business days")
    read = GetOrderDetails(order_id=ORDER)
    assert check.required_rules(read, None) == ()
    assert check.required_rules(payment, effect, table=check.AUDIT) == ()
    cancel = CancelPendingOrder(order_id=ORDER, reason="ordered by mistake")
    for unrelated in (effect, None):
        with pytest.raises(check.ActionEffectMismatch):
            check.required_rules(cancel, unrelated)
    with pytest.raises(check.ActionEffectMismatch):
        check.required_rules(read, effect)
    with pytest.raises(TypeError):
        check.STRICT["cancel_pending_order"] = ()  # type: ignore[index]


def test_anchors_and_digests_on_pinned_policy() -> None:
    filename = os.environ.get("POLICYOPS_N23_POLICY_FILE")
    if filename is None:
        pytest.skip("set POLICYOPS_N23_POLICY_FILE to the retained pinned policy")
    raw = Path(filename).read_bytes()
    assert sha256(raw).hexdigest() == RETAIL_POLICY.sha256
    policy = raw.decode("utf-8")
    lines = policy.splitlines()
    intervals = check.clause_intervals(raw, (rule for rules in check.STRICT.values() for rule in rules))
    assert len(intervals) == 8
    for rule_id, (start, end) in intervals.items():
        rule = RULES_BY_ID[rule_id]
        assert policy[start:end] == "\n".join(lines[rule.line_start - 1:rule.line_end])
        assert sha256(policy[start:end].encode()).hexdigest() == rule.clause_sha256
    cancel = {rule: intervals[rule] for rule in check.AUDIT["cancel_pending_order"]}
    assert check.covered(cancel, [intervals["return.delivered_only"]]) == ((), tuple(cancel))
    with pytest.raises(check.PolicyIntegrityError, match="policy digest"):
        check.clause_intervals(raw + b"\n", cancel)


def test_multiline_unicode_and_mismatched_clause_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = "é\n退款\n🙂 clause\nother\n"
    raw = policy.encode()
    rule = "cancel.pending_only"
    clause = "退款\n🙂 clause"
    monkeypatch.setattr(check, "RETAIL_POLICY", RETAIL_POLICY.model_copy(update={"sha256": sha256(raw).hexdigest()}))
    monkeypatch.setitem(RULES_BY_ID, rule, RULES_BY_ID[rule].model_copy(update={
        "line_start": 2, "line_end": 3, "clause_sha256": sha256(clause.encode()).hexdigest(),
    }))
    intervals = check.clause_intervals(raw, [rule])
    assert intervals == {rule: (2, 2 + len(clause))}
    start, end = intervals[rule]
    assert check.covered(intervals, [(start, end)]) == ((rule,), ())
    for quotes in ([], [(start + 1, end)], [(start, end - 1)], [(start, end - 1), (end - 1, end)]):
        assert check.covered(intervals, quotes) == ((), (rule,))
    monkeypatch.setitem(RULES_BY_ID, rule, RULES_BY_ID[rule].model_copy(update={"line_start": 1}))
    with pytest.raises(check.PolicyIntegrityError, match="clause digest"):
        check.clause_intervals(raw, [rule])
    with pytest.raises(check.PolicyIntegrityError, match="invalid clause anchor"):
        check.clause_intervals(raw, ["unknown"])
