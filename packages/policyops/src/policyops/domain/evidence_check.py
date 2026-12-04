"""Required policy clauses and exact Unicode interval containment."""

from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import sha256
from types import MappingProxyType

from policyops_contracts.policy import RETAIL_POLICY, RULES_BY_ID
from policyops_contracts.retail import (
    CancelEffect,
    CancelPendingOrder,
    Effect,
    ReturnDeliveredOrderItems,
    ReturnEffect,
    ToolCall,
)


type RuleTable = Mapping[str, tuple[str, ...]]
type Interval = tuple[int, int]

AUDIT: RuleTable = MappingProxyType({
    "cancel_pending_order": ("cancel.pending_only", "cancel.order_and_reason"),
    "return_delivered_order_items": (
        "return.delivered_only", "return.order_and_items", "return.refund_method_required", "return.refund_destination",
    ),
})
STRICT: RuleTable = MappingProxyType({
    "cancel_pending_order": (*AUDIT["cancel_pending_order"], "cancel.effect"),
    "return_delivered_order_items": (*AUDIT["return_delivered_order_items"], "return.effect"),
})


class ActionEffectMismatch(ValueError):
    """The validated action and computed effect disagree."""


class PolicyIntegrityError(ValueError):
    """The policy bytes, rule ID, anchor or clause digest failed verification."""


def required_rules(call: ToolCall, effect: Effect | None, *, table: RuleTable = STRICT) -> tuple[str, ...]:
    if effect is not None and call.tool != effect.kind:
        raise ActionEffectMismatch("action and effect name different tools")
    if isinstance(call, CancelPendingOrder) and (
        not isinstance(effect, CancelEffect) or (call.order_id, call.reason) != (effect.order_id, effect.reason)
    ):
        raise ActionEffectMismatch("cancellation action and effect disagree")
    if isinstance(call, ReturnDeliveredOrderItems) and (
        not isinstance(effect, ReturnEffect)
        or (call.order_id, call.payment_method_id) != (effect.order_id, effect.refund_payment_method_id)
        or Counter(call.item_ids) != Counter(line.item_id for line in effect.items)
    ):
        raise ActionEffectMismatch("return action and effect disagree")
    return table.get(call.tool, ()) if call.tool in STRICT else ()


def clause_intervals(policy_bytes: bytes, rules: Iterable[str]) -> dict[str, Interval]:
    if sha256(policy_bytes).hexdigest() != RETAIL_POLICY.sha256:
        raise PolicyIntegrityError("policy digest mismatch")
    policy = policy_bytes.decode("utf-8")
    lines = policy.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    intervals = {}
    for rule_id in rules:
        rule = RULES_BY_ID.get(rule_id)
        if rule is None or not 1 <= rule.line_start <= rule.line_end <= len(lines):
            raise PolicyIntegrityError(f"invalid clause anchor for {rule_id}")
        start = offsets[rule.line_start - 1]
        end = offsets[rule.line_end - 1] + len(lines[rule.line_end - 1].rstrip("\r\n"))
        if sha256(policy[start:end].encode("utf-8")).hexdigest() != rule.clause_sha256:
            raise PolicyIntegrityError(f"clause digest mismatch for {rule_id}")
        intervals[rule_id] = (start, end)
    return intervals


def covered(required_intervals: Mapping[str, Interval], quotes: Iterable[Interval]) -> tuple[
    tuple[str, ...], tuple[str, ...]
]:
    candidates = tuple(quotes)
    present: list[str] = []
    missing: list[str] = []
    for rule_id, (start, end) in required_intervals.items():
        destination = present if any(left <= start and end <= right for left, right in candidates) else missing
        destination.append(rule_id)
    return tuple(present), tuple(missing)
