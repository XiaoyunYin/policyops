"""Versioned run event envelope with bounded, typed payloads.

Payloads have no free-form text fields: they carry identifiers, digests,
enumerated codes and timestamps, never tool arguments, prompts or customer text.
That keeps what the schema can express narrow; it does not by itself prove the
producer is honest, so emitters remain responsible for provenance, and viewers
still need authorization checks. `event_version` changes when a payload's
meaning changes; consumers reject versions they do not know.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from policyops_contracts.base import WireModel
from policyops_contracts.consent import MessageSource
from policyops_contracts.errors import ErrorCode
from policyops_contracts.retail import TOOL_KINDS, ToolKind, ToolName
from policyops_contracts.scalars import PositiveVersion, RunScope, Sequence, Sha256Hex, Slug, UtcDatetime
from policyops_contracts.stops import StopDetails


RunState = Literal["queued", "running", "waiting_input", "waiting_approval", "reconciling",
                   "succeeded", "failed", "cancelled", "budget_exceeded"]


class RunStateChanged(WireModel):
    type: Literal["run.state_changed"] = "run.state_changed"
    previous: RunState | None
    current: RunState


class MessagePosted(WireModel):
    type: Literal["case.message_posted"] = "case.message_posted"
    message_id: UUID
    message_sequence: Sequence
    source: MessageSource


class RunStopped(WireModel):
    type: Literal["run.stopped"] = "run.stopped"
    message_id: UUID
    details: StopDetails


class InvestigationReason(StrEnum):
    MODEL_ABSTAINED = "model_abstained"
    CITATION_RECORDING_FAILED = "citation_recording_failed"
    RENDERED_ANSWER_INVALID = "rendered_answer_invalid"
    CITED_DECLINE = "cited_decline"
    SYSTEM_ERROR = "system_error"
    TARGET_CLARIFICATION_REQUIRED = "target_clarification_required"
    INSUFFICIENT_INFORMATION = "insufficient_information"


class InvestigationOutcome(WireModel):
    type: Literal["investigation.outcome"] = "investigation.outcome"
    reason: InvestigationReason


class TargetClarificationRequested(WireModel):
    type: Literal["investigation.target_clarification"] = "investigation.target_clarification"
    tool: ToolName


class TargetReplyAccepted(WireModel):
    type: Literal["investigation.target_reply_accepted"] = "investigation.target_reply_accepted"
    clarification_run_id: UUID
    message_id: UUID
    tool: ToolName


class ToolCallRequested(WireModel):
    type: Literal["tool.requested"] = "tool.requested"
    tool: ToolName
    kind: ToolKind
    call_sha256: Sha256Hex

    @model_validator(mode="after")
    def _kind_matches_tool(self) -> Self:
        if self.kind != TOOL_KINDS[self.tool]:
            raise ValueError(f"{self.tool.value} is a {TOOL_KINDS[self.tool].value} tool")
        return self


class ToolCallFinished(WireModel):
    type: Literal["tool.finished"] = "tool.finished"
    tool: ToolName
    outcome: Literal["ok", "denied", "escalated", "error", "unknown"]
    rule_id: Slug | None = None


class ExecutionChanged(WireModel):
    """A state change of one approved execution (T19), correlated by execution and operation ID. Carries no
    request, address or customer data: the receipt is referenced by its SHA-256 only."""

    type: Literal["execution.changed"] = "execution.changed"
    execution_id: UUID
    operation_id: UUID
    tool: ToolName
    state: Literal["pending", "dispatched", "succeeded", "failed", "unknown", "reconciled"]
    attempt: Annotated[int, Field(ge=0, le=100)]
    outcome: Literal["committed", "upstream_rejected", "effect_mismatch", "money_unrepresentable", "version_conflict",
                     "fenced", "precheck_refused", "cancelled_before_dispatch"] | None = None
    code: Slug | None = None
    receipt_sha256: Sha256Hex | None = None


class ProposalPresented(WireModel):
    type: Literal["proposal.presented"] = "proposal.presented"
    proposal_id: UUID
    proposal_version: PositiveVersion
    action_digest: Sha256Hex
    expires_at: UtcDatetime


class ReviewReason(StrEnum):
    REVIEW_REJECTED = "review_rejected"
    PROPOSAL_EXPIRED = "proposal_expired"
    PROPOSAL_STALE = "proposal_stale"
    RUN_DEADLINE = "run_deadline_exceeded"
    RUN_TERMINAL = "run_terminal"
    INITIATOR_REVOKED = "initiator_not_authorized"
    PRECHECK_REFUSED = "precheck_refused"
    RECORD_INVALID = "review_record_invalid"
    RETRIES_EXHAUSTED = "review_retries_exhausted"
    COMMITTED = "committed"
    FENCED = "fenced"
    UPSTREAM_REJECTED = "upstream_rejected"
    EFFECT_MISMATCH = "effect_mismatch"
    MONEY_UNREPRESENTABLE = "money_unrepresentable"
    VERSION_CONFLICT = "version_conflict"
    CANCELLED_BEFORE_DISPATCH = "cancelled_before_dispatch"
    UNCONFIRMED = "outcome_unconfirmed"


class ReviewOutcome(WireModel):
    """Factual review projection; identifiers and closed reasons only, never arguments or customer text."""

    type: Literal["review.outcome"] = "review.outcome"
    proposal_id: UUID
    proposal_version: Annotated[int, Field(ge=1, le=2**63 - 1)]
    decision_id: UUID | None = None
    execution_id: UUID | None = None
    operation_id: UUID | None = None
    outcome: Literal["succeeded", "reconciled", "refused", "unknown"]
    reason: ReviewReason
    message_id: UUID
    observed_ledger_version: Annotated[int, Field(ge=1, le=2**63 - 1)] | None = None
    receipt_sha256: Sha256Hex | None = None

    @model_validator(mode="after")
    def _truth(self) -> Self:
        execution = self.execution_id is not None
        if any(value is not None for value in (self.operation_id, self.observed_ledger_version)) != execution or (
                execution and any(value is None for value in (
                    self.decision_id, self.operation_id, self.observed_ledger_version))):
            raise ValueError("execution projections bind decision, operation and observed ledger version")
        expected = {"succeeded": ReviewReason.COMMITTED, "reconciled": ReviewReason.FENCED,
                    "unknown": ReviewReason.UNCONFIRMED}
        if self.outcome in expected:
            if not execution or self.reason != expected[self.outcome]:
                raise ValueError("outcome does not match ledger reason")
        elif self.reason in expected.values():
            raise ValueError("refusal requires a noncommit reason")
        if (self.receipt_sha256 is not None) != (self.outcome == "succeeded"):
            raise ValueError("success requires a receipt hash; other outcomes have none")
        return self


class ConsentRecorded(WireModel):
    type: Literal["consent.recorded"] = "consent.recorded"
    consent_id: UUID
    proposal_id: UUID
    action_digest: Sha256Hex


class ClarificationRequested(WireModel):
    type: Literal["consent.clarification_requested"] = "consent.clarification_requested"
    proposal_id: UUID
    reason: Literal["ambiguous_reply", "declined", "stale_presentation", "expired"]


class ApprovalDecided(WireModel):
    type: Literal["approval.decided"] = "approval.decided"
    approval_id: UUID
    proposal_id: UUID
    decision: Literal["approve", "reject"]


class EscalationRequested(WireModel):
    type: Literal["escalation.requested"] = "escalation.requested"
    rule_id: Slug


class ErrorRaised(WireModel):
    """Replayable error marker: code and identifiers only (the free-form detail stays in the response)."""

    type: Literal["error.raised"] = "error.raised"
    code: ErrorCode
    rule_id: Slug | None = None
    correlation_id: UUID
    retryable: bool


EventPayload = Annotated[
    RunStateChanged | MessagePosted | ToolCallRequested | ToolCallFinished | ProposalPresented | ConsentRecorded
    | ClarificationRequested | ApprovalDecided | EscalationRequested | ErrorRaised | ExecutionChanged | ReviewOutcome
    | RunStopped | InvestigationOutcome | TargetClarificationRequested | TargetReplyAccepted,
    Field(discriminator="type"),
]


class EventEnvelope(WireModel):
    schema_version: Literal["policyops.run-event/v1"] = "policyops.run-event/v1"
    event_id: UUID
    scope: RunScope
    sequence: Sequence
    event_version: Literal[1] = 1
    occurred_at: UtcDatetime
    payload: EventPayload

    @field_validator("event_version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        # Literal matching would accept true and 1.0 for 1 (measured even in strict mode): only an integer is a
        # version. This enforces the intended contract; valid integer 1 is unchanged on the wire.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("event_version must be an integer")
        return value
