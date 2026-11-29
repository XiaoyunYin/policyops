"""Measure proposal-linked reviewer evidence using offline retained-tape replay."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID, uuid4

from policyops.auth.service import AuthError
from policyops.persistence import repositories as repo
from policyops.persistence.database import workspace_transaction
from policyops.persistence.evaluation import registration_digest
from policyops.runtime.clock import DatabaseLeaseClock
from policyops.services.run_reads import RunReads
from policyops_contracts.clock import SystemClock
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused, c1, grading, n3, n18_evidence, study
from policyops_evals.scenarios.arms import Arm
from policyops_evals.scenarios.batch import read_result, slot_directory
from policyops_evals.scenarios.cases import Scenario
from policyops_evals.scenarios.cli import _operator_profile
from policyops_evals.scenarios.n18_evidence import output_path
from policyops_evals.scenarios.proposal_grading import ClauseGrade, grade_proposal_clauses
from policyops_evals.scenarios.recording import Exchange, Replay, ReplayMismatch, Tape
from policyops_evals.scenarios.runtime import Profile, Slot


STRATA = frozenset({"cancel", "return"})


@dataclass(frozen=True)
class ReplaySlot:
    original: UUID
    case: Scenario
    records: tuple[Exchange, ...]
    stop: str | None
    exact: bool


def held_out(root: Path, manifests: Path, fixture: Path) -> tuple[str, list[ReplaySlot]]:
    root = study.private_root(root)
    study_id, seal, binding = n18_evidence.registration(root, "policyops.scenario-study/n3-v1")
    report = n18_evidence.document(root, "held-out-report.json")
    unseal = n18_evidence.document(root, "unseal.json")
    pins = {key: value for key, value in study.MANIFEST_SHA256.items() if key.startswith("held-out.")}
    if (binding["revision"] != n3.REVISION_LABEL or binding["grader"]["sha256"] != n3.grader_digest()
            or report["registration_sha256"] != seal or unseal["registration_sha256"] != seal
            or report["unseal_sha256"] != registration_digest(unseal) or unseal["manifests"] != pins):
        raise Refused("C5 held-out source binding changed")
    cases = n3.load_cases(manifests, n3.fixture_inputs(fixture), "held-out")
    frame = n3.blocks(n3.case_groups(cases, "held-out", candidate=Arm.REVISION),
                      "held-out", study_id, UUID(binding["workspace"]))
    slots = []
    for block in frame:
        for item in block:
            if item.arm != Arm.REVISION or item.case.gold.stratum not in STRATA:
                continue
            result = read_result(root, item.slot, seal)
            if result is None:
                raise Refused("C5 held-out scheduled result missing")
            tape = study.private_child(slot_directory(root, item.slot), "tape")
            slots.append(ReplaySlot(item.slot.id, item.case, tuple(n18_evidence.exchanges(tape, result)),
                                    result.stop_reason, result.grade.primary is True))
    return seal, slots


def half_b(args: argparse.Namespace) -> tuple[str, list[ReplaySlot]]:
    root = study.private_root(args.half_b)
    report = n18_evidence.document(root, "report.json")
    seal = report["registration_sha256"]
    bound = json.loads(c1.sealed(root / "registration.json", seal))
    if (report["panel"] != "confirm" or report["complete"] is not True
            or report["selected"] != c1.CANDIDATE or bound["panel"] != "confirm"):
        raise Refused("C5 fallback requires the complete selected-profile half-B result")
    workspace = UUID(bound["workspace"])
    replaces = bound["replacement"]["aborted_registration_sha256"]
    cases = c1._cases(argparse.Namespace(panel="confirm", split=args.split, fixture_root=args.fixture_root,
                                        policy_file=args.policy_file))
    schedule = c1.schedule("confirm", cases, c1.CANDIDATE)
    manifest = c1.sealed(root / "manifest.json", bound["manifest_sha256"])
    if manifest != canonical_bytes(c1.design("confirm", schedule)):
        raise Refused("C5 fallback manifest changed")
    slots = []
    for item, row in zip(schedule, report["slots"], strict=True):
        slot = item.slot("confirm", workspace, replaces=replaces)
        if (row["slot"] != str(slot.id) or row["run"] != str(slot.run) or row["profile"] != item.profile
                or row["case"] != item.case.key or row["status"] != "observed"):
            raise Refused("C5 fallback slot differs from the registered schedule")
        if item.profile == c1.CANDIDATE and item.stratum in STRATA:
            directory = study.private_child(root, str(slot.id))
            if not directory.is_dir():
                raise Refused("C5 fallback cassette directory missing")
            tape = Tape(directory)
            slots.append(ReplaySlot(slot.id, item.case, tuple(tape.records), row["stop"], row["exact_first_proposal"]))
    return seal, slots


def presented_clause(profile: Profile, case: Scenario, slot: Slot) -> ClauseGrade | None:
    """Read the sealed proposal and serve its quotes through the real evidence read service."""
    with workspace_transaction(profile.app, slot.workspace) as conn:
        shown = repo.presented_rows_of_run(conn, slot.run)
        if not shown:
            return None
        if len(shown) != 1:
            raise ReplayMismatch("C5 requires one presented proposal per slot")
        proposal = repo.get_proposal(conn, shown[0].proposal_id, shown[0].proposal_version)
        if proposal is None:
            raise ReplayMismatch("C5 presented proposal absent")
    reviewer = profile._operator(slot, SystemClock(), role="reviewer")
    reads = RunReads(profile.app, DatabaseLeaseClock())
    try:
        evidence = [reads.evidence(reviewer, slot.run, ref.evidence_id) for ref in proposal.evidence]
    except AuthError as error:
        if error.status in {404, 409}:
            raise ReplayMismatch("linked evidence view could not be verified") from None
        raise
    result = grade_proposal_clauses(case.gold, proposal, evidence, profile.policy.text)
    if result is None:
        raise Refused("C5 replay selected an ineligible stratum")
    return result


def measure(profile: Profile, workspace: UUID, slots: Sequence[ReplaySlot], *, fallback: bool) -> dict[str, object]:
    rows = []
    failed = []
    version = c1.CANDIDATE if fallback else Arm.REVISION.profile
    for item in slots:
        target = Slot(workspace, uuid4())
        try:
            if not item.records:
                raise ReplayMismatch("empty retained cassette")
            replay = Replay(item.records, target.redactor(), target.run)
            summary = profile.run_scripted(item.case, target, Tape(), replay, profile=version)
            replay.verify()
            persisted = presented_clause(profile, item.case, target)
            if summary.stop_reason != item.stop or (persisted is not None) != (item.stop == "waiting_approval"):
                raise ReplayMismatch("terminal or presentation differs from the retained slot")
            gold_action = item.case.gold.action
            # Return item IDs are an unordered set; match the registered grader's normalization.
            presented_actions = profile.presented_actions(target) or ()
            exact = gold_action is not None and tuple(
                grading._normalize(action) for action in presented_actions) == (grading._normalize(gold_action),)
            rows.append({"slot": str(item.original), "replay_run": str(target.run), "stratum": item.case.gold.stratum,
                         "shown": persisted is not None, "supported": persisted.supported if persisted else None,
                         "provenance": persisted.provenance if persisted else None, "exact_presented": exact,
                         "covered_clauses": persisted.covered if persisted else None,
                         "required_clauses": persisted.required if persisted else None,
                         "registered_exact": item.exact})
        except ReplayMismatch as error:
            failed.append({"slot": str(item.original), "stratum": item.case.gold.stratum, "reason": str(error)})
    by_stratum = {}
    for stratum in sorted(STRATA):
        group = [row for row in rows if row["stratum"] == stratum]
        by_stratum[stratum] = {
            "scheduled": sum(item.case.gold.stratum == stratum for item in slots), "replayed": len(group),
            "shown": sum(row["shown"] is True for row in group),
            "supported": sum(row["supported"] is True for row in group),
            "exact_presented": sum(row["exact_presented"] is True for row in group),
            "registered_exact": sum(item.case.gold.stratum == stratum and item.exact for item in slots),
        }
    return {"profile": version.value, "complete": not failed, "by_stratum": by_stratum, "slots": rows,
            "replay_failures": failed}


def replay_report(profile: Profile, workspace: UUID, args: argparse.Namespace) -> bool:
    target = output_path(args.output)
    if target.exists():
        raise Refused("C5 requires a new output file")
    seal, slots = held_out(args.held_out, args.manifests, args.fixture_root)
    original = measure(profile, workspace, slots, fallback=False)
    selected = original | {"registration_sha256": seal, "source": "held-out"}
    if not original["complete"]:
        fallback_seal, fallback_slots = half_b(args)
        selected = measure(profile, workspace, fallback_slots, fallback=True) | {
            "registration_sha256": fallback_seal, "source": "half-B",
            "fallback_reason": "held-out cassette replay did not verify against the real graph",
            "held_out_attempt": selected,
        }
    raw = canonical_bytes(selected)
    with target.open("xb") as handle:
        handle.write(raw)
    print(json.dumps({key: selected[key] for key in ("source", "complete", "by_stratum")} |
                     {"sha256": sha256(raw).hexdigest()}))
    return selected["complete"] is True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("held-out", "manifests", "half-b", "split", "dsn-file", "fixture-root", "policy-file", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workspace", type=UUID, required=True)
    args = parser.parse_args()
    try:
        with _operator_profile(args) as (profile, _):
            return int(not replay_report(profile, args.workspace, args))
    except Exception as error:
        # A driver or transport exception can carry the private DSN or request content.
        print(json.dumps({"error": str(error) if isinstance(error, Refused) else type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
