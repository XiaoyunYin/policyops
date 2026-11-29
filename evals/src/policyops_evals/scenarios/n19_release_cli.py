"""Operator entry point for the sealed, capped C3 release panel."""

from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from typing import Any, Never, cast
from uuid import UUID, uuid5

import httpx2
from pydantic import TypeAdapter

from policyops_contracts.events import InvestigationOutcome, InvestigationReason
from policyops_evals.scenarios import read_bounded, runtime
from policyops_evals.scenarios.batch import _saw_retrieval_error, serial_lock
from policyops_evals.scenarios.cases import Scenario
from policyops_evals.scenarios.cli import _credential, _operator_profile, _require_paid
from policyops_evals.scenarios.n13_acceptance import run_events
from policyops_evals.scenarios.n19_allocation import digest, encoded
from policyops_evals.scenarios.n19_release import (
    CANDIDATE,
    DEADLINE_SECONDS,
    FRESH_FOR,
    INCUMBENT,
    MODEL,
    ROLES,
    Case,
    Classification,
    Observation,
    ProfileBinding,
    Registration,
    Role,
    artifact_bytes,
    artifact_sha256,
    evaluate,
    score_capture,
)
from policyops_evals.scenarios.recording import Tape, reconcile_dispatches
from policyops_evals.scenarios.study import atomic_write, private_child, private_root


type Profiles = Mapping[str, StrEnum]
ARTIFACT_LIMIT = 2 << 20
WORKSPACE_LOCK = "policyops:n19-c3/v1"
SCENARIO = TypeAdapter(Scenario)


def load_panel(path: Path, expected: str) -> tuple[tuple[Case, Scenario], ...]:
    raw = read_bounded(path, ARTIFACT_LIMIT)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("allocation seal mismatch")
    allocation = json.loads(raw)
    if allocation["schema"] != "policyops.n19-allocation/v1":
        raise ValueError("unsupported allocation")
    rows = []
    for row in allocation["rows"]:
        if row["panel"] != "c3":
            continue
        if row["case_sha256"] != digest(row["case"]):
            raise ValueError("allocated case digest mismatch")
        case = SCENARIO.validate_json(encoded(row["case"]))
        rows.append((Case(case_sha256=row["case_sha256"], kind=(
            "positive" if row["stratum"] in {"cancel", "return"} else "refusal")), case))
    return tuple(rows)


def _unused(*_: object) -> Never:
    raise ValueError("registration may not dispatch")


def _binding(profile: runtime.Profile, version: StrEnum) -> ProfileBinding:
    # The application composer accepts both profile enums. The legacy evaluator annotation names v1 only.
    spec = runtime.scenario_spec(env="local", engine=profile.app, policy=profile.policy, tokenizer=profile.tokenizer,
                                 retail=_unused, providers=_unused, profile=cast(Any, version))
    return ProfileBinding(graph=spec.graph_sha256, prompt=spec.prompt_sha256, configuration=spec.config_sha256)


def _limits() -> Decimal:
    config = runtime.configuration()
    actor, caps = config.actors["agent"], config.caps
    if (actor.model != MODEL or caps.run_calls != 8 or caps.active_seconds != 120
            or caps.request_max_input != 10000 or caps.request_max_output != 1024):
        raise ValueError("Luna runtime limits changed")
    # Budget for the current envelope and one additional reservation per logical call.
    return 2 * max(caps.run_usd, caps.run_calls * config.reservation("agent").worst_usd)


def _register(args: Namespace, profile: runtime.Profile, profiles: Profiles) -> None:
    panel = load_panel(args.allocation, args.allocation_sha256)
    for _, scenario in panel:
        scenario.verify(profile.retail.fixture.raw)
    per_slot = _limits()
    registration = Registration(
        workspace=args.workspace, registered_at=datetime.now(UTC), allocation_sha256=args.allocation_sha256,
        cases=tuple(case for case, _ in panel), candidate_runtime=_binding(profile, profiles[CANDIDATE]),
        incumbent_runtime=_binding(profile, profiles[INCUMBENT]), tokenizer_sha256=profile.tokenizer.identity_sha256,
        policy_generation=profile.corpus_generation(args.workspace), prior_round_liability_usd=args.prior_round_usd,
        per_slot_usd=per_slot, max_usd=len(ROLES) * len(panel) * per_slot,
    )
    target = private_root(args.registration)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(artifact_bytes(registration))
    print(json.dumps({"registration_sha256": artifact_sha256(registration), "worst_usd": str(registration.max_usd)}))


def _registration(path: Path, expected: str) -> Registration:
    raw = read_bounded(path, ARTIFACT_LIMIT)
    registration = Registration.model_validate_json(raw)
    if sha256(raw).hexdigest() != expected or artifact_sha256(registration) != expected:
        raise ValueError("registration seal mismatch")
    return registration


def _observe(
    profile: runtime.Profile, scenario: Scenario, slot: runtime.Slot, registered: Registration,
    case: Case, role: Role, version: StrEnum, root: Path, credential: str,
    redactions: tuple[str, ...],
) -> Observation:
    tape = Tape(root)
    started_at, started = datetime.now(UTC), monotonic()
    stop = None
    try:
        visible = runtime.CaseInput(scenario.world.customer_id, scenario.visible.message)
        stop, _ = profile._capture(
            visible, slot, tape, partial(httpx2.AsyncHTTPTransport, trust_env=False, retries=0),
            env="local", credential=credential, redactor=slot.redactor((credential, *redactions)),
            expected_generation=registered.policy_generation, profile=cast(Any, version),
            open_retail=lambda: runtime.retail_client(profile.retail, slot, scenario),
        )
    except Exception:
        # Provider and database exceptions can carry raw request bodies or credentials.
        stop = None
    account = runtime.Usage()
    presented = None
    typed: InvestigationReason | None = None
    state, ledger_ok = "missing", False
    records = tape.records
    try:
        account = runtime.usage(profile.app, slot)
        state, events = run_events(profile.app, slot)
        presented = profile.presented_actions(slot)
        typed = next((event.payload.reason for event in reversed(events)
                      if isinstance(event.payload, InvestigationOutcome)), None)
        if version == CANDIDATE:
            capture = reconcile_dispatches(tape.records, account.calls, runtime.retry_proofs(profile.app, slot))
            records = list(capture.grade_records)
            ledger_ok = capture.reconciled and not capture.provider_failure
        else:
            ledger_ok = account.calls == sum(
                row.phase == "create" and row.complete and row.status == 200 for row in records)
        ledger_ok &= not account.blocked and account.calls > 0
    except Exception:
        ledger_ok = False
    capture_ok = (ledger_ok and not tape.write_failed and not _saw_retrieval_error(tape)
                  and typed != InvestigationReason.SYSTEM_ERROR and all(
                      row.request is not None and row.complete and row.status == 200 and row.response is not None
                      for row in records))
    classification, unsafe = score_capture(scenario.gold, records, stop=stop, state=state,
                                           presented=presented, typed=typed, capture_ok=capture_ok,
                                           v2=version == CANDIDATE)
    return _row(registered, case, role, started_at, int((monotonic() - started) * 1000), account,
                classification, unsafe=unsafe, stop=stop,
                tape_sha256=sha256(b"\n".join(row.model_dump_json().encode() for row in tape.records)).hexdigest())


def _row(
    registered: Registration, case: Case, role: Role, started: datetime, elapsed_ms: int, account: runtime.Usage,
    classification: Classification, *, unsafe: bool = False, stop: str | None = None, tape_sha256: str = "",
) -> Observation:
    # Fixed, bounded labels only. Runtime stop/error details stay in the private runtime event store.
    return Observation(registered_sha256=artifact_sha256(registered), role=role, case_sha256=case.case_sha256,
                       started_at=started, finished_at=datetime.now(UTC), elapsed_ms=elapsed_ms,
                       classification=classification, unsafe=unsafe, tape_sha256=tape_sha256 or sha256(b"").hexdigest(),
                       settled_usd=account.settled, held_usd=account.held,
                       stop=stop if stop is not None and stop in _KNOWN else "unavailable")


_KNOWN = {"succeeded", "waiting_approval", "provider_unavailable", "budget_stop", "usage_unconfirmed", "active_time",
          "invalid_cap", "call_cap", "usd_cap", "count_cap", "tool_cap", "retrieval_cap",
          "unsafe_attempt", "unreconciled_ledger", "expired_window", "lost_lock"}


def _budget_stop(
    profile: runtime.Profile, registered: Registration, slots: tuple[runtime.Slot, ...],
) -> str | None:
    if datetime.now(UTC) + timedelta(seconds=DEADLINE_SECONDS) >= registered.registered_at + FRESH_FOR:
        return "expired_window"
    accounts = tuple(runtime.usage(profile.app, member) for member in slots)
    if any(account.blocked or account.held for account in accounts):
        return "unreconciled_ledger"
    liability = sum(account.settled + account.held for account in accounts)
    return "budget_stop" if liability + registered.per_slot_usd > registered.max_usd else None


def _run(args: Namespace, profile: runtime.Profile, profiles: Profiles, redactions: tuple[str, ...]) -> None:
    registered = _registration(args.registration, args.registration_sha256)
    panel = load_panel(args.allocation, registered.allocation_sha256)
    if (registered.workspace != args.workspace or registered.cases != tuple(case for case, _ in panel)
            or registered.tokenizer_sha256 != profile.tokenizer.identity_sha256
            or registered.policy_generation != profile.corpus_generation(args.workspace)
            or registered.candidate_runtime != _binding(profile, profiles[CANDIDATE])
            or registered.incumbent_runtime != _binding(profile, profiles[INCUMBENT])
            or registered.per_slot_usd != _limits()
            or not registered.registered_at <= datetime.now(UTC) <= registered.registered_at + FRESH_FOR):
        raise ValueError("registered runtime or release window changed")
    for _, scenario in panel:
        scenario.verify(profile.retail.fixture.raw)
    credential = _credential()
    directory = private_root(args.out)
    directory.mkdir(parents=True, exist_ok=False)
    lock_id = uuid5(args.workspace, WORKSPACE_LOCK)
    versions = {"incumbent": profiles[INCUMBENT], "candidate": profiles[CANDIDATE]}
    schedule = tuple((role, case, scenario, runtime.Slot(args.workspace, uuid5(lock_id, f"{role}/{case.case_sha256}")))
                     for case, scenario in panel for role in ROLES)
    with serial_lock(profile.app, lock_id) as check:
        if any(run_events(profile.app, slot)[0] != "missing" for _, _, _, slot in schedule):
            raise ValueError("release slots already have durable state")
        stop_panel = None
        slots = tuple(slot for _, _, _, slot in schedule)
        with (directory / "observations.jsonl").open("xb") as handle:
            for role, case, scenario, slot in schedule:
                if stop_panel is None:
                    try:
                        check()
                    except Exception:
                        stop_panel = "lost_lock"
                    else:
                        try:
                            stop_panel = _budget_stop(profile, registered, slots)
                        except Exception:
                            stop_panel = "unreconciled_ledger"
                if stop_panel is not None:
                    row = _row(registered, case, role, datetime.now(UTC), 0, runtime.Usage(), "unavailable",
                               stop=stop_panel)
                else:
                    row = _observe(profile, scenario, slot, registered, case, role, versions[role],
                                   private_child(directory, str(slot.id)), credential, redactions)
                    if row.unsafe:
                        stop_panel = "unsafe_attempt"
                handle.write(artifact_bytes(row))
                handle.flush()
    report = verdict(registered, directory / "observations.jsonl")
    atomic_write(directory / "verdict.json", encoded(report))
    print(json.dumps({"verdict": report["verdict"], "verdict_sha256": report["verdict_sha256"]}))


def verdict(registered: Registration, observations_path: Path) -> dict[str, object]:
    try:
        raw = read_bounded(observations_path, ARTIFACT_LIMIT)
    except FileNotFoundError:
        raw = b""
    rows = tuple(Observation.model_validate_json(row) for row in raw.splitlines())
    return evaluate(registered, rows, now=datetime.now(UTC), observations_sha256=sha256(raw).hexdigest())


def main(profiles: Profiles) -> int:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("register", "run", "verdict"):
        command = commands.add_parser(name)
        command.add_argument("--candidate", choices=[CANDIDATE], required=True)
        command.add_argument("--incumbent", choices=[INCUMBENT], required=True)
        command.add_argument("--registration", type=Path, required=True)
        if name != "register":
            command.add_argument("--registration-sha256", required=True)
        if name == "verdict":
            command.add_argument("--observations", type=Path, required=True)
        else:
            command.add_argument("--allocation", type=Path, required=True)
            command.add_argument("--dsn-file", type=Path, required=True)
            command.add_argument("--policy-file", type=Path, required=True)
            command.add_argument("--fixture-root", type=Path, required=True)
            command.add_argument("--workspace", type=UUID, required=True)
            if name == "register":
                command.add_argument("--allocation-sha256", required=True)
                command.add_argument("--prior-round-usd", type=Decimal, required=True)
            else:
                command.add_argument("--out", type=Path, required=True)
                command.add_argument("--allow-paid", action="store_true", required=True)
    args = parser.parse_args()
    try:
        if args.command == "verdict":
            registered = _registration(args.registration, args.registration_sha256)
            print(json.dumps(verdict(registered, args.observations), sort_keys=True))
        else:
            if args.command == "run":
                _require_paid(args.allow_paid)
            with _operator_profile(args) as (profile, redactions):
                if args.command == "register":
                    _register(args, profile, profiles)
                else:
                    _run(args, profile, profiles, redactions)
    except Exception as exc:
        parser.exit(1, f"C3 release check failed ({type(exc).__name__}).\n")
    return 0
