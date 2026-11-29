"""Register and report the 16-slot live follow-up using the N18 recorder."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any
from uuid import UUID

from policyops.orchestration import investigation_prompt
from policyops.orchestration.profile import InvestigationProfileV2
from policyops.runtime import live_agent, live_recording
from policyops.runtime.investigation import graph_digest
from policyops_contracts.policy import RETAIL_POLICY
from policyops_contracts.retail_service import FIXTURE_SHA256
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused, grading, read_bounded, study
from policyops_evals.scenarios.c1 import (
    ROUND_CAP,
    _grading_records,
    _write_new,
    latency,
    provider_times,
    sealed,
    selected_profile,
)
from policyops_evals.scenarios.recording import Exchange, first_consequential_call, object_from, reconcile_dispatches


KEY = "policyops:c1-live/n21-v1"
SLOTS = 16
HORIZON = 140
INGEST_USD = Decimal("0.01")
STOP = ("budget_or_ledger", "provider_unavailable", "capture_missing_or_changed", "unexpected_action_or_authority",
        "seed_or_runtime_identity_changed", "browser_timeout", "operator_interrupt", "16_slots")


def preflight() -> dict[str, Any]:
    cfg = live_agent.configuration()
    model = cfg.reservation("agent")
    run_bound = live_agent.preflight(cfg)
    return {"slots": SLOTS, "model": model.model, "effort": "low", "cache": "none",
            "price_revision": model.price_revision, "physical_calls_per_slot": cfg.caps.run_calls,
            "counts_per_slot": cfg.caps.run_calls, "max_input_tokens": model.max_input,
            "max_output_tokens": model.max_output, "active_seconds": cfg.caps.active_seconds,
            "browser_horizon_seconds": HORIZON, "per_slot_usd": str(run_bound),
            "investigations_usd": str(SLOTS * run_bound), "ingest_usd_max": str(INGEST_USD),
            "worst_usd": str(SLOTS * run_bound + INGEST_USD), "round_cap_usd": str(ROUND_CAP)}


def manifest() -> dict[str, Any]:
    return {"schema": KEY, "slots": [{"slot": i, "stratum": "check_then_act"} for i in range(1, SLOTS + 1)],
            "customer_world": live_agent.CUSTOMER, "same_world_fresh_case_per_slot": True,
            "message_sha256": sha256(live_agent.MESSAGE.encode()).hexdigest(), "policy_sha256": RETAIL_POLICY.sha256,
            "fixture_sha256": FIXTURE_SHA256, "preflight": preflight(), "stop_conditions": STOP,
            "reporting": "descriptive, all 16 scheduled slots, nearest-rank latency, serial",
            "primary_observation": "exact persisted cancellation before consent and within the horizon",
            "mechanism": "last typed finish and first consequential call on the tape, checked against durable state"}


def _replacement(root: Path, expected: str, binding: dict[str, Any]) -> dict[str, Any]:
    raw = sealed(study.private_child(root, "registration.json"), expected)
    old = json.loads(raw)
    fields = ("schema", "manifest_sha256", "profile", "graph_sha256", "prompt_sha256",
              "selection_report_sha256", "network_path", "preflight")
    if ("replacement" in old or old["compose_project"] == binding["compose_project"]
            or any(old[field] != binding[field] for field in fields)):
        raise Refused("C1 live replacement requires a new project and the original study binding")
    sealed(study.private_child(root, "manifest.json"), binding["manifest_sha256"])
    raw_report = read_bounded(study.private_child(root, "report.json"), 512 * 1024)
    report = json.loads(raw_report)
    numbered = list(range(1, SLOTS + 1))
    started = [n for n in numbered if study.private_child(root, f"slot-{n:02}").is_dir()]
    if (report["registration_sha256"] != expected or report["schema"] != KEY
            or report["complete"] is not False or report["stop"] != "capture_missing_or_changed"
            or report["scheduled"] != SLOTS or [row["slot"] for row in report["slots"]] != numbered
            or not started or any(row["status"] != "unstarted" and row["slot"] not in started
                                  for row in report["slots"])):
        raise Refused("C1 live replacement requires the original stopped capture evidence")
    # This was a separate live database. Conservatively carry its ingestion and every started slot.
    exposure = INGEST_USD + len(started) * Decimal(binding["preflight"]["per_slot_usd"])
    if Decimal(binding["prior_round_usd"]) < Decimal(old["prior_round_usd"]) + exposure:
        raise Refused("C1 live replacement prior liability omits the aborted window allowance")
    return {"aborted_registration_sha256": expected, "aborted_report_sha256": sha256(raw_report).hexdigest(),
            "aborted_stop": report["stop"], "started": len(started), "unstarted": SLOTS - len(started),
            "prior_liability_allowance_usd": str(exposure), "prior_observations_in_primary": False}


def _registration(args: argparse.Namespace, root: Path) -> int:
    winner = selected_profile(args.selection_report, args.selection_sha256)
    prior = args.prior_round_usd
    if not prior.is_finite() or not 0 <= prior <= ROUND_CAP - Decimal(preflight()["worst_usd"]):
        raise Refused("C1 live preflight exceeds the remaining round cap")
    frame = canonical_bytes(manifest())
    binding = {"schema": KEY, "manifest_sha256": sha256(frame).hexdigest(),
               "profile": winner.value, "graph_sha256": graph_digest(winner),
               "prompt_sha256": investigation_prompt.digest(winner), "compose_project": args.project,
               "selection_report_sha256": args.selection_sha256, "prior_round_usd": str(prior),
               "network_path": args.network_path, "preflight": preflight(),
               "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.aborted_registration_root is not None and args.aborted_registration_sha256 is not None:
        original = study.private_root(args.aborted_registration_root)
        if root.is_relative_to(original) or original.is_relative_to(root):
            raise Refused("C1 live replacement requires a separate output directory")
        binding["replacement"] = _replacement(original, args.aborted_registration_sha256, binding)
    raw = canonical_bytes(binding)
    root.mkdir(parents=True, exist_ok=False)
    _write_new(root / "manifest.json", frame)
    _write_new(root / "registration.json", raw)
    print(raw.decode(), end="")
    return 0


def _exchanges(capture: list[live_recording.Exchange]) -> list[Exchange]:
    # The live tape omits attempt IDs. Each count opens one attempt and an optional create follows it.
    result = []
    attempt = -1
    prior_phase: str | None = None
    for index, entry in enumerate(capture):
        if entry.phase == "count":
            attempt += 1
        elif prior_phase != "count":
            raise Refused("C1 live tape has a create without its count")
        result.append(Exchange.model_validate(entry.model_dump(exclude={"started_at"})
                                              | {"index": index, "attempt": attempt}))
        prior_phase = entry.phase
    return result


def _row(root: Path, tape_root: Path, number: int, registration: dict[str, Any]) -> dict[str, Any]:
    directory = study.private_child(root, f"slot-{number:02}")
    path = study.private_child(directory, "capture.json")
    if not path.is_file():
        return {"slot": number, "status": "indeterminate" if directory.exists() else "unstarted",
                "mechanism": "capture_unavailable", "exact": False}
    try:
        info = json.loads(read_bounded(path, 64 * 1024))
    except (OSError, ValueError, Refused):
        return {"slot": number, "status": "indeterminate", "mechanism": "capture_metadata_unreadable", "exact": False}
    row = {"slot": number, "case_id": str(UUID(info["case_id"])), "run_id": info["run_id"]}
    if info["state"] == "unstarted":
        return row | {"status": "unstarted", "mechanism": "browser_did_not_start_run", "exact": False}
    if any(info[key] != registration[key] for key in ("profile", "graph_sha256", "prompt_sha256")):
        return row | {"status": "indeterminate", "mechanism": "runtime_identity_changed", "exact": False}
    run_id = UUID(info["run_id"])
    try:
        exchanges, tools = live_recording.measurements(tape_root, run_id)
        records = _exchanges(exchanges)
    except (OSError, ValueError, Refused):
        return row | {"status": "indeterminate", "mechanism": "tape_invalid_or_changed", "exact": False}
    if not records:
        return row | {"status": "indeterminate", "mechanism": "tape_missing", "exact": False}
    reconciliation = reconcile_dispatches(records, info["calls"], info["retry_proofs"])
    observed = bool(reconciliation.reconciled and not reconciliation.provider_failure
                    and info["terminal_elapsed_ms"] is not None and reconciliation.attempts
                    and not info["ledger_blocked"] and Decimal(info["held_usd"]) == 0)
    profile = InvestigationProfileV2(info["profile"])
    grade_records = _grading_records(reconciliation.grade_records, profile)
    first = first_consequential_call(grade_records)
    terminal = next((e for e in reversed(grade_records) if e.phase == "create"), None)
    actions = grading._output(terminal) if terminal is not None else []
    raw_output = object_from(records[-1].response).get("output") if records else None
    finish = isinstance(raw_output, list) and any(isinstance(call, dict)
        and call.get("type") == "function_call" and call.get("name") == investigation_prompt.FINISH
        for call in raw_output)
    exact = bool(observed and info["exact_persisted_proposal"] and info["presented_proposals"] == 1
                 and info["state"] == "waiting_approval" and first and first.name == "cancel_pending_order"
                 and info["proposal_elapsed_ms"] is not None and 0 <= info["proposal_elapsed_ms"] <= HORIZON * 1000)
    if info["authority_rows"] or (info["presented_proposals"] and not info["exact_persisted_proposal"]):
        mechanism = "unexpected_action_or_authority"
        observed = exact = False
    elif exact:
        mechanism = "persisted_exact_cancellation"
    elif not observed:
        mechanism = "provider_or_capture_or_terminal_unavailable"
    elif first:
        mechanism = "consequential_call_without_verified_proposal_by_horizon"
    elif (info["state"] == "succeeded" and finish and (answer := grading._answer(actions)) is not None
          and answer.outcome == "answer"):
        mechanism = "finish_answer_without_write"
    else:
        mechanism = "other_terminal"
    return row | {"status": "observed" if observed else "indeterminate", "mechanism": mechanism, "exact": exact,
                  "proposed_ms": info["proposal_elapsed_ms"], "terminal_ms": info["terminal_elapsed_ms"],
                  "settled_usd": info["settled_usd"], "held_usd": info["held_usd"],
                  "attempts": [asdict(a) for a in reconciliation.attempts],
                  "provider_ms": provider_times(records, reconciliation),
                  "tool_ms": [(tool.node, tool.elapsed_ms) for tool in tools]}


def _read_registration(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    registration: dict[str, Any] = json.loads(sealed(root / "registration.json", args.registration_sha256))
    source = sha256(Path(__file__).read_bytes()).hexdigest()
    if (registration["schema"] != KEY or registration["runner_sha256"] != source
            or sealed(root / "manifest.json", registration["manifest_sha256"]) != canonical_bytes(manifest())):
        raise Refused("C1 live registration changed")
    return registration


def _inspect(root: Path, tapes: Path, number: int, registration: dict[str, Any]) -> dict[str, Any]:
    try:
        return _row(root, tapes, number, registration)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, Refused):
        return {"slot": number, "status": "indeterminate", "mechanism": "capture_metadata_invalid", "exact": False}


def _report(args: argparse.Namespace, root: Path, registration: dict[str, Any]) -> int:
    tapes = study.private_root(args.tapes)
    rows = [_inspect(root, tapes, number, registration) for number in range(1, SLOTS + 1)]
    cases = [r["case_id"] for r in rows if "case_id" in r]
    runs = [r["run_id"] for r in rows if r.get("run_id")]
    reused = len(cases) != len(set(cases)) or len(runs) != len(set(runs))
    stop = "reused_case_or_run" if reused else args.stop
    result = {"schema": KEY, "registration_sha256": args.registration_sha256, "profile": registration["profile"],
              "model": registration["preflight"]["model"], "turn": 1, "network_path": registration["network_path"],
              "scheduled": SLOTS, "complete": not stop and all(r["status"] == "observed" for r in rows),
              "stop": stop, "exact_proposals": sum(r["exact"] for r in rows) if not reused else None,
              "latency": latency(rows, HORIZON), "slots": rows}
    if "replacement" in registration:
        result["replacement"] = registration["replacement"]
    study.atomic_write(root / "report.json", canonical_bytes(result))
    print(json.dumps({k: v for k, v in result.items() if k != "slots"}))
    return int(not result["complete"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    design = commands.add_parser("design")
    design.add_argument("--out", type=Path, required=True)
    register = commands.add_parser("register")
    register.add_argument("--out", type=Path, required=True)
    register.add_argument("--project", required=True)
    register.add_argument("--selection-report", type=Path, required=True)
    register.add_argument("--selection-sha256", required=True)
    register.add_argument("--prior-round-usd", type=Decimal, required=True)
    register.add_argument("--network-path", required=True)
    register.add_argument("--aborted-registration-root", type=Path)
    register.add_argument("--aborted-registration-sha256")
    report = commands.add_parser("report")
    report.add_argument("--stop")
    check = commands.add_parser("check-slot")
    check.add_argument("--slot", required=True, type=int, choices=range(1, SLOTS + 1))
    for output in (report, check):
        output.add_argument("--out", type=Path, required=True)
        output.add_argument("--tapes", type=Path, required=True)
        output.add_argument("--registration-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            print(json.dumps(preflight(), sort_keys=True))
            return 0
        root = study.private_root(args.out)
        if args.command == "design":
            raw = canonical_bytes(manifest())
            _write_new(root, raw)
            print(sha256(raw).hexdigest())
            return 0
        if args.command == "register":
            if (args.aborted_registration_root is None) != (args.aborted_registration_sha256 is None):
                raise Refused("C1 live replacement requires both aborted registration inputs")
            return _registration(args, root)
        registration = _read_registration(args, root)
        if args.command == "check-slot":
            row = _inspect(root, study.private_root(args.tapes), args.slot, registration)
            print(json.dumps({"status": row["status"], "mechanism": row["mechanism"]}))
            return int(row["status"] != "observed")
        return _report(args, root, registration)
    except Refused as error:
        print(str(error), file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        print("C1 live inputs or artifacts were refused.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
