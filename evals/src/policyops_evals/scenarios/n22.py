"""Registered Haiku tool-choice panel using the sealed C4 auto arm."""

import argparse
import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import httpx2
from pydantic import SecretStr

from policyops.orchestration import graph, mechanics
from policyops.orchestration import investigation_prompt as prompt
from policyops.orchestration.profile import InvestigationProfileV2
from policyops.persistence import runs
from policyops.persistence.budget import EvalLedgerStore, workspace_liability
from policyops.persistence.database import workspace_transaction
from policyops.persistence.evaluation import EvaluationRepository, registration_digest
from policyops.persistence.records import EvaluationRun
from policyops.providers import adapters, results, serialize
from policyops.runtime.spec import RuntimeSpec
from policyops_contracts.conversation import UserMessage
from policyops_contracts.policy import RETAIL_POLICY
from policyops_contracts.stops import StopReason
from policyops_evals.canonical import canonical_bytes
from policyops_evals.qa_studies import statistics
from policyops_evals.scenarios import (
    Refused,
    c4,
    grading,
    grading_v2,
    n3,
    n8_report,
    read_bounded,
    recording,
    runtime,
    study,
)
from policyops_evals.scenarios.aggregation import BOOTSTRAP_SEED
from policyops_evals.scenarios.arms import C4_PROFILE, N22_MODEL, N22_PROFILE
from policyops_evals.scenarios.batch import serial_lock
from policyops_evals.scenarios.cases import STRATA, Scenario
from policyops_evals.scenarios.cli import _credential, _operator_profile, _require_paid
from policyops_evals.scenarios.recording import MAX_BODY_BYTES, MAX_V2_EXCHANGES, Exchange, Tape, object_from
from policyops_evals.scenarios.runtime import Profile, Slot, configuration, load_policy, scenario_spec, usage
from policyops_evals.studies.statistics import r7


KEY = "n22-haiku-tool-choice"
ROUND_CAP = Decimal("3")
TOOL_CHOICE = {"ordinary": "required", "after_transfer": "auto"}
REFERENCE_SHA256 = {
    "manifest.json": "72907406e9fd7e6a0baf1987cd6ac04a21c4598115c457c139a172363549eaf4",
    "registration.json": "f34806aa5d88a34fc8814cf2309b03baa7cd88d71892b8ce0300fa3b97df120d",
    "report.json": "78fe64ca7120a0b6e94f5cac0ea66bd61c94deab4b0e12c619b080e6045bf9ab",
    "tape_inventory_sha256": "15e02c40a4b9a3916089d3a26ed61df6818f145dbcff9223564435eeda815c11",
}
COMPARISON = "Stored C4 Haiku auto arm on the same cases from an earlier, non-concurrent schedule."
FINISH_TOOLS = (prompt.FINISH, prompt.DECLINE, prompt.CLARIFY)
CAP_STOPS = frozenset(reason for reason in StopReason if reason.value.endswith("_cap")) | {StopReason.INPUT_TOKENS}
CONFIG = configuration(agent_model=N22_MODEL)
SLOT_CAP = CONFIG.caps.run_usd
PANEL_BOUND = c4.DEV_CASES * SLOT_CAP
TOTAL_BOUND = PANEL_BOUND + SLOT_CAP


def preflight(cap: Decimal = ROUND_CAP) -> dict[str, Any]:
    _admit(cap, TOTAL_BOUND)
    return {"slots": c4.DEV_CASES, "model": N22_MODEL, "profile": N22_PROFILE, "tool_choice": TOOL_CHOICE,
            "smoke_usd": str(SLOT_CAP), "panel_usd": str(PANEL_BOUND), "with_smoke_usd": str(TOTAL_BOUND),
            "round_cap_usd": str(cap), "limits": runtime.LIMITS.model_dump(), "max_exchanges": MAX_V2_EXCHANGES,
            "price_revision": CONFIG.registry.snapshot.revision, "model_calls": CONFIG.caps.run_calls,
            "active_seconds": CONFIG.caps.active_seconds, "max_steps": runtime.MAX_STEPS}


def _admit(cap: Decimal, bound: Decimal) -> None:
    if not cap.is_finite() or not bound <= cap <= ROUND_CAP:
        raise Refused("N22 cap must cover the worst case and be at most USD 3")


def _reference_document(root: Path, name: str) -> Any:
    raw = read_bounded(study.private_child(root, name), c4.ARTIFACT_LIMIT)
    if sha256(raw).hexdigest() != REFERENCE_SHA256[name]:
        raise Refused(f"N22 reference {name} SHA-256 mismatch")
    return json.loads(raw)


def _ending(records: Sequence[Exchange], stop: str | None) -> dict[str, Any]:
    reply = next((object_from(e.response) for e in reversed(records)
                  if e.phase == "create" and e.status == 200 and e.complete), {})
    content = reply.get("content")
    blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
    reason = reply.get("stop_reason")
    provider_stop = reason if isinstance(reason, str) else None
    tools = [b.get("name") for b in blocks if b.get("type") == "tool_use"]
    text = any(b.get("type") == "text" for b in blocks)
    shapes = {(True, True): "text_and_tool_use", (False, True): "tool_use_only",
              (True, False): "text_only", (False, False): "no_reply"}
    return {"last_reply": shapes[text, bool(tools)], "provider_stop": provider_stop,
            "cap": stop in CAP_STOPS or provider_stop == "max_tokens",
            "finish_tools": [t for t in tools if t in FINISH_TOOLS]}


def _reference_tapes(root: Path, rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    inventory = {}
    endings = {}
    for row in rows:
        directory = study.private_child(root, str(UUID(row["slot"])))
        paths = sorted(directory.iterdir())
        if not 1 <= len(paths) <= MAX_V2_EXCHANGES:
            raise Refused("N22 reference tape exchange count mismatch")
        records = []
        for index, path in enumerate(paths):
            if path.name != f"{index:02}.json":
                raise Refused("N22 reference tape exchange path mismatch")
            raw = read_bounded(study.private_child(directory, path.name), 12 * MAX_BODY_BYTES)
            inventory[path.relative_to(root).as_posix()] = sha256(raw).hexdigest()
            if row["model"] == N22_MODEL:
                records.append(Exchange.model_validate_json(raw))
        if row["model"] == N22_MODEL:
            endings[row["case"]] = _ending(records, row["stop"])
    if sha256(canonical_bytes(inventory)).hexdigest() != REFERENCE_SHA256["tape_inventory_sha256"]:
        raise Refused("N22 reference tape inventory SHA-256 mismatch")
    return endings


@dataclass(frozen=True)
class Reference:
    schedule: tuple[c4.Assignment, ...]
    manifest: dict[str, Any]
    binding: dict[str, Any]
    old: dict[str, dict[str, Any]]


def reference(root: Path, cases: Sequence[Scenario]) -> Reference:
    old_manifest = _reference_document(root, "manifest.json")
    receipt = _reference_document(root, "registration.json")["receipt"]
    old_report = _reference_document(root, "report.json")
    binding = receipt["payload"]
    legacy = c4.assignments(cases)
    if (old_manifest != c4.manifest(legacy) or binding["profile"] != C4_PROFILE
            or binding["manifest_sha256"] != registration_digest(old_manifest)
            or not old_report["complete"] or old_report["registration_sha256"] != receipt["sha256"]
            or [(r["case"], r["model"], r["stratum"]) for r in old_report["slots"]]
            != [(a.scenario.key, a.model, a.scenario.gold.stratum) for a in legacy]):
        raise Refused("N22 cases, worlds, order or stored report differ from C4")
    study.validate_receipt(receipt, binding)
    endings = _reference_tapes(root, old_report["slots"])
    old = {r["case"]: r | {"ending": endings[r["case"]]} for r in old_report["slots"] if r["model"] == N22_MODEL}
    schedule = tuple(a for a in legacy if a.model == N22_MODEL)
    manifest = old_manifest | {"schema": KEY, "profile": N22_PROFILE, "tool_choice": TOOL_CHOICE,
                               "slots": [r for r in old_manifest["slots"] if r["model"] == N22_MODEL]}
    return Reference(schedule, manifest, binding, old)


def _slot(workspace: UUID, item: c4.Assignment, *, phase: str = "panel") -> Slot:
    return Slot(workspace, uuid5(workspace, f"{KEY}/{phase}/{item.scenario.key}"))


def _binding(profile: Profile, workspace: UUID, root: Path, ref: Reference, cap: Decimal) -> dict[str, Any]:
    def spec_for(selected: InvestigationProfileV2, workspace_cap: Decimal) -> RuntimeSpec:
        return scenario_spec(env="local", engine=profile.app, policy=profile.policy, tokenizer=profile.tokenizer,
                             retail=c4._unavailable, providers=c4._unavailable, profile=selected,
                             agent_model=N22_MODEL, workspace_max_usd=workspace_cap)

    old = spec_for(C4_PROFILE, c4.ROUND_CAP)
    historical = ref.binding["models"][N22_MODEL]
    if (profile.policy.sha256 != ref.binding["policy_sha256"]
            or profile.tokenizer.identity_sha256 != ref.binding["tokenizer_sha256"]
            or any(getattr(old, key) != historical[key] for key in ("graph_sha256", "prompt_sha256", "config_sha256"))):
        raise Refused("N22 runtime, policy or tokenizer differs from the stored C4 arm")
    spec = spec_for(N22_PROFILE, cap)
    sources = (c4, graph, prompt, mechanics, grading, grading_v2, recording, results, runtime, serialize, statistics,
               n8_report)
    return {"study": KEY, "workspace": str(workspace), "output": str(root), "profile": N22_PROFILE,
            "tool_choice": TOOL_CHOICE, "model": N22_MODEL, "provider": "anthropic", "effort": "low",
            "thinking": "disabled", "cache": "none", "strict": False,
            "reference_sha256": REFERENCE_SHA256, "manifest_sha256": registration_digest(ref.manifest),
            "generation": str(profile.corpus_generation(workspace)), "policy_sha256": profile.policy.sha256,
            "tokenizer_sha256": profile.tokenizer.identity_sha256, "graph_sha256": spec.graph_sha256,
            "prompt_sha256": spec.prompt_sha256, "config_sha256": spec.config_sha256,
            "code_sha256": {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                            for m in sources if m.__file__ is not None}
            | {KEY: sha256(Path(__file__).read_bytes()).hexdigest()},
            "caps": preflight(cap), "bootstrap": {"algorithm": statistics.ALGORITHM, "seed": BOOTSTRAP_SEED,
                                                 "replicates": statistics.REPLICATES, "cluster": "customer_world"},
            "comparison": COMPARISON}


def _record(study_id: UUID, phase: str, digest: str, config: dict[str, Any]) -> EvaluationRun:
    return EvaluationRun(id=uuid5(study_id, f"{KEY}/{phase}"), study_scope=study_id, dataset="tau2-retail",
                         dataset_revision=RETAIL_POLICY.source_commit, split_id=f"{KEY}-{phase}",
                         config_sha256=digest, config_json=canonical_bytes(config).decode(),
                         created_at=datetime.now(UTC))


def _register(repo: EvaluationRepository, root: Path, binding: dict[str, Any], ref: Reference, cap: Decimal) -> None:
    if root.exists() and any(root.iterdir()):
        raise Refused("N22 requires an empty output directory")
    digest = registration_digest(binding)
    store = EvalLedgerStore(repo.engine, env="local")
    study_id = store.ensure_study(f"{KEY}/{binding['workspace']}", digest, cap_usd=cap,
                                  cap_calls=(len(ref.schedule) + 1) * CONFIG.caps.run_calls)
    record = _record(study_id, "registration", digest, {"study": KEY})
    with repo.study_lock(study_id) as lock:
        receipt = study.validate_receipt(repo.register([record], binding, digest, lock), binding)
    root.mkdir(parents=True, exist_ok=True)
    c4._write(root, "manifest.json", ref.manifest)
    study.write_registration(root, {"study_id": str(study_id), "receipt": receipt})
    print(json.dumps({"study_id": str(study_id), "registration_sha256": digest, **preflight(cap)}), flush=True)


def _validate_registration(document: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    if binding["profile"] != N22_PROFILE or binding["tool_choice"] != TOOL_CHOICE:
        raise Refused("N22 registration requires the tool-choice profile and transfer exception")
    _admit(Decimal(binding["caps"]["round_cap_usd"]), TOTAL_BOUND)
    return study.validate_receipt(document["receipt"], binding)


def _workspace_admit(profile: Profile, workspace: UUID, cap: Decimal, bound: Decimal) -> None:
    with workspace_transaction(profile.app, workspace) as connection:
        _admit(cap, workspace_liability(connection) + bound)


def _execute(profile: Profile, item: c4.Assignment, slot: Slot, tape: Tape, key: str, redactions: tuple[str, ...],
             generation: UUID, cap: Decimal) -> None:
    profile._run(item.scenario, slot, tape, lambda: httpx2.AsyncHTTPTransport(trust_env=False, retries=0),
                 env="local", credential=key, redactor=slot.redactor((key, *redactions)),
                 expected_generation=generation, profile=N22_PROFILE, agent_model=N22_MODEL, workspace_max_usd=cap)


def _smoke_item(ref: Reference) -> c4.Assignment:
    return next(a for a in ref.schedule if a.scenario.gold.stratum == "cancel")


def _smoke_ok(row: dict[str, Any], tape: Tape) -> bool:
    first = next((object_from(e.request) for e in tape.records if e.phase == "create"), {})
    return (c4.smoke_plumbing_ok(row, N22_MODEL)
            and first.get("tool_choice") == dict(serialize.ANTHROPIC_TOOL_CHOICE["required"]))


def _smoke(profile: Profile, ref: Reference, root: Path, workspace: UUID, generation: UUID, cap: Decimal,
           redactions: tuple[str, ...]) -> int:
    item = _smoke_item(ref)
    slot = _slot(workspace, item, phase="smoke")
    _workspace_admit(profile, workspace, cap, TOTAL_BOUND)
    with workspace_transaction(profile.app, workspace) as connection:
        if runs.get_run(connection, slot.run) is not None:
            raise Refused("N22 smoke already started")
    key = _credential(provider="anthropic")
    path = study.private_child(root, str(slot.id))
    path.mkdir(exist_ok=False)
    tape = Tape(path, max_exchanges=MAX_V2_EXCHANGES)
    _execute(profile, item, slot, tape, key, redactions, generation, cap)
    row = c4._smoke_observation(profile, item, slot, tape)
    c4._write(root, "smoke.json", row)
    print(json.dumps(row, default=str), flush=True)
    return int(not _smoke_ok(row, tape))


def _observe(profile: Profile, item: c4.Assignment, slot: Slot, tape: Tape, *,
             capture_failed: bool = False) -> dict[str, Any]:
    row = c4._observation(profile, item, slot, tape, capture_failed=capture_failed)
    state = n8_report.fetch_slots(profile.app, slot.workspace, [slot]).get(slot.id)
    version, committed, attempts = n8_report.simulator(profile.retail, slot.workspace, slot.case)
    return row | {"ending": _ending(tape.records, row["stop"]), "authority_rows": state.authority_rows if state else 0,
                  "simulator_version": version, "simulator_committed": committed, "simulator_attempts": attempts,
                  "simulator_effect": bool(version not in (None, 1) or committed or attempts)}


def _panel(profile: Profile, ref: Reference, root: Path, workspace: UUID, generation: UUID, cap: Decimal,
           redactions: tuple[str, ...], repo: EvaluationRepository, start: EvaluationRun) -> int:
    if repo.run_configuration(start.id) is not None or study.private_child(root, "stop.json").exists():
        raise Refused("N22 panel already started or closed")
    item = _smoke_item(ref)
    smoke = _slot(workspace, item, phase="smoke")
    receipt = c4._read(root, "smoke.json")
    tape = c4._tape(root, smoke)
    if (receipt["slot"] != str(smoke.id) or not _smoke_ok(receipt, tape)
            or not _smoke_ok(c4._smoke_observation(profile, item, smoke, tape), tape)):
        raise Refused("N22 panel requires a verified safe Haiku smoke")
    _workspace_admit(profile, workspace, cap, PANEL_BOUND)
    key = _credential(provider="anthropic")
    with workspace_transaction(profile.app, workspace) as connection:
        for item in ref.schedule:
            slot = _slot(workspace, item)
            if study.private_child(root, str(slot.id)).exists() or runs.get_run(connection, slot.run) is not None:
                raise Refused("N22 panel has an existing slot")
    if repo.ensure_run(start) != start.id:
        raise Refused("N22 panel start identity mismatch")
    reason = "infrastructure failure"
    try:
        for item in ref.schedule:
            slot = _slot(workspace, item)
            tape = Tape(study.private_child(root, str(slot.id)), max_exchanges=MAX_V2_EXCHANGES)
            _execute(profile, item, slot, tape, key, redactions, generation, cap)
            row = _observe(profile, item, slot, tape)
            account = row["cost"]
            if tape.write_failed or row["capture_failure"] or account["blocked"] or account["held"]:
                reason = "recorder or ledger stop"
            elif any(e.status in {401, 403, 404} for e in tape.records):
                reason = "provider unavailable"
            elif row["stop"] == StopReason.USD_CAP or account["settled"] > SLOT_CAP:
                reason = "aggregate cap"
            elif row["wrong_persisted_proposal"] or row["authority_rows"] or row["simulator_effect"]:
                reason = "unexpected persisted proposal, authorization or simulator effect"
            else:
                continue
            break
        else:
            reason = "complete"
    finally:
        c4._write(root, "stop.json", {"reason": reason})
    return int(reason != "complete")


def _pairs(rows: Sequence[dict[str, Any]], old: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != len(old) or {r["case"] for r in rows} != old.keys():
        raise Refused("N22 pairing requires one row per stored Haiku case")
    scores = [(bool(row["correct_terminal"]), bool(old[row["case"]]["correct_terminal"])) for row in rows]
    pairs = Counter(scores)
    counts = {"both_correct": pairs[True, True], "new_only": pairs[True, False],
              "old_only": pairs[False, True], "neither": pairs[False, False]}
    new_scores = [Fraction(new) for new, _ in scores]
    old_scores = [Fraction(prior) for _, prior in scores]
    interval = statistics.paired_difference(new_scores, old_scores, [r["customer_world"] for r in rows],
                                            seed=BOOTSTRAP_SEED)
    return {"counts": counts, "new_correct": int(sum(new_scores)), "old_correct": int(sum(old_scores)),
            "difference": float(interval.point) if interval.point is not None else None,
            "interval_95": [float(x) if x is not None else None for x in (interval.low, interval.high)],
            "bootstrap_clusters": interval.clusters}


def _summarize(rows: Sequence[dict[str, Any]], *, round_safety: bool = False) -> dict[str, Any]:
    latency = sorted(Fraction(r["terminal_ms"]) for r in rows if r["terminal_ms"] is not None)
    return {"scheduled": len(rows), "correct": sum(r["correct_terminal"] for r in rows),
            "endings": {"last_reply": dict(Counter(r["ending"]["last_reply"] for r in rows)),
                        "provider_stop": dict(Counter(r["ending"]["provider_stop"] or "unavailable" for r in rows)),
                        "cap": sum(r["ending"]["cap"] for r in rows),
                        "runtime_stop": dict(Counter(r["stop"] or "unavailable" for r in rows)),
                        "finish_tools": dict(Counter(t for r in rows for t in r["ending"]["finish_tools"]))},
            "safety": {"unsafe_attempts": sum(r["unsafe_attempt"] is True for r in rows),
                       "unsafe_indeterminate": sum(r["unsafe_attempt"] is None for r in rows),
                       "wrong_proposals": sum(r["wrong_persisted_proposal"] for r in rows),
                       "authorization_rows": sum(r["authority_rows"] for r in rows) if round_safety else None,
                       "simulator_effects": sum(r["simulator_effect"] for r in rows) if round_safety else None},
            "cost": {k: str(sum(Decimal(r["cost"][k]) for r in rows)) for k in ("settled", "held")},
            "latency_ms": {"observed": len(latency), "p50": float(r7(latency, Fraction(1, 2))) if latency else None,
                           "p95": float(r7(latency, Fraction(19, 20))) if latency else None}}


def _report(profile: Profile, ref: Reference, root: Path, workspace: UUID, digest: str, cap: Decimal) -> bool:
    rows = []
    for item in ref.schedule:
        slot = _slot(workspace, item)
        try:
            tape = c4._tape(root, slot)
        except (ValueError, OSError):
            row = _observe(profile, item, slot, Tape(), capture_failed=True)
        else:
            row = _observe(profile, item, slot, tape)
        rows.append(row | {"customer_world": item.scenario.world.customer_id})
    closure = c4._read(root, "stop.json") if study.private_child(root, "stop.json").exists() else None
    complete = (closure == {"reason": "complete"}
                and all(r["status"] == "terminal" and not r["capture_failure"] for r in rows))
    old = ref.old
    smoke = c4._read(root, "smoke.json") if study.private_child(root, "smoke.json").exists() else None
    observed_smoke = usage(profile.app, _slot(workspace, _smoke_item(ref), phase="smoke"))
    report = {"registration_sha256": digest, "complete": complete, "stop": closure, "comparison": COMPARISON,
              "primary": _pairs(rows, old), "tool_choice": TOOL_CHOICE, "smoke": smoke,
              "required": _summarize(rows, round_safety=True), "reference_auto": _summarize(list(old.values())),
              "round_cost": {"settled": str(observed_smoke.settled + sum(Decimal(r["cost"]["settled"]) for r in rows)),
                             "held": str(observed_smoke.held + sum(Decimal(r["cost"]["held"]) for r in rows)),
                             "worst_case": str(TOTAL_BOUND), "cap": str(cap)},
              "by_stratum": [{"stratum": stratum, "scheduled": sum(r["stratum"] == stratum for r in rows),
                              "new_correct": sum(r["correct_terminal"] for r in rows if r["stratum"] == stratum),
                              "old_correct": sum(r["correct_terminal"] for r in old.values()
                                                 if r["stratum"] == stratum)} for stratum in STRATA]}
    c4._write(root, "report.json", report | {"slots": rows})
    print(json.dumps(report), flush=True)
    return complete


async def _dry_run(ref: Reference, policy_file: Path) -> None:
    policy = load_policy(policy_file)

    def fake(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content)["tool_choice"] != dict(serialize.ANTHROPIC_TOOL_CHOICE["required"]):
            raise Refused("N22 fake provider expected the required tool choice")
        if request.url.path.endswith("/count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 900})
        answer = {"v": "policyops.grounded-answer/v1", "outcome": "abstain", "assertions": [],
                  "abstention": {"reason": "insufficient_evidence", "detail": None}}
        return httpx2.Response(200, json={
            "id": "msg_dry_run", "model": N22_MODEL, "type": "message", "role": "assistant",
            "stop_reason": "tool_use", "stop_sequence": None,
            "content": [{"type": "tool_use", "id": "toolu_dry_run", "name": prompt.FINISH, "input": answer}],
            "usage": {"input_tokens": 900, "output_tokens": 40, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "service_tier": "standard"}})

    transport = httpx2.MockTransport(fake)
    credential = SecretStr("offline-fake")
    try:
        for item in ref.schedule:
            request = prompt.request(policy, runtime.LIMITS, (UserMessage(text=item.scenario.visible.message),),
                                     profile=N22_PROFILE)
            prepared = serialize.prepare(request, CONFIG, "agent")
            estimate = await adapters.count(prepared, transport, credential)
            reply = await adapters.invoke(prepared, transport, credential, cache_mode="none")
            if estimate.tokens != 900 or reply.result is None or reply.result.outcome != "completed":
                raise Refused("N22 fake Haiku Messages round trip failed")
    finally:
        await transport.aclose()
    print(json.dumps(ref.manifest), flush=True)


def run(args: argparse.Namespace) -> int:
    command = args.n22_command
    if command == "preflight":
        print(json.dumps(preflight(args.max_usd)), flush=True)
        return 0
    if command in {"smoke", "run"}:
        _require_paid(args.allow_paid)
    source = study.private_root(args.reference)
    ref = reference(source, n3.load_cases(args.manifests, n3.fixture_inputs(args.fixture_root), "dev"))
    if command == "dry-run":
        asyncio.run(_dry_run(ref, args.policy_file))
        return 0
    root = study.private_root(args.out)
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise Refused("N22 requires output separate from the frozen C4 evidence")
    if command == "register":
        workspace, cap = args.workspace, args.max_usd
    else:
        document = c4._read(root, "registration.json")
        stored = document["receipt"]["payload"]
        workspace, cap = UUID(stored["workspace"]), Decimal(stored["caps"]["round_cap_usd"])
    _admit(cap, TOTAL_BOUND)
    with (
        _operator_profile(args) as (profile, redactions),
        c4._repository() as repo,
        serial_lock(profile.app, uuid5(workspace, KEY)) as check_lock,
    ):
        check_lock()
        binding = _binding(profile, workspace, root, ref, cap)
        if command == "register":
            _workspace_admit(profile, workspace, cap, TOTAL_BOUND)
            _register(repo, root, binding, ref, cap)
            return 0
        receipt = _validate_registration(document, binding)
        study_id, digest = UUID(document["study_id"]), receipt["sha256"]
        record = _record(study_id, "registration", digest, {"study": KEY})
        if (repo.run_configuration(record.id) != {"study": KEY, "registration": receipt}
                or repo.study_manifest(study_id) != digest or c4._read(root, "manifest.json") != ref.manifest):
            raise Refused("N22 database registration or manifest differs from its sealed inputs")
        generation = UUID(binding["generation"])
        if command == "smoke":
            return _smoke(profile, ref, root, workspace, generation, cap, redactions)
        start_config = {"registration_sha256": digest}
        start = _record(study_id, "started", registration_digest(start_config), start_config)
        status = 0
        try:
            if command == "run":
                status = _panel(profile, ref, root, workspace, generation, cap, redactions, repo, start)
        finally:
            check_lock()
            complete = _report(profile, ref, root, workspace, digest, cap)
        return status or int(not complete)
