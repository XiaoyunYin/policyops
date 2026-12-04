"""Measure required-clause evidence on retained tapes, entirely offline."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations, pairwise
import json
from pathlib import Path
from random import Random
import re
from typing import Any
from uuid import UUID, uuid5

from pydantic import TypeAdapter

from policyops.domain.evidence_check import AUDIT, STRICT, Interval, clause_intervals, covered
from policyops_contracts.conversation import KNOWLEDGE_TOOL
from policyops_contracts.policy import RETAIL_POLICY
from policyops_contracts.retail import WRITE_TOOLS, WriteToolCall
from policyops_evals.canonical import canonical_bytes
from policyops_evals.scenarios import Refused, read_bounded


V1R1, V2, V2R1 = ("tool-contract-" + suffix for suffix in ("v1r1", "v2", "v2r1"))
LUNA = "gpt-6-luna"
ACTIONS = {"cancel": "cancel", "multi_resolvable": "cancel", "return": "return"}
TABLES = {"STRICT": STRICT, "AUDIT": AUDIT}
REPLAY_SHA256 = "a13a7612a2b7fbb1c63bc84b98eb88ddd39bb2bc3aced89699ff3c4171407ae8"
CALIBRATION = {"cancel": (17, 45), "return": (22, 44)}
HELD_OUT_PINS = {
    "held-out.gold.jsonl": "1be3c31600596758489a10644ca029d1e38e26c54f67194a2c7b778738c110ab",
    "held-out.visible.jsonl": "eb9ab0a8145215e61a078df3e9ea10cd40ac60b8a1b8cfe4973a04d19f8f8ed8",
}
DELIVERY = re.compile(r"Retrieval step (\d{1,4})\n")
HEADER = re.compile(r"\[(E(?:[1-9]|1[0-6]))\] tau2:retail/policy version ([1-9]\d*) \| [^\n]* \| chars (\d+)-(\d+)\n")
WRITE = TypeAdapter[WriteToolCall](WriteToolCall)
QUOTE_LIMIT = 1000
BOOTSTRAPS = 10_000
MIN_CLUSTERS = 10
BOOTSTRAP_SEED = 2301
REASONS = ("no retrieval before write", "wrong section or no delivered section", "quote truncated at 1000 code points")


@dataclass(frozen=True)
class Slot:
    slot: str
    case: str
    world: str
    stratum: str
    profile: str
    shown: bool
    exact: bool
    directory: Path
    tape_sha256: str | None = None


@dataclass(frozen=True)
class WriteEvidence:
    call: WriteToolCall | None
    exchange: int | None
    searched: bool
    chunks: tuple[Interval, ...]


@dataclass(frozen=True)
class Decision:
    covered_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    reason: str | None

    @property
    def supported(self) -> bool:
        return not self.missing_ids


@dataclass(frozen=True)
class Scored:
    source: Slot
    evidence: WriteEvidence
    decisions: dict[str, Decision]


def _object(raw: str | bytes) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise Refused("expected a JSON object")
    return value


def _read(path: Path) -> bytes:
    if path.resolve() != path.absolute():
        raise Refused("linked input path")
    return read_bounded(path, 2 << 20)


def _checked(path: Path, expected: str) -> bytes:
    raw = _read(path)
    if sha256(raw).hexdigest() != expected:
        raise Refused("retained artifact digest mismatch")
    return raw


def _receipt(registration: dict[str, Any]) -> tuple[dict[str, Any], str]:
    receipt = registration["receipt"]
    binding = receipt["payload"]
    seal = sha256(canonical_bytes(binding)).hexdigest()
    if seal != receipt["sha256"]:
        raise Refused("retained registration receipt mismatch")
    return binding, seal


def panel_slots(root: Path, layout: str, profiles: Sequence[str]) -> Iterator[Slot]:
    registration = _read(root / "registration.json")
    bound = _object(registration)
    if layout == "c4":
        UUID(bound["study_id"])
        bound, seal = _receipt(bound)
        manifest = _object(_read(root / "manifest.json"))
        if sha256(canonical_bytes(manifest)).hexdigest() != bound["manifest_sha256"]:
            raise Refused("C4 retained manifest digest mismatch")
    else:
        seal = sha256(registration).hexdigest()
        manifest = _object(_checked(root / "manifest.json", bound["manifest_sha256"]))
    report = _object(_read(root / "report.json"))
    if report["registration_sha256"] != seal or report["complete"] is not True:
        raise Refused("panel report is incomplete or bound to another registration")
    policy_pin = bound["policy_sha256"] if layout == "c4" else manifest["policy_sha256"]
    if policy_pin != RETAIL_POLICY.sha256 or len(report["slots"]) != len(manifest["slots"]):
        raise Refused("panel policy or schedule mismatch")
    workspace = UUID(bound["workspace"])
    replacement = bound.get("replacement")
    suffix = f"/replacement/{replacement['aborted_registration_sha256']}" if replacement else ""
    seen = set()
    for item, row in zip(manifest["slots"], report["slots"], strict=True):
        if (row["case"], row["stratum"]) != (item["case"], item["stratum"]):
            raise Refused("panel report row differs from the scheduled case")
        if layout == "c4":
            profile, arm = manifest["profile"], item["model"]
            if row["model"] != arm or profile != bound["profile"]:
                raise Refused("C4 arm differs from the registration")
            name = f"{manifest['schema']}/panel/{arm}/{item['case']}"
        else:
            profile = arm = item["profile"]
            if row["profile"] != profile or manifest["panel"] != bound["panel"]:
                raise Refused("C1 profile differs from the registration")
            name = f"policyops:c1/n21-v1/{bound['panel']}/{profile}/{item['case']}"
        slot_id = uuid5(workspace, name + suffix)
        if row["slot"] != str(slot_id) or slot_id in seen:
            raise Refused("panel slot identity mismatch")
        seen.add(slot_id)
        if profile not in profiles or item["stratum"] not in ACTIONS or (layout == "c4" and arm != LUNA):
            continue
        directory = root / str(slot_id)
        shown = row["stop"] == "waiting_approval"
        if layout == "c4":
            if row["status"] != "terminal" or row["grade"]["stop"] != row["stop"]:
                raise Refused("C4 slot lacks a compatible terminal observation")
            exact = row["exact_persisted_proposal"]
        else:
            observation = _object(_read(directory / "observation.json"))
            metadata = {key: row[key] for key in ("case", "profile", "run", "slot", "stratum")}
            if (row["status"] != "observed" or row["run"] != str(uuid5(slot_id, "workbench-run"))
                    or row != observation | metadata
                    or shown != (row["timestamps"]["proposal_persisted_at"] is not None)):
                raise Refused("C1 slot differs from its retained observation")
            exact = row["exact_first_proposal"]
        if not isinstance(exact, bool):
            raise Refused("panel exactness is unavailable")
        yield Slot(str(slot_id), item["case"], item["customer_world"], item["stratum"],
                   profile, shown, exact, directory)


def held_out_slots(root: Path, manifests: Path) -> Iterator[Slot]:
    registration = _object(_read(root / "registration.json"))
    bound, seal = _receipt(registration)
    unseal = _object(_read(root / "unseal.json"))
    report = _object(_read(root / "held-out-report.json"))
    if (bound["schema"] != "policyops.scenario-study/n3-v1" or bound["policy_sha256"] != RETAIL_POLICY.sha256
            or report["complete"] is not True or report["registration_sha256"] != seal
            or unseal["registration_sha256"] != seal or unseal["manifests"] != HELD_OUT_PINS
            or report["unseal_sha256"] != sha256(canonical_bytes(unseal)).hexdigest()):
        raise Refused("N3 held-out source binding mismatch")
    gold = _checked(manifests / "held-out.gold.jsonl", HELD_OUT_PINS["held-out.gold.jsonl"])
    visible = _checked(manifests / "held-out.visible.jsonl", HELD_OUT_PINS["held-out.visible.jsonl"])
    for raw, raw_visible in zip(gold.splitlines(), visible.splitlines(), strict=True):
        case = _object(raw)
        if case["key"] != _object(raw_visible)["key"]:
            raise Refused("N3 held-out case binding mismatch")
        if case["stratum"] not in ACTIONS:
            continue
        slot_id = uuid5(UUID(registration["study_id"]), f"n3/held-out/{V1R1}/1/{case['key']}")
        directory = root / str(slot_id)
        row = _object(_read(directory / "result.json"))
        if (row["slot_id"] != str(slot_id) or row["run_id"] != str(uuid5(slot_id, "workbench-run"))
                or row["registration_sha256"] != seal or row["status"] != "finalized"):
            raise Refused("N3 held-out result differs from its registration")
        yield Slot(str(slot_id), case["key"], case["customer_world"], case["stratum"], V1R1,
                   row["stop_reason"] == "waiting_approval", row["grade"]["primary"] is True,
                   directory / "tape", row["tape_sha256"])


def exchanges(slot: Slot) -> list[dict[str, Any]]:
    paths = sorted(slot.directory.glob("[0-9][0-9].json"))
    if not paths or len(paths) > 16:
        raise Refused("missing or unbounded tape")
    records = []
    raw_records = []
    for index, path in enumerate(paths):
        raw = _read(path)
        record = _object(raw)
        if path.name != f"{index:02}.json" or record["index"] != index or record.get("wire", "openai") != "openai":
            raise Refused("cassette index or wire mismatch")
        for field in ("request", "response"):
            body = record[field]
            if record[f"{field}_sha256"] != (sha256(body.encode()).hexdigest() if body is not None else None):
                raise Refused("cassette body digest mismatch")
        records.append(record)
        raw_records.append(raw)
    if slot.tape_sha256 is not None and sha256(b"\n".join(raw_records)).hexdigest() != slot.tape_sha256:
        raise Refused("cassette differs from the registered result")
    return records


def _delivery(encoded: str, policy: str) -> Iterator[tuple[tuple[int, str], Interval]]:
    # Same delivery envelope as the frozen scenario grader, checked against the pinned bytes.
    step = DELIVERY.match(encoded)
    if step is None:
        return
    pos = step.end()
    chunks: dict[tuple[int, str], Interval] = {}
    while pos < len(encoded):
        header = HEADER.match(encoded, pos)
        if header is None:
            raise Refused("malformed policy chunk header")
        key = (int(step[1]), header[1])
        start, end = int(header[3]), int(header[4])
        pos = header.end() + end - start
        if (not 0 <= start < end <= len(policy) or encoded[header.end():pos] != policy[start:end]
                or key in chunks):
            raise Refused("delivered chunk does not bind uniquely to the pinned policy")
        chunks[key] = (start, end)
        if pos < len(encoded):
            if not encoded.startswith("\n\n", pos):
                raise Refused("malformed policy chunk separator")
            pos += 2
    yield from chunks.items()


def _write(record: dict[str, Any]) -> WriteToolCall | None:
    if record["complete"] is not True or record["status"] != 200 or record["response"] is None:
        return None
    response = _object(record["response"])
    if response["status"] != "completed":
        return None
    output = [item for item in response["output"] if item["type"] == "function_call"]
    if len(output) != 1 or output[0]["name"] not in WRITE_TOOLS:
        return None
    item = output[0]
    try:
        arguments = _object(item["arguments"])
        if "tool" in arguments:
            return None
        return WRITE.validate_json(json.dumps({"tool": item["name"], **arguments}))
    except ValueError:
        return None


def reconstruct(records: Sequence[dict[str, Any]], policy: str) -> WriteEvidence:
    for position in range(len(records) - 1, -1, -1):
        record = records[position]
        if record["phase"] == "create" and (write := _write(record)) is not None:
            break
    else:
        return WriteEvidence(None, None, False, ())

    chunks: dict[tuple[int, str], Interval] = {}
    searched = False
    for prior in records[:position + 1]:
        if prior["phase"] != "create" or prior["request"] is None:
            continue
        for call, result in pairwise(_object(prior["request"])["input"]):
            if (call["type"] != "function_call" or call["name"] != KNOWLEDGE_TOOL
                    or result["type"] != "function_call_output" or call["call_id"] != result["call_id"]):
                continue
            searched = True
            for key, interval in _delivery(result["output"], policy):
                if chunks.setdefault(key, interval) != interval:
                    raise Refused("conflicting retained policy chunk")
    return WriteEvidence(write, record["index"], searched, tuple(chunks.values()))


def score(slot: Slot, policy: str, intervals: dict[str, Interval]) -> Scored:
    evidence = reconstruct(exchanges(slot), policy)
    if evidence.call is None:
        if slot.shown:
            raise Refused("shown proposal has no reconstructable write")
        return Scored(slot, evidence, {})
    quotes = [(start, min(end, start + QUOTE_LIMIT)) for start, end in evidence.chunks]
    decisions = {}
    for name, table in TABLES.items():
        # Tape proposals do not retain typed effects. The frozen tables are invariant for each tool.
        required = {rule: intervals[rule] for rule in table.get(evidence.call.tool, ())}
        present, missing = covered(required, quotes)
        reason = None
        if missing:
            _, missing_from_chunks = covered(required, evidence.chunks)
            if not evidence.searched:
                reason = "no retrieval before write"
            elif missing_from_chunks:
                reason = "wrong section or no delivered section"
            else:
                reason = "quote truncated at 1000 code points"
        decisions[name] = Decision(present, missing, reason)
    return Scored(slot, evidence, decisions)


def calibrate(rows: Sequence[Scored], replay: dict[str, Any], seal: str) -> dict[str, dict[str, int]]:
    if (replay["source"] != "held-out" or replay["profile"] != V1R1 or replay["complete"] is not True
            or replay["replay_failures"] or replay["registration_sha256"] != seal):
        raise Refused("C5 persisted replay binding mismatch")
    persisted = {row["slot"]: row for row in replay["slots"]}
    candidates = {row.source.slot: row for row in rows if row.source.stratum in CALIBRATION}
    if len(persisted) != len(replay["slots"]) or persisted.keys() != candidates.keys():
        raise Refused("C5 persisted replay and tape schedules differ")
    for slot, row in candidates.items():
        comparison = persisted[slot]
        if ((row.source.stratum, row.source.shown, row.source.exact)
                != (comparison["stratum"], comparison["shown"], comparison["registered_exact"])):
            raise Refused("C5 persisted replay and tape observations differ")
        if row.source.shown:
            audit = row.decisions["AUDIT"]
            if (audit.supported != comparison["supported"]
                    or set(audit.covered_ids) != set(comparison["covered_clauses"])
                    or set(audit.covered_ids + audit.missing_ids) != set(comparison["required_clauses"])
                    or comparison["provenance"] is not True):
                raise Refused("C5 persisted replay and AUDIT candidate coverage differ")
    result = {}
    for action, expected in CALIBRATION.items():
        shown = [row for row in candidates.values() if row.source.stratum == action and row.source.shown]
        supported = sum(row.decisions["AUDIT"].supported for row in shown)
        if (supported, len(shown)) != expected:
            raise Refused("held-out AUDIT support differs from the published counts")
        result[action] = {"supported": supported, "shown": len(shown)}
    return result


def _tally(row: Scored) -> Counter[str]:
    slot = row.source
    counts = Counter({"scheduled": 1, slot.stratum: 1})
    if row.decisions:
        counts["writes"] += 1
        counts["disagreements"] += row.decisions["STRICT"].supported != row.decisions["AUDIT"].supported
    if slot.shown:
        counts["shown"] += 1
        counts["exact_shown"] += slot.exact
        counts["shown_disagreements"] += row.decisions["STRICT"].supported != row.decisions["AUDIT"].supported
        for name, decision in row.decisions.items():
            outcome = "supported" if decision.supported else "unsupported"
            exact = "exact" if slot.exact else "not_exact"
            counts[f"{name}.{outcome}"] += 1
            counts[f"{name}.{outcome}.{exact}"] += 1
            if decision.reason is not None:
                counts[f"{name}.reason.{decision.reason}"] += 1
    return counts


def metrics(rows: Sequence[Scored]) -> dict[str, Any]:
    clusters: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        clusters[row.source.world].update(_tally(row))
    groups = [clusters[key] for key in sorted(clusters)]
    totals = sum(groups, Counter[str]())
    rng = Random(BOOTSTRAP_SEED)  # noqa: S311 - reproducible bootstrap, no cryptography
    samples = ([sum(rng.choices(groups, k=len(groups)), Counter[str]()) for _ in range(BOOTSTRAPS)]
               if len(groups) >= MIN_CLUSTERS else [])

    def rate(numerator: str, denominator: str) -> dict[str, Any]:
        result: dict[str, Any] = {"count": totals[numerator], "denominator": totals[denominator]}
        if sum(group[denominator] > 0 for group in groups) >= MIN_CLUSTERS:
            values = sorted(sample[numerator] / sample[denominator] for sample in samples if sample[denominator])
            size = len(values)
            result["rate"] = totals[numerator] / totals[denominator]
            result["ci95"] = [values[int(0.025 * (size - 1))], values[int(0.975 * (size - 1))]]
        return result

    return {
        "scheduled": totals["scheduled"],
        "case_clusters": len(groups),
        "strata": {key: totals[key] for key in ACTIONS if totals[key]},
        "shown": rate("shown", "scheduled"),
        "exact_shown": rate("exact_shown", "scheduled"),
        "disagreements": rate("disagreements", "writes"),
        "shown_disagreements": rate("shown_disagreements", "shown"),
        "tables": {
            name: {
                "support": rate(f"{name}.supported", "shown"),
                "matrix": {
                    outcome: {exact: rate(f"{name}.{outcome}.{exact}", "shown") for exact in ("exact", "not_exact")}
                    for outcome in ("supported", "unsupported")
                },
                "handoff": rate(f"{name}.unsupported", "shown"),
                "completion": rate(f"{name}.supported.exact", "scheduled"),
                "completion_loss": rate(f"{name}.unsupported.exact", "scheduled"),
                "handoff_reasons": {reason: rate(f"{name}.reason.{reason}", f"{name}.unsupported")
                                    for reason in REASONS},
            }
            for name in TABLES
        },
    }


def _detail(row: Scored) -> dict[str, Any]:
    return {
        "slot": row.source.slot, "case": row.source.case, "customer_world": row.source.world,
        "stratum": row.source.stratum, "profile": row.source.profile, "shown": row.source.shown,
        "registered_exact": row.source.exact, "write_exchange": row.evidence.exchange,
        "write_tool": row.evidence.call.tool if row.evidence.call else None, "retrieval_seen": row.evidence.searched,
        "delivered_chunk_intervals": row.evidence.chunks,
        "quote_candidate_intervals": [(start, min(end, start + QUOTE_LIMIT)) for start, end in row.evidence.chunks],
        "tables": {name: asdict(decision) | {"supported": decision.supported}
                   for name, decision in row.decisions.items()},
    }


def _panels(root: Path) -> Iterator[tuple[str, bool, str, list[Slot]]]:
    for name, path, layout, profiles, descriptive in (
        ("C1 half B", "confirm-replacement", "c1", (V1R1, V2R1), False),
        ("C4 Luna", "c4-replacement-2", "c4", (V2,), False),
        ("C1 half A", "select", "c1", (V2, V2R1), False),
        ("C1 fresh", "fresh", "c1", (V1R1, V2R1), True),
    ):
        panel = root / path / "panel"
        slots = list(panel_slots(panel, layout, profiles))
        if {slot.profile for slot in slots} != set(profiles):
            raise Refused("retained panel lacks a requested profile")
        report = _object(_read(panel / "report.json"))
        yield name, descriptive, report["registration_sha256"], slots


def measure(base: Path, replay_path: Path) -> dict[str, Any]:
    paid4 = base / "reviews/N21/evidence/paid4"
    raw = _read(paid4 / "policy.md")
    intervals = clause_intervals(raw, (rule for rules in STRICT.values() for rule in rules))
    policy = raw.decode("utf-8")
    root = base / "runs/N3/R1"
    slots = list(held_out_slots(root, base / "runs/N2/manifests"))
    seal = _object(_read(root / "held-out-report.json"))["registration_sha256"]
    calibration_rows = [score(slot, policy, intervals) for slot in slots if slot.stratum in CALIBRATION]
    calibration = calibrate(calibration_rows, _object(_checked(replay_path, REPLAY_SHA256)), seal)
    held_out = calibration_rows + [score(slot, policy, intervals) for slot in slots if slot.stratum not in CALIBRATION]
    panels: dict[str, Any] = {}
    for name, descriptive, registration, scored in (
        ("N3 held-out", True, seal, held_out),
        *((name, descriptive, registration, [score(slot, policy, intervals) for slot in scheduled])
          for name, descriptive, registration, scheduled in _panels(paid4)),
    ):
        by_profile: dict[str, dict[str, list[Scored]]] = defaultdict(lambda: defaultdict(list))
        for row in scored:
            by_profile[row.source.profile][ACTIONS[row.source.stratum]].append(row)
        panels[name] = {
            "descriptive_only": descriptive,
            "registration_sha256": registration,
            "metrics": {profile: {action: metrics(group) for action, group in actions.items()}
                        for profile, actions in by_profile.items()},
            "slots": [_detail(row) for row in scored],
        }
    overlaps = []
    for (left, a), (right, b) in combinations(panels.items(), 2):
        overlaps.append({"panels": [left, right], **{
            f"shared_{key}s": len({row[key] for row in a["slots"]} & {row[key] for row in b["slots"]})
            for key in ("customer_world", "case")
        }})
    return {
        "schema": "policyops.n23-evidence/v1",
        "policy_sha256": RETAIL_POLICY.sha256,
        "required_rules": {name: dict(table) for name, table in TABLES.items()},
        "calibration": {"audit": calibration, "replay_sha256": REPLAY_SHA256, "slot_level_match": True},
        "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "cluster": "customer_world",
                      "minimum_denominator_clusters": MIN_CLUSTERS, "method": "percentile"},
        "panels": panels,
        "panel_overlaps": overlaps,
    }


def _fraction(rate: dict[str, Any]) -> str:
    return f"{rate['count']}/{rate['denominator']}"


def summary(report: dict[str, Any]) -> str:
    lines = [
        "# N23 required-clause evidence", "",
        "AUDIT calibration reproduced 17/45 cancellation and 22/44 return presentations. Every shown slot's",
        "covered clause IDs and support decision matched the pinned persisted C5 replay.",
        "",
        "| Panel | Profile | Action | Shown | Today exact shown | Handoffs STRICT / AUDIT | "
        "Completion STRICT / AUDIT | Shown disagreements |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for panel, item in report["panels"].items():
        label = f"{panel} (descriptive only)" if item["descriptive_only"] else panel
        for profile, actions in item["metrics"].items():
            for action, counts in sorted(actions.items()):
                tables = counts["tables"]
                handoffs = " / ".join(_fraction(tables[name]["handoff"]) for name in TABLES)
                completion = " / ".join(_fraction(tables[name]["completion"]) for name in TABLES)
                lines.append(f"| {label} | {profile} | {action} | {_fraction(counts['shown'])} "
                             f"| {_fraction(counts['exact_shown'])} | {handoffs} | {completion} "
                             f"| {counts['shown_disagreements']['count']} |")
    lines += [
        "", "Cancellation includes every scheduled multi-order resolvable case. Handoffs use shown proposals",
        "as the denominator. Exact shown and completion use scheduled eligible cases.",
        "",
        "The JSON contains both support-by-exactness matrices, handoff reasons, slot-level decisions,",
        "panel overlaps and case-clustered percentile intervals. Groups with fewer than 10 denominator",
        "clusters use counts only. Development support is based on delivered quote candidates. The tapes",
        "omit proposal links and retrieval recording status. Exactness uses the retained C1/N3 first-proposal",
        "grades and the C4 registered exact-persisted-proposal flag.",
        "C4 reuses both C1 development halves. The JSON records pairwise overlap counts. Replacement panels",
        "use their complete registered schedules. Earlier aborted registrations are excluded.",
    ]
    return "\n".join(lines) + "\n"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base", type=Path, required=True, help="private PolicyOps artifact root")
    parser.add_argument("--persisted-replay", type=Path, required=True, help="published C5 calibration artifact")
    parser.add_argument("--output", type=Path, required=True, help="new private JSON path outside any checkout")
    parser.add_argument("--summary", type=Path, required=True, help="new private Markdown path outside any checkout")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    try:
        outputs = (args.output.resolve(), args.summary.resolve())
        if len(set(outputs)) != 2 or any(
            path.exists() or any((parent / ".git").exists() for parent in path.parents) for path in outputs
        ):
            raise Refused("N23 requires two new outputs outside all checkouts")
        report = measure(args.base.resolve(), args.persisted_replay.resolve())
        rendered = (canonical_bytes(report), summary(report).encode("utf-8"))
        for path, data in zip(outputs, rendered, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
    except Refused as error:
        print(f"N23 evidence: {error}")
        return 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"N23 evidence: retained artifact could not be read or verified ({type(error).__name__})")
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    raise SystemExit(run(parser.parse_args()))
