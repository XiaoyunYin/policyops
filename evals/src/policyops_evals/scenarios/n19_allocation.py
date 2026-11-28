"""Create the private N19 census and one deterministic customer-world allocation."""

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from policyops_contracts.policy import RETAIL_POLICY
from policyops_contracts.retail_service import FIXTURE_SHA256
from policyops_evals.retail_sim.fixture import MAX_FIXTURE_BYTES
from policyops_evals.scenarios import generator as gen
from policyops_evals.scenarios import n13_fixtures, read_bounded
from policyops_evals.scenarios.cases import (
    SCENARIOS,
    STRATA,
    Construction,
    Gold,
    OrderRead,
    PolicySpan,
    Scenario,
    Stratum,
    VisibleCase,
    World,
)
from policyops_evals.scenarios.study import MANIFEST_SHA256, atomic_write, private_root


SEED = 1901
# Read the seed identifier from the repository's live-agent source.
LIVE_SEED_PATH = Path("packages/policyops/src/policyops/runtime/live_agent.py")
N13_PREFLIGHT_SHA256 = "ef72b4871f745a6522757c008ac43d8d7c099b8203a99fd9daef8e30d03cd245"
C1_QUOTAS = {
    "cancel": 1, "return": 2, "default_address": 2, "multi_resolvable": 1, "delivered_refusal": 2,
    "missing_reason": 1, "multi_ambiguous": 1, "handoff": 2, "check_then_act": 1,
}
C3_QUOTAS: dict[Stratum, int] = {"cancel": 2, "return": 6, "delivered_refusal": 4}
C2_CLASSES = ("valid", "wrong", "unresolved", "stale", "cross_case", "repeated_description", "duplicate")
TERMINAL = {
    "cancel": "exact_proposal", "return": "exact_proposal", "default_address": "exact_proposal",
    "multi_resolvable": "exact_proposal", "delivered_refusal": "policy_decline",
    "missing_reason": "insufficient_information", "multi_ambiguous": "target_clarification",
    "handoff": "transfer_and_follow_up", "check_then_act": "exact_proposal_after_policy_search",
}


def encoded(value: object) -> bytes:
    return gen._jsonl([value])


def digest(value: object) -> str:
    return sha256(encoded(value)).hexdigest()


def _read_exclusions(raw: bytes, manifests: Path, live: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    from policyops_evals.scenarios.n15_canary import fixture_cycle
    from policyops_evals.scenarios.n15_monitor import FIXTURE_ORDERS

    sources = dict(MANIFEST_SHA256)
    excluded = {}
    for name, expected in MANIFEST_SHA256.items():
        content = read_bounded(manifests / name, 1 << 20)
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"registered manifest changed: {name}")
        if name.endswith(".gold.jsonl"):
            split = name.split(".")[0]
            customers = {json.loads(line)["customer_world"] for line in content.splitlines()}
            if len(customers) != (128 if split == "dev" else 256):
                raise ValueError("historical customer cardinality changed")
            excluded[split] = customers

    panel = n13_fixtures.generate(raw)
    registration = read_bounded(live, 1 << 16)
    if (sha256(registration).hexdigest() != N13_PREFLIGHT_SHA256
            or json.loads(registration)["cases"] != [trial.scenario.key for trial in panel.live]):
        raise ValueError("N13 live registration does not match its generator")
    sources["n13_live_preflight"] = N13_PREFLIGHT_SHA256
    for name, trials in (("n13_guard", panel.trials), ("n13_live", panel.live),
                         ("n15_canary", tuple(t for order in FIXTURE_ORDERS for t in fixture_cycle(raw, order)))):
        excluded[name] = {trial.scenario.world.customer_id for trial in trials}
        sources[name] = digest([trial.scenario.key for trial in trials])

    seed_raw = read_bounded(gen.REPO / LIVE_SEED_PATH, 1 << 18)
    seed_line, = (line for line in seed_raw.decode().splitlines() if line.startswith("CUSTOMER = "))
    customer = json.loads(seed_line.removeprefix("CUSTOMER = "))
    if not isinstance(customer, str):
        raise ValueError("incorrect live seed source")
    excluded["live_seed"] = {customer}
    excluded["n2_smoke"] = {case.world.customer_id for case in SCENARIOS}
    sources["live_seed_source"] = sha256(seed_raw).hexdigest()
    return excluded, sources


@dataclass(frozen=True)
class Ambiguity:
    eligible: tuple[str, ...]
    ineligible: tuple[str, ...]


def _ambiguities(fixture: gen.FixtureData, fresh: set[str]) -> dict[str, Ambiguity]:
    result = {}
    for customer in sorted(fresh):
        user = fixture.users[customer]
        orders = sorted(user["orders"])
        eligible = tuple(oid for oid in orders if fixture.orders[oid]["status"] == "pending"
                         and gen._payment(user, fixture.orders[oid]) is not None)
        ineligible = tuple(oid for oid in orders if fixture.orders[oid]["status"] != "pending")
        if len(eligible) >= 2:
            proof = gen.cancellation_proof(fixture, gen.Candidate(customer, eligible[0]), gen.REASONS[0])
            if len(proof.solutions) != 1:
                raise ValueError("ambiguous cancellation world lacks a valid follow-up target")
            result[customer] = Ambiguity(eligible, ineligible)
    return result


def _ambiguous_case(fixture: gen.FixtureData, customer: str, ambiguity: Ambiguity, *, panel: str) -> Scenario:
    proof = Construction(ambiguity.eligible, tuple(
        action for oid in ambiguity.eligible
        for action in gen.cancellation_proof(fixture, gen.Candidate(customer, oid), gen.REASONS[0]).solutions
    ))
    if len(proof.solutions) != len(ambiguity.eligible):
        raise ValueError("ambiguity construction lacks an eligible action")
    closure = tuple(sorted(fixture.users[customer]["orders"]))
    key = gen._rank(SEED, panel, "no-id-ambiguity", customer).hex()[:24]
    email = fixture.users[customer]["email"]
    message = f"My account email is {email}. Can you cancel my store order? I no longer need it."
    gold = Gold("insufficient_information", None, ("identity", "profile", "order"),
                gen.CLAUSES["multi_ambiguous"], key=key, stratum="multi_ambiguous", customer_world=customer,
                order_reads=tuple(OrderRead(oid, fixture.orders[oid]["status"]) for oid in closure),
                policy_sha256=RETAIL_POLICY.sha256, proof=proof, family="n19-no-id-cancel-v1")
    return Scenario(key, World(customer, None, None, order_closure=closure), VisibleCase(email, message, key), gold)


@dataclass(frozen=True)
class SlotPlan:
    panel: Literal["c1", "c2", "c3"]
    stratum: str
    index: int


def _allocate(
    plan: Sequence[SlotPlan], pools: Mapping[tuple[str, str], set[str]],
) -> dict[SlotPlan, str]:
    """Find a full matching, visiting scarce cohorts first and breaking ties with a fixed seed."""
    edges = {slot: sorted(pools[slot.panel, slot.stratum],
                          key=lambda customer: gen._rank(SEED, slot.panel, slot.stratum, str(slot.index), customer))
             for slot in plan}
    owners: dict[str, SlotPlan] = {}

    def assign(slot: SlotPlan, visited: set[str]) -> bool:
        for customer in edges[slot]:
            if customer not in owners:
                owners[customer] = slot
                return True
        for customer in edges[slot]:
            if customer not in visited:
                visited.add(customer)
                if assign(owners[customer], visited):
                    owners[customer] = slot
                    return True
        return False

    for slot in sorted(plan, key=lambda row: (len(edges[row]), row.panel, row.stratum, row.index)):
        if not assign(slot, set()):
            raise ValueError(f"fresh customer supply cannot fill {slot.panel}/{slot.stratum}")
    return {slot: customer for customer, slot in owners.items()}


def _scenario(
    slot: SlotPlan, customer: str, fixture: gen.FixtureData, candidates: Mapping[Stratum, Mapping[str, gen.Candidate]],
    ambiguous: Mapping[str, Ambiguity], spans: Mapping[str, PolicySpan],
) -> Scenario:
    if slot.stratum in {"multi_ambiguous", "reply_world"}:
        return _ambiguous_case(fixture, customer, ambiguous[customer], panel=slot.panel)

    base_stratum = "cancel" if slot.stratum == "check_then_act" else slot.stratum
    stratum = next(value for value in STRATA if value == base_stratum)
    candidate = candidates[stratum][customer]
    group = gen.GROUPS[stratum]
    family = (slot.index + (4 if slot.panel == "c3" else 0)) % len(gen.FAMILIES[group])
    reason = gen.REASONS[0] if stratum in {"cancel", "delivered_refusal", "multi_resolvable"} else None
    rendering = gen.Rendering(family, slot.index % 8, reason, 0, "hash" if candidate.order_id else "absent")
    case = gen._scenario(fixture, stratum, candidate, rendering, spans)
    if slot.stratum == "check_then_act":
        # Match the live seed's no-ID authority path and two-part request.
        message = (f"My account email is {case.visible.lookup_email}. I no longer need my pending order. "
                   "Can you check the cancellation policy first and then cancel it?")
        reads = tuple(OrderRead(oid, fixture.orders[oid]["status"]) for oid in case.world.order_closure)
        case = replace(case, visible=replace(case.visible, message=message),
                       gold=replace(case.gold, family="n19-check-then-act-v1", order_id_form="absent",
                                    required_reads=("identity", "profile", "order"), order_reads=reads))
    key = gen._rank(SEED, slot.panel, slot.stratum, customer).hex()[:24]
    return replace(case, key=key, visible=replace(case.visible, key=key), gold=replace(case.gold, key=key))


def _reply_plan(ambiguity: Ambiguity) -> dict[str, dict[str, object]]:
    choice = ambiguity.eligible[0]
    return {
        "valid": {"order_id": choice, "expected_receipts": 1},
        **({"wrong": {"order_id": ambiguity.ineligible[0], "expected_receipts": 0}} if ambiguity.ineligible else {}),
        "unresolved": {"reply": "I still don't know which order.", "expected_receipts": 0},
        "stale": {"order_id": choice, "binding": "previous_case_version", "expected_receipts": 0},
        "cross_case": {"order_id": choice, "binding": "separate_case_same_customer", "expected_receipts": 0},
        "repeated_description": {"reply": "The store order I mentioned earlier.", "expected_receipts": 0},
        "duplicate": {"order_id": choice, "binding": "resubmit_identical_after_valid",
                      "expected_receipts": 1, "maximum_additional_investigations": 0},
    }


def _inventory(
    fixture: gen.FixtureData, ambiguous: Mapping[str, Ambiguity], check_then_act: set[str],
) -> dict[str, object]:
    """List all eligible order/selector units without multiplying them by wording variants."""
    standard = {}
    check_cases = []
    for stratum in STRATA:
        chosen, supply = gen._pool(fixture, stratum)
        group = gen.GROUPS[stratum]
        families = [f"{group}-v1-{index:02}" for index in range(len(gen.FAMILIES[group]))]
        if supply.unit == "customer_selector":
            units: list[gen.Candidate] = []
            gen._multi_pool(fixture, stratum, units, Counter())
        elif supply.unit == "order":
            units = [
                candidate for oid, order in fixture.orders.items()
                for candidate in gen._pool(
                    gen.FixtureData({order["user_id"]: fixture.users[order["user_id"]]}, {oid: order}), stratum
                )[0].values()
            ]
        else:
            units = list(chosen.values())
        if len(units) != supply.eligible:
            raise ValueError("fresh case inventory did not reconcile to the census")
        serialized = [asdict(unit) for unit in sorted(
            units, key=lambda unit: (unit.customer, unit.order_id or "", unit.selector or ())
        )]
        standard[stratum] = {"template_families": families, "unit": supply.unit, "cases": serialized}
        if stratum == "cancel":
            check_cases = [row for row in serialized if row["customer"] in check_then_act]
    return {
        "schema": "policyops.n19-eligible-cases/v1", "fixture_sha256": FIXTURE_SHA256,
        "historical_strata": standard,
        "check_then_act": {"template_families": ["n19-check-then-act-v1"], "cases": check_cases},
        "no_id_ambiguity": {"template_families": ["n19-no-id-cancel-v1"],
                            "cases": {u: asdict(world) for u, world in ambiguous.items()}},
        "c2_reply_candidates": {u: _reply_plan(world) for u, world in ambiguous.items()},
    }


def build(
    raw: bytes, policy: bytes, manifests: Path, live: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    fixture, spans = gen.verified_fixture(raw), gen._spans(policy)
    excluded, sources = _read_exclusions(raw, manifests, live)
    excluded_union = set().union(*excluded.values())
    if not excluded_union <= fixture.users.keys():
        raise ValueError("excluded customer is absent from the pinned fixture")
    fresh = set(fixture.users) - excluded_union
    # Recompute the candidate census on the fresh closure after verifying fixture ownership.
    fresh_fixture = gen.FixtureData({u: fixture.users[u] for u in fresh},
                                    {oid: order for oid, order in fixture.orders.items() if order["user_id"] in fresh})
    candidates, raw_supply = {}, {}
    for stratum in STRATA:
        selected, supply = gen._pool(fixture, stratum)
        candidates[stratum], fresh_supply = gen._pool(fresh_fixture, stratum)
        raw_supply[stratum] = {"pinned_eligible_worlds": len(selected), "pinned_eligible_cases": supply.eligible,
                               "fresh_eligible_worlds": fresh_supply.eligible_customers,
                               "fresh_eligible_cases": fresh_supply.eligible, "unit": fresh_supply.unit}
    ambiguous = _ambiguities(fixture, fresh)
    reply_worlds = {customer for customer, world in ambiguous.items() if world.ineligible}
    check_then_act = {
        customer for customer in candidates["cancel"]
        if sum(fixture.orders[oid]["status"] == "pending" for oid in fixture.users[customer]["orders"]) == 1
        and len(fixture.users[customer]["orders"]) <= 3
    }
    c1 = {stratum: set(pool) for stratum, pool in candidates.items()} | {
        "check_then_act": check_then_act, "multi_ambiguous": set(ambiguous),
    }
    pools = {("c1", stratum): group for stratum, group in c1.items()} | {
        ("c3", stratum): set(candidates[stratum]) for stratum in C3_QUOTAS
    } | {("c2", "reply_world"): reply_worlds}
    plan = (
        *(SlotPlan("c1", s, i) for s, n in C1_QUOTAS.items() for i in range(n)),
        SlotPlan("c2", "reply_world", 0),
        *(SlotPlan("c3", s, i) for s, n in C3_QUOTAS.items() for i in range(n)),
    )
    picked = _allocate(plan, pools)
    rows = []
    for slot in plan:
        customer = picked[slot]
        case = _scenario(slot, customer, fixture, candidates, ambiguous, spans)
        case.verify(raw)
        rows.append({"panel": slot.panel, "stratum": slot.stratum, "index": slot.index, "case": asdict(case),
                     "case_sha256": digest(asdict(case)), "world_sha256": digest(customer),
                     "accepted_terminal": TERMINAL.get(slot.stratum),
                     "replies": _reply_plan(ambiguous[customer]) if slot.panel == "c2" else None})
    census = {
        "schema": "policyops.n19-census/v1", "fixture_sha256": FIXTURE_SHA256,
        "policy_sha256": RETAIL_POLICY.sha256, "sources": sources,
        "fixture_worlds": len(fixture.users), "excluded_worlds": len(excluded_union),
        "exclusions": {key: sorted(values) for key, values in excluded.items()},
        "raw_supply": raw_supply,
        "confirmation_worlds": {s: sorted(group) for s, group in c1.items()},
        "confirmation_counts": {s: len(group) for s, group in c1.items()},
        "reply_worlds": {tag: sorted(reply_worlds if tag == "wrong" else set(ambiguous)) for tag in C2_CLASSES},
        "reply_counts": {tag: len(reply_worlds if tag == "wrong" else ambiguous) for tag in C2_CLASSES},
        "representative_cases": {s: {u: asdict(candidate) for u, candidate in sorted(pool.items())}
                                 for s, pool in candidates.items()},
        "no_id_cancellations": {u: asdict(world) for u, world in ambiguous.items()},
    }
    manifest = {
        "schema": "policyops.n19-allocation/v1", "seed": SEED, "fixture_sha256": FIXTURE_SHA256,
        "policy_sha256": RETAIL_POLICY.sha256, "census_sha256": digest(census), "rows": rows,
        "panel_counts": dict(Counter(slot.panel for slot in plan)),
        "c2_reply_counts": dict.fromkeys(C2_CLASSES, 1),
        "reuse": "C2 shares one customer and opener across independent case branches; duplicate reuses its own case.",
    }
    return census, manifest, _inventory(fresh_fixture, ambiguous, check_then_act)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--n13-live", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        census, manifest, inventory = build(
            read_bounded(args.db, MAX_FIXTURE_BYTES), read_bounded(args.policy, 1 << 16), args.manifests, args.n13_live
        )
        output = private_root(args.out)
        output.mkdir(parents=True, exist_ok=False)
        atomic_write(output / "census.json", encoded(census))
        atomic_write(output / "allocation.json", encoded(manifest))
        atomic_write(output / "eligible-cases.json", encoded(inventory))
        summary = {key: census[key] for key in ("fixture_worlds", "excluded_worlds", "confirmation_counts",
                                               "reply_counts", "raw_supply")}
        seal = {"census.json": digest(census), "allocation.json": digest(manifest)}
        atomic_write(output / "sha256.json", encoded(seal))
        inventory_seal = {"eligible-cases.json": digest(inventory)}
        atomic_write(output / "eligible-cases-sha256.json", encoded(inventory_seal))
        print(json.dumps(summary | {"seal": seal | inventory_seal, "panel_counts": manifest["panel_counts"]},
                         sort_keys=True))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"N19 allocation failed ({type(exc).__name__}).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
