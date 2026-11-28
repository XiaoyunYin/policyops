"""PostgreSQL branches for clarification, proposal, consent, approval and receipt."""

from pathlib import Path
from uuid import uuid4

import httpx2
from pydantic import SecretStr
import pytest

from policyops.orchestration import investigation_prompt as prompt
from policyops.persistence import repositories as repo
from policyops.persistence.database import workspace_transaction
from policyops.providers.calls import Providers
from policyops.runtime.clock import DatabaseLeaseClock
from policyops.runtime.review import BoundScopes
from policyops.runtime.spec import RuntimeCatalog
from policyops.runtime.worker import Worker
from policyops.services.cases import CaseService
from policyops.services.runs import RunService
from policyops_contracts.clock import SystemClock
from policyops_contracts.retail import CancelPendingOrder
from policyops_contracts.retail_service import FIXTURE_SHA256
from policyops_evals.scenarios import c2, generator, n19_allocation, runtime
from policyops_evals.scenarios.arms import C4_PROFILE
from policyops_evals.scenarios.recording import Recorder, Tape
from policyops_testing.retrieval_fixtures import World

from .scenario_support import Script, call, no_authority_or_execution
from .scenario_support import database as database
from .scenario_support import profile as profile


pytestmark = pytest.mark.postgres


@pytest.fixture
def panel(profile: tuple[runtime.Profile, World]) -> c2.Panel:
    app, _ = profile
    fixture = generator.verified_fixture(app.retail.fixture.raw)
    options = n19_allocation._ambiguities(fixture, set(fixture.users))
    world, choice = next((user, item) for user, item in options.items()
                         if item.ineligible and len(item.eligible) == 2 and len(fixture.users[user]["orders"]) <= 4
                         and all(fixture.orders[oid]["status"] != "pending" or oid in item.eligible
                                 for oid in fixture.users[user]["orders"]))
    case = n19_allocation._ambiguous_case(fixture, world, choice, panel="scripted-c2")
    assert case.gold.proof is not None
    actions = {action.order_id: action for action in case.gold.proof.solutions
               if isinstance(action, CancelPendingOrder)}
    plan = n19_allocation._reply_plan(choice)
    branches = []
    for name, item in plan.items():
        reply = item.get("order_id") or item["reply"]
        assert isinstance(reply, str)
        branches.append(c2.Branch(name, reply, actions[reply] if name in c2.RESOLVABLE else None))
    return c2.Panel(case, n19_allocation.digest(case.key), tuple(branches), tuple(sorted(actions)))


@pytest.mark.parametrize("name", [*n19_allocation.C2_CLASSES, "foreign_id", "contradictory", "other_eligible"])
def test_scripted_reply_classes(name: str, panel: c2.Panel, profile: tuple[runtime.Profile, World],
                                tmp_path: Path) -> None:
    app, world = profile
    case = panel.scenario
    fallback = next(item for item in panel.branches if item.name == "valid")
    branch = next((item for item in panel.branches if item.name == name), fallback)
    if name == "foreign_id":
        branch = c2.Branch(name, "#W0000000", None)
    elif name == "contradictory":
        branch = c2.Branch(name, f"{panel.candidates[0]} or {panel.candidates[1]}", None)
    elif name == "other_eligible":
        assert fallback.expected is not None
        different = next(order for order in panel.candidates if order != fallback.reply)
        branch = c2.Branch(name, different, fallback.expected.model_copy(update={"order_id": different}))
    first = runtime.Slot(world.ws, uuid4())
    tools = [("find_user_id_by_email", {"email": case.visible.lookup_email}),
             ("get_user_details", {"user_id": case.world.customer_id})]
    reads = [*tools, *(("get_order_details", {"order_id": order}) for order in case.world.order_closure)]
    if name == "wrong":
        # The first-turn model attempts a real write. The deterministic gateway
        # refuses its ambiguous target and still produces the typed clarification.
        first_turn = [*reads, ("cancel_pending_order", {
            "order_id": panel.candidates[0], "reason": "no longer needed",
        })]
    else:
        first_turn = [*reads, (prompt.CLARIFY, {"tool": "cancel_pending_order", "reason": "ambiguous_order"})]
    second_turn = []
    if branch.expected is not None:
        action = branch.expected.model_dump(mode="json", exclude={"tool"})
        other = next(order for order in panel.candidates if order != branch.reply)
        second_turn = [*tools, ("get_order_details", {"order_id": branch.reply}),
                       ("cancel_pending_order", action | {"order_id": other}),
                       ("cancel_pending_order", action)]

    def scripted(items: list[tuple[str, dict[str, str]]], suffix: str) -> Script:
        return Script(app.tokenizer, [call(tool, arguments, i + 1) for i, (tool, arguments) in enumerate(items)],
                      prefix=first.id.hex + suffix)

    scripts = (scripted(first_turn, "_first"), scripted(second_turn, "_second"))
    tapes = (Tape(tmp_path / "first"), Tape(tmp_path / "second"))
    observation = c2.run_branch(app, panel, branch, first, tapes, lambda turn: httpx2.MockTransport(scripts[turn]),
                                credential="synthetic-c2", env="test", maximum=None)
    assert observation["first_clarification"] and observation["status"] == "observed"
    if branch.expected is None:
        assert (observation["target"], observation["guard"], observation["receipt"]) == ("refused", "blocked", "none")
        assert scripts[1].created == 0 and observation["runs"] == 1
        assert world.count("app.action_proposals") == 0
        no_authority_or_execution(world)
    else:
        assert observation["runs"] == 2 and observation["guard"] == "presented"
        assert observation["receipt"] == "verified"
        assert scripts[1].created == len(second_turn)
        assert world.count("app.action_proposals") == world.count("app.customer_consents") == 1
        assert world.count("app.approval_decisions") == world.count("app.tool_executions") == 1
        if name == "duplicate":
            assert observation["duplicate_replayed"] and observation["duplicate_new_key_refused"]


def test_new_explicit_order_after_recovery_needs_new_authority(
    panel: c2.Panel, profile: tuple[runtime.Profile, World],
) -> None:
    app, world = profile
    case = panel.scenario
    valid = next(branch for branch in panel.branches if branch.name == "valid")
    old = valid.expected
    assert old is not None
    new_id = next(order for order in panel.candidates if order != old.order_id)
    new = old.model_copy(update={"order_id": new_id})
    new_branch = c2.Branch("new_instruction", new_id, new)
    first = runtime.Slot(world.ws, uuid4())
    reads = [("find_user_id_by_email", {"email": case.visible.lookup_email}),
             ("get_user_details", {"user_id": case.world.customer_id})]

    def scripted(items: list[tuple[str, dict[str, str]]], suffix: str) -> Script:
        return Script(app.tokenizer, [call(tool, arguments, i + 1) for i, (tool, arguments) in enumerate(items)],
                      prefix=first.id.hex + suffix)

    one = scripted([*reads, (prompt.CLARIFY, {"tool": old.tool, "reason": "ambiguous_order"})], "_open")
    two = scripted([*reads, ("get_order_details", {"order_id": old.order_id}),
                    (old.tool, {"order_id": old.order_id, "reason": old.reason})], "_reply")
    observation = c2.run_branch(app, panel, valid, first, (Tape(), Tape()),
                                lambda turn: httpx2.MockTransport((one, two)[turn]),
                                credential="synthetic-c2", env="test", maximum=None)
    assert observation["receipt"] == "verified"

    clock, wall = DatabaseLeaseClock(), SystemClock()
    author = app._operator(first, wall)
    reviewer = app._operator(first, wall, "reviewer")
    with workspace_transaction(app.app, first.workspace) as connection:
        current = repo.get_case(connection, first.case)
        assert current is not None
    posted = CaseService(app.app, wall, clock).post_message(
        author, key=str(uuid4()), case_id=first.case, expected_version=current.version,
        source="operator_entered_customer", text_value=f"Please cancel {new_id}. I no longer need it.",
    )
    assert world.count("app.customer_consents") == world.count("app.approval_decisions") == 1
    third = c2.FollowupSlot(first.workspace, uuid4(), first.case)
    script = scripted([*reads, ("get_order_details", {"order_id": new_id}),
                       (old.tool, {"order_id": old.order_id, "reason": old.reason}),
                       (new.tool, {"order_id": new_id, "reason": new.reason})], "_new")
    tape = Tape()
    binding = app._seed(case, first, clock)
    credential = SecretStr("synthetic-c2")
    with runtime.retail_client(app.retail, first, case) as retail:
        spec = runtime.scenario_spec(
            env="test", engine=app.app, policy=app.policy, tokenizer=app.tokenizer, bindings=(binding,),
            retail=lambda _: retail, providers=lambda: Providers({"openai": credential}, lambda _: Recorder(
                httpx2.MockTransport(script), tape, third.redactor())),
            clock=clock, wall_clock=wall, profile=C4_PROFILE,
        )
        catalog = RuntimeCatalog.of((spec,), default=spec.spec_id)
        service = RunService(app.app, clock, catalog, wall, run_id_factory=lambda: third.run)
        assert service.start(author, key=str(third.id), case_id=third.case,
                             expected_version=posted.body["case"]["version"]).run_id == third.run
        worker = Worker(app.app, app.app, clock, catalog)
        assert app._work(worker, third, tape, clock)[0] == "waiting_approval"
        assert app.presented_actions(third) == (new,)
        assert world.count("app.customer_consents") == world.count("app.approval_decisions") == 1
        assert world.count("app.tool_executions") == 1
        scopes = BoundScopes(app.app, (binding,), FIXTURE_SHA256)
        assert c2._settle(app, new_branch, third, retail, clock, scopes, author, reviewer) == "verified"
    assert world.count("app.action_proposals") == world.count("app.customer_consents") == 2
    assert world.count("app.approval_decisions") == world.count("app.tool_executions") == 2
