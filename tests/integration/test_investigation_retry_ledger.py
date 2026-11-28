"""A retry through the workbench executor, PostgreSQL ledger, and proposal gateway."""

from dataclasses import replace
from pathlib import Path

import pytest

from policyops.orchestration.profile import InvestigationProfileV2
from policyops.providers.calls import CallReport
from policyops.runtime.spec import AwaitingApproval
from policyops_testing.app_database import NewDatabase
from policyops_testing.retrieval_fixtures import Scripted, count_reply, luna_reply, openai_json
from tests.integration.test_investigation import scenario


pytestmark = pytest.mark.postgres


def test_unbilled_retry_persists_one_proposal_and_only_priced_usage(
        new_app_database: NewDatabase, tmp_path: Path) -> None:
    test = scenario(new_app_database("investigation_retry"), tmp_path, "proposal",
                    profile=InvestigationProfileV2.TOOL_CONTRACT_V2)
    # Use the scenario's known-valid retail arguments while driving both requests through the actual SDK.
    lookup, proposal = test.model.script
    assert isinstance(lookup, CallReport) and lookup.result is not None
    assert isinstance(proposal, CallReport) and proposal.result is not None
    first, second = lookup.result.tool_calls[0], proposal.result.tool_calls[0]
    transport = Scripted(counts=[count_reply(1200)] * 3, creates=[
        openai_json({"error": {"message": "Scripted rejection"}}, status=429),
        luna_reply("", output=[{"type": "function_call", "call_id": first.call_id, "name": first.name,
                               "arguments": first.arguments_json}]),
        luna_reply("", output=[{"type": "function_call", "call_id": "call_proposal", "name": second.name,
                               "arguments": second.arguments_json}]),
    ])
    context = test.claim()
    executor = replace(test.executor, test_model=None, providers=transport.providers())
    result = executor.execute(context)
    assert isinstance(result, AwaitingApproval)
    assert executor.execute(context) == result
    test.worker.finish(context.claim_token, result)
    assert test.state() == "waiting_approval"
    assert transport.seen == ["count", "create"] * 3
    assert test.world.count("app.action_proposals") == test.world.count("app.proposal_presentations") == 1
    assert test.world.count("app.customer_consents") == 0
    rows = test.api.rows("SELECT id, state, diagnostic->'codes'->>0, actual_usd FROM app.usage_attempts "
                         "WHERE workspace_id = %s AND actor = 'agent' ORDER BY operation_id, created_at", test.world.ws)
    assert len(rows) == len({row[0] for row in rows}) == 3
    assert sorted(row[1] for row in rows) == ["released", "settled", "settled"]
    assert [(code, usd) for _, state, code, usd in rows if state == "released"] == [("http_429", None)]
    assert test.api.rows("SELECT calls_consumed, calls_held, counts_used, held_usd FROM app.budget_scopes "
                         "WHERE run_id = %s", test.run_id) == [(3, 0, 3, 0)]
    usage = test.api.rows("SELECT e.attempt_id FROM app.usage_events e "
                          "JOIN app.usage_attempts a ON a.id = e.attempt_id AND a.workspace_id = e.workspace_id "
                          "JOIN app.budget_scopes s ON s.id = a.scope_id WHERE s.run_id = %s", test.run_id)
    assert len(usage) == 2 and {row[0] for row in usage} == {row[0] for row in rows if row[1] == "settled"}
