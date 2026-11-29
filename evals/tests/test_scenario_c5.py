"""Offline controls for the C5 replay source selection."""

from argparse import Namespace
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from policyops_evals.scenarios import Refused, c5_replay
from policyops_evals.scenarios.cases import SCENARIOS
from policyops_evals.scenarios.recording import Exchange, Replay
from policyops_evals.scenarios.runtime import Profile


def _args(tmp_path: Path) -> Namespace:
    return Namespace(output=tmp_path / "report.json", held_out=tmp_path, manifests=tmp_path, fixture_root=tmp_path)


@pytest.mark.parametrize(("count", "reason"), [
    (2, "C5 requires one presented proposal per slot"),
    (1, "C5 presented proposal absent"),
])
def test_presentation_mismatch_records_held_out_failure_and_tries_half_b(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, count: int, reason: str,
) -> None:
    args = _args(tmp_path)
    profile = Mock(spec=Profile, app=object())
    profile.run_scripted.return_value = SimpleNamespace(stop_reason="succeeded")
    profile.presented_actions.return_value = ()
    case = replace(SCENARIOS[0], gold=replace(SCENARIOS[0].gold, stratum="cancel"))
    records = (Mock(spec=Exchange),)
    original = c5_replay.ReplaySlot(UUID(int=1), case, records, "waiting_approval", True)
    alternate = c5_replay.ReplaySlot(UUID(int=2), case, records, "succeeded", False)
    row = SimpleNamespace(proposal_id=UUID(int=3), proposal_version=1)
    monkeypatch.setattr(c5_replay, "held_out", Mock(return_value=("a" * 64, [original])))
    monkeypatch.setattr(c5_replay, "half_b", Mock(return_value=("b" * 64, [alternate])))
    monkeypatch.setattr(Replay, "verify", Mock())
    monkeypatch.setattr(c5_replay, "workspace_transaction", Mock(side_effect=lambda *_: nullcontext(object())))
    monkeypatch.setattr("policyops_evals.scenarios.c5_replay.repo.presented_rows_of_run",
                        Mock(side_effect=[[row] * count, []]))
    monkeypatch.setattr("policyops_evals.scenarios.c5_replay.repo.get_proposal", Mock(return_value=None))

    assert c5_replay.replay_report(profile, UUID(int=4), args)

    report = json.loads(args.output.read_bytes())
    assert report["source"] == "half-B" and report["complete"]
    assert report["slots"][0]["slot"] == str(alternate.original)
    assert report["held_out_attempt"]["replay_failures"] == [
        {"slot": str(original.original), "stratum": "cancel", "reason": reason}
    ]


def test_input_binding_refusal_stops_before_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    args = _args(tmp_path)
    profile = Mock(spec=Profile)
    fallback = Mock()
    monkeypatch.setattr(c5_replay, "held_out", Mock(side_effect=Refused("C5 held-out source binding changed")))
    monkeypatch.setattr(c5_replay, "half_b", fallback)

    with pytest.raises(Refused, match="C5 held-out source binding changed"):
        c5_replay.replay_report(profile, UUID(int=4), args)

    profile.run_scripted.assert_not_called()
    fallback.assert_not_called()
    assert not args.output.exists()
