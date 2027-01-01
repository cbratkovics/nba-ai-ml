"""Recent archive checks include delayed games, corrected stats and failure recovery."""

import fnmatch
import json
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from nba import config, nightly
from nba.predict import refresh, residuals, verify_scoring
from nba.storage import hf
from nba.warehouse import gate, reconcile_scoring
from tests.test_residuals import _predictions_from_actuals


@pytest.fixture
def slates(tmp_path, game_logs):
    days = [pd.Timestamp(d) for d in sorted(game_logs.game_date.unique())[4:6]]
    pred = tmp_path / "predictions"
    pred.mkdir()
    for d in days:
        day = d.date()
        _predictions_from_actuals(game_logs, d).assign(
            generated_at=f"{day}T12:00:00Z", tip_off_utc=pd.Timestamp(f"{day}T23:30:00Z")
        ).to_parquet(pred / f"{day}.parquet", index=False)
    return (days[0].date(), days[1].date())


def test_late_game_restores_window_and_is_idempotent(tmp_path, game_logs, slates):
    first, second = slates
    run = first + timedelta(days=refresh.LOOKBACK)
    pred = tmp_path / "predictions"
    original = {p: p.read_bytes() for p in pred.glob("*.parquet")}
    partial = game_logs[game_logs.game_date != pd.Timestamp(first)]
    refresh.recent(tmp_path, run, partial, live=True)
    assert nightly.retry_from(pred, run) == first
    files, updates = refresh.recent(tmp_path, run, game_logs, live=True)
    assert [p.name for p in files] == [f"{first}.parquet", residuals.ROLLING_FILE]
    assert [u["date"] for u in updates] == [str(first), str(second)]
    assert updates[0]["new_matches"] > 0 and not updates[1]["scores_changed"]
    assert gate.decide({"scoring_updates": updates})[0]
    assert refresh.recent(tmp_path, run, game_logs, live=True) == ([], [])
    assert all(p.read_bytes() == data for p, data in original.items())
    metrics = pred / residuals.ROLLING_FILE
    rows = list(map(json.loads, metrics.read_text().splitlines()))
    assert rows[1]["rolling_30d"]["n"] == sum(r["n_with_actuals"] for r in rows)
    # The boundary stays aligned to incremental silver even after the dbt project changes.
    cfg = yaml.safe_load((config.REPO_ROOT / "dbt/dbt_project.yml").read_text())
    assert cfg["vars"]["lookback_days"] >= refresh.LOOKBACK


def test_newly_ingested_player_and_missed_date(tmp_path, game_logs, slates):
    first, second = slates
    today = second + timedelta(days=1)
    partial = game_logs.drop(game_logs[game_logs.game_date == pd.Timestamp(first)].index[0])
    one = tmp_path / f"predictions/{second}.parquet"
    one.rename(one.with_suffix(".pending"))
    refresh.recent(tmp_path, today, partial, live=True)
    one.with_suffix(".pending").rename(one)
    _, updates = refresh.recent(tmp_path, today, game_logs, live=True)
    assert updates[0]["new_matches"] == 1 and updates[1]["new_matches"] > 1


def test_corrections_require_exact_immutable_evidence(tmp_path, game_logs, slates):
    first, second = slates
    today = second + timedelta(days=1)
    refresh.recent(tmp_path, today, game_logs, live=True)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    logs = game_logs.copy()
    idx = logs.index[logs.game_date == pd.Timestamp(first)][0]
    prior = int(logs.loc[idx, "reb"])
    logs.loc[idx, "reb"] += 1
    with pytest.raises(AssertionError):
        refresh.recent(tmp_path, today, logs, live=True)
    assert all(p.read_bytes() == data for p, data in before.items())
    # An ingest commit succeeded but the product upload failed. A rerun must
    # still have the evidence even when the new report has zero changes.
    change = dict(
        game_date=str(first),
        game_id=str(logs.loc[idx, "game_id"]),
        player_id=int(logs.loc[idx, "player_id"]),
        fields={"reb": {"stored": prior, "incoming": prior + 1}},
    )
    path = tmp_path / f"ingest_changes/{today}-revision.json"
    path.parent.mkdir()
    path.write_text(json.dumps(dict(date=str(today), changed_examples=[change])))
    _, updates = refresh.recent(tmp_path, today, logs, live=True)
    assert updates[0]["corrected_stats"] == 1 and updates[0]["new_matches"] == 0
    assert refresh.recent(tmp_path, today, logs, live=True) == ([], [])
    logs.loc[idx, "reb"] += 1
    with pytest.raises(AssertionError):
        refresh.recent(tmp_path, today, logs, live=True)


def test_unsafe_slate_or_broken_pair_blocks_whole_update(tmp_path, game_logs, slates):
    first, second = slates
    today = second + timedelta(days=1)
    path = tmp_path / f"predictions/{second}.parquet"
    original = path.read_bytes()
    pd.read_parquet(path).assign(generated_at=f"{second}T23:30:00Z").to_parquet(path)
    with pytest.raises(ValueError, match="late forecast"):
        refresh.recent(tmp_path, today, game_logs, live=True)
    assert not list((tmp_path / "residuals").glob("*.parquet"))
    path.write_bytes(original)
    refresh.recent(tmp_path, today, game_logs, live=True)
    (tmp_path / f"residuals/{first}.parquet").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        refresh.recent(tmp_path, today, game_logs, live=True)


def test_audit_recomputes_from_logs_and_rejects_stale_scores(
    tmp_path, game_logs, slates, monkeypatch
):
    first, second = slates
    today = second + timedelta(days=1)
    refresh.recent(tmp_path, today, game_logs, live=True)
    (tmp_path / "daily_reports").mkdir()
    (tmp_path / f"daily_reports/{today}.json").touch()
    logs = tmp_path / verify_scoring.inputs(first)[1]
    logs.parent.mkdir()
    game_logs.to_parquet(logs)
    called = []
    monkeypatch.setattr(reconcile_scoring, "reconcile", lambda root, days: called.append(days))
    reconcile_scoring.audit(tmp_path, recent=True)
    assert called == [list(slates)]
    game_logs.assign(reb=game_logs.reb + 1).to_parquet(logs)
    with pytest.raises(AssertionError, match="Published residuals"):
        reconcile_scoring.audit(tmp_path)
    (tmp_path / f"residuals/{first}.parquet").unlink()
    with pytest.raises(ValueError, match="Missing scores"):
        reconcile_scoring.audit(tmp_path)


def test_nightly_scope_and_inventory(tmp_path, slates, monkeypatch):
    day = slates[-1] + timedelta(days=1)
    patterns = nightly.product_patterns(day)

    def selected(name):
        return any(fnmatch.fnmatchcase(name, pat) for pat in patterns)

    assert selected(f"predictions/{day}.parquet")
    assert selected(f"residuals/{day - timedelta(days=43)}.parquet")
    assert selected(f"ingest_changes/{day}-parent.json")
    assert not selected("gold/fct_prediction.parquet") and not selected("brief/latest.json")
    info = SimpleNamespace(sha="rev", siblings=[SimpleNamespace(rfilename="README.md")])
    monkeypatch.setattr(hf, "_api", lambda **kw: SimpleNamespace(dataset_info=lambda *a, **k: info))
    monkeypatch.setattr(hf, "snapshot_download", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="mixed nightly"):
        hf.pull_products(tmp_path, revision="rev", patterns=patterns)


def test_corrections_and_logs_in_one_pinned_commit(tmp_path, monkeypatch):
    commits = []

    def create(**kw):
        commits.append(kw)
        return SimpleNamespace(oid="result")

    api = SimpleNamespace(create_commit=create, create_repo=lambda *a, **kw: None)
    monkeypatch.setattr(hf, "_api", lambda **kw: api)
    path = tmp_path / "game_logs_2026-27.parquet"
    path.write_bytes(b"test")
    changes = dict(date="2026-12-22", changed_examples=[{"player_id": 123}])
    hf.push_dataset(tmp_path, parent_commit="rev", changes=changes)
    assert commits[0]["parent_commit"] == "rev"
    first, last = commits[0]["operations"]
    assert first.path_in_repo == "game_logs/game_logs_2026-27.parquet"
    assert last.path_in_repo == "ingest_changes/2026-12-22-rev.json"
    assert json.loads(last.path_or_fileobj) == changes


@pytest.mark.parametrize("folder", ["gold", "ingest_changes"])
def test_generic_push_cannot_bypass_specialized_checks(tmp_path, folder):
    path = tmp_path / folder / "test.json"
    path.parent.mkdir()
    path.touch()
    with pytest.raises(ValueError, match="not inside"):
        hf.push_products(tmp_path, files=[path])
    assert hf.push_products(tmp_path) is None
