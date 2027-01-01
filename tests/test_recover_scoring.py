import hashlib
import json
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from nba.predict import residuals, verify_scoring
from nba.warehouse import recover_scoring as recovery
from tests.test_residuals import _predictions_from_actuals
from tests.test_warehouse import _write_export


@pytest.fixture
def archive(tmp_path, game_logs):
    day = pd.Timestamp(sorted(game_logs.game_date.unique())[5]).date()
    pred, logs, _, _ = verify_scoring.inputs(day)
    slate = _predictions_from_actuals(game_logs, pd.Timestamp(day))
    for folder in ("predictions", "game_logs", "export"):
        (tmp_path / folder).mkdir()
    slate.to_parquet(tmp_path / pred, index=False)
    game_logs.to_parquet(tmp_path / logs, index=False)
    # Old publication lacked all box scores. The window ends one day before day + 30.
    for offset in (0, 29, 30):
        d = day + timedelta(days=offset)
        result = residuals.compute(
            d, slate.assign(date=str(d)), game_logs[:0], tmp_path / "residuals"
        )
        residuals.append_rolling_line(tmp_path / "predictions", result.line)
    digest = hashlib.sha256((tmp_path / pred).read_bytes()).hexdigest()
    return day, {day: {"forecast_sha256": digest, "min_scored": len(slate)}}


def test_restores_rolling_window_only_once(tmp_path, archive):
    day, request = archive
    pred, _, _, _ = verify_scoring.inputs(day)
    metrics = tmp_path / recovery.METRICS
    prior = list(map(json.loads, metrics.read_text().splitlines()))
    untouched = tmp_path / f"residuals/{day + timedelta(days=29)}.parquet"
    original = untouched.read_bytes()
    recovery.rescore(tmp_path, request)
    first = metrics.read_bytes()
    rows = list(map(json.loads, metrics.read_text().splitlines()))
    n = request[day]["min_scored"]
    assert [r["rolling_30d"]["n"] for r in rows] == [n, n, 0]
    assert rows[1] == {**prior[1], "rolling_30d": rows[1]["rolling_30d"]}
    assert rows[2] == prior[2]
    assert untouched.read_bytes() == original
    assert (
        hashlib.sha256((tmp_path / pred).read_bytes()).hexdigest()
        == request[day]["forecast_sha256"]
    )
    recovery.rescore(tmp_path, request)
    assert metrics.read_bytes() == first


def test_rejects_replaced_forecast_or_lost_actual(tmp_path, archive):
    day, request = archive
    with pytest.raises(ValueError, match="forecast changed"):
        recovery.rescore(tmp_path, {day: {"forecast_sha256": "different"}})
    recovery.rescore(tmp_path, request)
    logs = tmp_path / verify_scoring.inputs(day)[1]
    pd.read_parquet(logs)[:0].to_parquet(logs)
    with pytest.raises(ValueError, match="Previously ingested game disappeared"):
        recovery.rescore(tmp_path, request)


def test_publish_scoped_and_pinned_to_parent(tmp_path, archive, monkeypatch):
    day, request = archive
    recovery.rescore(tmp_path, request)
    monkeypatch.setattr(recovery, "reconcile", lambda root, days: None)
    calls = []

    def commit(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(oid="new")

    monkeypatch.setattr(recovery.hf, "_api", lambda **kw: SimpleNamespace(create_commit=commit))
    (tmp_path / "README.md").write_text("card")
    (tmp_path / "lines").mkdir()
    (tmp_path / "lines/private.parquet").touch()
    manifest = tmp_path / "export/_export_manifest.json"
    manifest.write_text('[{"target":"local"}]')
    with pytest.raises(ValueError, match="local rebuild"):
        recovery.check_and_publish(tmp_path, "original", [day], push=True)
    assert not calls
    _write_export(manifest.parent, target="motherduck")
    recovery.check_and_publish(tmp_path, "original", [day], push=True)
    (call,) = calls
    assert call["parent_commit"] == "original"
    assert {op.path_in_repo for op in call["operations"]} == {
        "README.md",
        "predictions/rolling_metrics.json",
        f"residuals/{day}.parquet",
        "gold/_export_manifest.json",
        *(f"gold/{name}.parquet" for name in recovery.publish.PUBLIC_MARTS),
        *(f"gold/{name}.json" for name in recovery.publish.JSON_MARTS),
    }


@pytest.fixture
def missing_pair(tmp_path, archive):
    """An original pre-tip slate whose score and metrics were never published."""
    day, request = archive
    pred, _, scored, _ = verify_scoring.inputs(day)
    path = tmp_path / pred
    slate = pd.read_parquet(path)
    counts = slate.groupby("game_id").size().to_dict()
    # Include one forecast without an appearance in an otherwise ingested game.
    slate = pd.concat([slate, slate.iloc[:1].assign(player_id=999999)], ignore_index=True)
    slate["generated_at"] = f"{day}T18:00:00Z"
    slate["tip_off_utc"] = pd.Timestamp(f"{day}T23:00:00Z")
    slate.to_parquet(path, index=False)
    request[day].update(
        forecast_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        initial_matches_by_game=counts,
    )
    (tmp_path / scored).unlink()
    metrics = tmp_path / recovery.METRICS
    metrics.write_text("".join(metrics.read_text().splitlines(keepends=True)[1:]))
    return day, request


def test_restores_missing_pair_and_preserves_original_on_retry(tmp_path, missing_pair):
    day, request = missing_pair
    pred, _, scored, _ = verify_scoring.inputs(day)
    original = (tmp_path / pred).read_bytes()
    metrics = tmp_path / recovery.METRICS
    recovery.rescore(tmp_path, request)
    first = metrics.read_bytes()
    rows = list(map(json.loads, metrics.read_text().splitlines()))
    n = request[day]["min_scored"]
    assert [row["rolling_30d"]["n"] for row in rows] == [n, n, 0]
    assert [row["rolling_30d"]["days"] for row in rows] == [1, 2, 2]
    assert rows[0]["date"] == str(day)
    assert rows[0]["n_missing_player_did_not_play"] == 1
    scores = pd.read_parquet(tmp_path / scored)
    assert len(scores) == n + 1
    assert scores.loc[~scores.has_actual, "actual_pts"].isna().all()
    recovery.rescore(tmp_path, request)
    assert metrics.read_bytes() == first
    assert (tmp_path / pred).read_bytes() == original
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / scored), scores)


@pytest.mark.parametrize("problem", ["unreviewed", "late", "no_tip", "wrong_game", "shortfall"])
def test_rejects_unsafe_first_score_without_writing(tmp_path, missing_pair, problem):
    day, request = missing_pair
    pred, _, scored, _ = verify_scoring.inputs(day)
    path = tmp_path / pred
    metrics = tmp_path / recovery.METRICS
    before = metrics.read_bytes()
    if problem == "unreviewed":
        del request[day]["initial_matches_by_game"]
    elif problem in ("late", "no_tip"):
        slate = pd.read_parquet(path)
        slate.loc[0, "tip_off_utc"] = (
            pd.Timestamp(f"{day}T18:00:00Z") if problem == "late" else pd.NaT
        )
        slate.to_parquet(path, index=False)
        request[day]["forecast_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif problem == "wrong_game":
        counts = request[day]["initial_matches_by_game"]
        counts["other"] = counts.pop(next(iter(counts)))
    else:
        request[day]["min_scored"] += 1
    with pytest.raises(ValueError, match="not approved|timestamp|matches"):
        recovery.rescore(tmp_path, request)
    assert not (tmp_path / scored).exists()
    assert metrics.read_bytes() == before


@pytest.mark.parametrize("missing", ["metrics", "residuals"])
def test_does_not_recreate_a_partial_publication(tmp_path, archive, missing):
    day, request = archive
    request[day]["initial_matches_by_game"] = {"example": 1}
    if missing == "metrics":
        path = tmp_path / recovery.METRICS
        path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
    else:
        (tmp_path / verify_scoring.inputs(day)[2]).unlink()
    with pytest.raises(ValueError, match="Missing or duplicate"):
        recovery.rescore(tmp_path, request)
