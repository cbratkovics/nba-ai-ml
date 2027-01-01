import hashlib
import json
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from nba.predict import residuals, verify_scoring
from nba.warehouse import recover_scoring as recovery
from tests.test_residuals import _predictions_from_actuals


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
    with pytest.raises(AssertionError):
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
    manifest.write_text('[{"target":"motherduck"}]')
    recovery.check_and_publish(tmp_path, "original", [day], push=True)
    (call,) = calls
    assert call["parent_commit"] == "original"
    assert {op.path_in_repo for op in call["operations"]} == {
        "README.md",
        "predictions/rolling_metrics.json",
        f"residuals/{day}.parquet",
        "gold/_export_manifest.json",
    }
