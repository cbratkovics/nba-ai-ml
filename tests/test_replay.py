import json
from pathlib import Path

import pandas as pd
import pytest

from nba import config
from nba.ingest import kaggle_dump, schedule
from nba.predict import replay
from nba.storage import local
from tests.conftest import TEAMS
from tests.test_slate import fake_models


def _schedule_from_logs(game_logs: pd.DataFrame, season: str) -> pd.DataFrame:
    """A LeagueSchedule-shaped frame for the fixture's own games."""
    abbrev_to_id = {}
    for tid, _, name in TEAMS:
        abbrev_to_id[name] = tid
    games = (
        game_logs[game_logs["season"] == season]
        .groupby("game_id")
        .agg(
            game_date=("game_date", "first"),
            home=("team", lambda s: s[game_logs.loc[s.index, "home"]].iloc[0]),
            away=("team", lambda s: s[~game_logs.loc[s.index, "home"]].iloc[0]),
        )
        .reset_index()
    )
    by_abbrev = (
        game_logs.drop_duplicates("team").set_index("team")["player_name"].str.split().str[-1]
    )
    rows = []
    for g in games.itertuples(index=False):
        rows.append(
            {
                "gameId": int(g.game_id),
                "gameDateTimeEst": f"{g.game_date.date()} 19:30:00",
                "homeTeamId": abbrev_to_id[by_abbrev[g.home]],
                "awayTeamId": abbrev_to_id[by_abbrev[g.away]],
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def sched(game_logs: pd.DataFrame, kaggle_dir: Path, tmp_path: Path) -> pd.DataFrame:
    frame = _schedule_from_logs(game_logs, "2025-26")
    path = tmp_path / schedule.schedule_file_name("2025-26")
    frame.to_csv(path, index=False)
    return schedule.load_schedule(path, kaggle_dump.load_team_histories(kaggle_dir))


def test_replay_reproduces_holdout_population_and_checks_tolerance(
    game_logs: pd.DataFrame, sched: pd.DataFrame
) -> None:
    models = fake_models()
    combined, per_date = replay.replay_season("2025-26", game_logs, sched, models, "rev-d")
    n_dates = game_logs.loc[game_logs["season"] == "2025-26", "game_date"].nunique()
    assert len(per_date["dates"]) == n_dates
    # Every replayed prediction has an actual row: the fixture's rosters never change.
    assert combined["has_actual"].all()
    # Predictions use only prior games: the fake model returns the last-10 mean, and the
    # residual equals actual minus that mean computed from strictly earlier games.
    row = combined.iloc[-1]
    hist = game_logs[
        (game_logs["player_id"] == row["player_id"])
        & (game_logs["game_date"] < pd.Timestamp(row["date"]))
    ]
    assert row["pred_pts"] == pytest.approx(hist.sort_values("game_date").tail(10)["pts"].mean())

    # Reference metrics equal to the replayed restricted MAE pass; shifted ones fail.
    restricted = combined[combined["in_metrics_population"]]
    mae = replay._mae(restricted)
    metrics = {
        "git_sha": "abc",
        "dataset": {"version": "x"},
        "metrics": {t: {"model": {"mae": mae[t], "n": len(restricted)}} for t in config.TARGETS},
    }
    report = replay.summarize("2025-26", combined, per_date, game_logs, metrics, models, "rev-d")
    assert report["passed"] is True
    assert report["n_restricted"] == len(restricted)
    assert report["mae_unrestricted"]["pts"] == pytest.approx(combined["resid_pts"].abs().mean())
    assert report["unpredicted_actual_rows"]["all"] == 0
    shifted = {
        **metrics,
        "metrics": {t: {"model": {"mae": mae[t] + 0.5, "n": 1}} for t in config.TARGETS},
    }
    assert (
        replay.summarize("2025-26", combined, per_date, game_logs, shifted, models, "rev-d")[
            "passed"
        ]
        is False
    )


def test_replay_counts_unpredicted_debuts(game_logs: pd.DataFrame, sched: pd.DataFrame) -> None:
    # A player who appears for the first time in the season's last game is never rostered.
    last_game = game_logs[game_logs["season"] == "2025-26"].sort_values("game_date").iloc[-1]
    debut = last_game.copy()
    debut["player_id"] = 777777
    debut["player_name"] = "New Guy"
    debut["minutes"] = 30.0
    logs = pd.concat([game_logs, debut.to_frame().T], ignore_index=True)
    from nba import schema

    logs = schema.validate(schema.coerce(logs))
    combined, per_date = replay.replay_season("2025-26", logs, sched, fake_models(), "rev-d")
    counts = replay.unpredicted_actual_rows(logs, per_date["season_game_ids"], combined)
    assert counts == {"all": 1, "minutes_ge_min": 1}


def test_cli_writes_report_and_exit_code(
    game_logs: pd.DataFrame,
    sched: pd.DataFrame,
    kaggle_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    from nba.predict import model as model_module

    data_dir = tmp_path / "game_logs"
    local.write_per_season(game_logs, data_dir)
    sched_dir = tmp_path / "dump"
    sched_dir.mkdir()
    (sched_dir / kaggle_dump.TEAM_HISTORY_FILE).write_bytes(
        (kaggle_dir / kaggle_dump.TEAM_HISTORY_FILE).read_bytes()
    )
    _schedule_from_logs(game_logs, "2025-26").to_csv(
        sched_dir / schedule.schedule_file_name("2025-26"), index=False
    )
    monkeypatch.setattr(model_module, "load_from_hub", fake_models)
    combined, _ = replay.replay_season("2025-26", game_logs, sched, fake_models(), "x")
    mae = replay._mae(combined[combined["in_metrics_population"]])
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "git_sha": "abc",
                "dataset": {},
                "metrics": {t: {"model": {"mae": mae[t], "n": 1}} for t in config.TARGETS},
            }
        )
    )
    out = tmp_path / "replay.json"
    args = [
        "--season",
        "2025-26",
        "--schedule-dir",
        str(sched_dir),
        "--data-dir",
        str(data_dir),
        "--metrics",
        str(metrics_path),
        "--out",
        str(out),
        "--products-dir",
        str(tmp_path / "products"),
        "--no-pull",
    ]
    assert replay.main(args) == 0
    report = json.loads(out.read_text())
    assert report["passed"] is True and report["season"] == "2025-26"
    assert "REPLAY PASSED" in capsys.readouterr().out
    assert replay.main([*args, "--tolerance", "0"]) == 0

    def refuse_upload(*args, **kwargs):
        pytest.fail("failed replay must not replace published artifacts")

    monkeypatch.setattr(replay.hf, "push_products", refuse_upload)
    metrics = json.loads(metrics_path.read_text())
    metrics["metrics"]["pts"]["model"]["mae"] += 0.05001
    metrics_path.write_text(json.dumps(metrics))
    assert replay.main([*args, "--push-products"]) == 1
    assert "skipping upload" in capsys.readouterr().out


def test_products_daily_mae_and_sample(
    game_logs: pd.DataFrame, sched: pd.DataFrame, tmp_path: Path
) -> None:
    models = fake_models()
    combined, per_date = replay.replay_season("2025-26", game_logs, sched, models, "rev-d")
    mae = replay._mae(combined[combined["in_metrics_population"]])
    metrics = {
        "git_sha": "abc",
        "dataset": {},
        "metrics": {t: {"model": {"mae": mae[t], "n": 1}} for t in config.TARGETS},
    }
    report = replay.summarize("2025-26", combined, per_date, game_logs, metrics, models, "rev-d")
    # One slated player of the last date did not play: the game's box score is in the
    # logs but the player has no row, so the actuals are missing.
    last = str(combined["date"].max())
    dnp = combined.index[combined["date"] == last][0]
    combined.loc[dnp, ["actual_pts", "actual_reb", "actual_ast", "minutes"]] = None
    combined.loc[dnp, ["resid_pts", "resid_reb", "resid_ast"]] = None
    combined.loc[dnp, ["has_actual", "in_metrics_population"]] = False
    assert bool(combined.loc[dnp, "game_ingested"]) is True
    written = replay.write_products(
        "2025-26", combined, report, models, "rev-d", tmp_path / "replay"
    )
    n_dates = combined["date"].nunique()
    assert [p.name for p in written[:3]] == ["replay.json", "daily_mae.json", f"sample_{last}.json"]
    assert all(p.parent == tmp_path / "replay" / "2025-26" for p in written[:3])
    residual_files = [p for p in written if p.parent.name == "residuals"]
    assert len(residual_files) == n_dates
    assert all(p.parent == tmp_path / "replay" / "2025-26" / "residuals" for p in residual_files)
    from nba.predict import residuals as residuals_module

    one = pd.read_parquet(residual_files[-1])
    assert list(one.columns) == list(residuals_module.RESIDUAL_COLUMNS)
    assert residual_files[-1].stem == last

    daily = json.loads(written[1].read_text())
    assert daily["season"] == "2025-26" and daily["sample_file"] == f"sample_{last}.json"
    assert daily["n_dates"] == len(daily["days"]) == combined["date"].nunique()
    assert daily["last_date"] == last
    day = daily["days"][-1]
    assert set(day) == {"date", "n", "model", "baseline_last10"}
    # The fake model returns the last-10 mean, so model and baseline MAE coincide.
    for t in config.TARGETS:
        assert day["model"][t] == pytest.approx(day["baseline_last10"][t])

    sample = json.loads(written[2].read_text())
    assert sample["date"] == last and sample["n_players"] == len(sample["rows"])
    row = next(r for r in sample["rows"] if r["has_actual"])
    assert {
        "player_name",
        "team",
        "opponent",
        "home",
        "pred_pts",
        "actual_pts",
        "minutes",
        "has_actual",
    } <= set(row)
    assert row["has_actual"] is True and isinstance(row["actual_pts"], int)
    assert json.loads(written[0].read_text())["passed"] is True

    # Per-date replay slates and their index, labelled as replay, one file per date.
    slate_files = [p for p in written if p.parent.name == "slates" and p.name != "index.json"]
    assert [p.stem for p in slate_files] == sorted(str(d) for d in combined["date"].unique())
    assert written[-1].name == "index.json" and written[-1].parent.name == "slates"
    index = json.loads(written[-1].read_text())
    assert index["kind"] == "replay" and index["season"] == "2025-26"
    assert index["n_dates"] == len(index["dates"]) == n_dates
    assert index["first_date"] == index["dates"][0]["date"] and index["latest"] == last
    by_date = {d["date"]: d for d in index["dates"]}
    for path in slate_files:
        one = json.loads(path.read_text())
        assert one["kind"] == "replay" and one["date"] == path.stem
        entry = by_date[one["date"]]
        assert entry["file"] == path.name
        assert entry["n_games"] == one["n_games"] == len(one["games"])
        assert entry["n_players"] == one["n_players"] == len(one["rows"])
        assert set(one["games"][0]) == {"game_id", "home", "away", "n_players", "n_with_actuals"}
        assert one["n_games"] == combined.loc[combined["date"] == one["date"], "game_id"].nunique()
        # The date's metrics are the daily_mae entry for that date.
        day_entry = next(x for x in daily["days"] if x["date"] == one["date"])
        assert one["metrics"]["n"] == day_entry["n"]
        assert one["metrics"]["model"] == day_entry["model"]
        assert one["metrics"]["baseline_last10"] == day_entry["baseline_last10"]
        assert one["model_revision"] == models.revision and one["dataset_revision"] == "rev-d"
    last_slate = json.loads(slate_files[-1].read_text())
    assert last_slate["n_did_not_play"] == 1
    assert last_slate["n_with_actuals"] == last_slate["n_players"] - 1
    # The did-not-play row keeps its prediction, has no actuals, and is excluded from n.
    dnp_rows = [r for r in last_slate["rows"] if r["did_not_play"]]
    assert len(dnp_rows) == 1
    assert dnp_rows[0]["has_actual"] is False and dnp_rows[0]["actual_pts"] is None
    assert dnp_rows[0]["minutes"] is None and isinstance(dnp_rows[0]["pred_pts"], float)
    assert last_slate["metrics"]["n"] == last_slate["n_players"] - 1
    assert all(r["did_not_play"] is False for r in json.loads(slate_files[0].read_text())["rows"])
    # Every game lists a home and an away team drawn from its rows.
    for g in last_slate["games"]:
        teams = {r["team"] for r in last_slate["rows"] if r["game_id"] == g["game_id"]}
        assert {g["home"], g["away"]} == teams


def test_push_products_handles_nested_replay_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from nba.storage import hf

    root = tmp_path
    (root / "replay" / "2025-26").mkdir(parents=True)
    f = root / "replay" / "2025-26" / "daily_mae.json"
    f.write_text("{}")
    seen = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_commit(self, repo_id, repo_type, operations, commit_message):
            seen.extend(op.path_in_repo for op in operations)
            return SimpleNamespace(oid="sha")

    monkeypatch.setattr(hf, "HfApi", FakeApi)
    monkeypatch.setattr(config, "HF_TOKEN", "t")
    assert hf.push_products(root, files=[f]) == "sha"
    assert seen == ["replay/2025-26/daily_mae.json"]
    with pytest.raises(ValueError, match="not inside a product folder"):
        hf.push_products(root, files=[root / "reports" / "x.json"])


def test_partial_replay_scopes_missed_rows_and_uses_unrounded_error(
    game_logs: pd.DataFrame, sched: pd.DataFrame
) -> None:
    d = sched.game_date.max().date()
    models = fake_models()
    combined, info = replay.replay_season("2025-26", game_logs, sched, models, "rev", [d])
    missed = replay.unpredicted_actual_rows(game_logs, info["season_game_ids"], combined)
    assert missed["all"] == 0
    mae = replay._mae(combined[combined.in_metrics_population])
    metrics = {"metrics": {t: {"model": {"mae": mae[t] + 0.05001, "n": 1}} for t in config.TARGETS}}
    report = replay.summarize("2025-26", combined, info, game_logs, metrics, models, "rev")
    assert not report["passed"]
    assert report["diff_vs_metrics_json"]["pts"] == pytest.approx(-0.05001)


def test_empty_replay_does_not_pass_or_crash(
    game_logs: pd.DataFrame, sched: pd.DataFrame, tmp_path: Path
) -> None:
    models = fake_models()
    combined, info = replay.replay_season("2025-26", game_logs, sched, models, "rev", [])
    metrics = {"metrics": {t: {"model": {"mae": 1.2, "n": 1}} for t in config.TARGETS}}
    report = replay.summarize("2025-26", combined, info, game_logs, metrics, models, "rev")
    assert report["n_predicted"] == 0 and not report["passed"]
    assert report["unpredicted_actual_rows"]["all"] == 0
    replay.write_products("2025-26", combined, report, models, "rev", tmp_path)
