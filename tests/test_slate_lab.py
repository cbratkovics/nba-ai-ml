"""Public scoring, prospective market validation, and the issue-time boundary."""

import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba import config
from nba.decisions import lab_evaluation as ev
from nba.decisions import publish_lab as pub
from nba.decisions import slate_lab as lab

DAY = "2027-01-02"
ISSUED = pd.Timestamp("2027-01-02T18:01:00Z")
STATS = dict(pts=2.0, reb=1.0, ast=3.0)


def player(i=1):
    return dict(
        id=i,
        date=DAY,
        team="ATL",
        opponent="BOS",
        home=True,
        game="game",
        generated="2027-01-02T18:00:00Z",
        tip="2027-01-02T23:30:00Z",
        qualified=True,
        hist={"pts": [40, 10, 50]},
        pred=STATS,
        avgMinutes=20,
    )


def forecast(i=1):
    row = player(i)
    del row["hist"]
    return row


def result(i=1):
    return dict(**forecast(i), preTip=True, status="scored", actual=STATS, minutes=13)


def quote(i=1):
    return dict(
        player_id=i,
        source="api",
        market="player_points",
        book="draftkings",
        game_date=DAY,
        home_team="ATL",
        away_team="BOS",
        team="ATL",
        match_method="team",
        snapshot_at_utc="2027-01-02T20:00:00Z",
        commence_time_utc="2027-01-02T23:30:00Z",
        line_last_update_utc="2027-01-02T19:59:00Z",
        line=1.0,
        over_price=-117,
        under_price=105,
    )


def test_empirical_cdf_and_sparse_bins_use_same_role():
    pools = {
        (0, "pts"): {0: np.full(60, -12.0), 1: np.full(70, 1.0), 2: np.full(60, 2.0)},
        (1, "pts"): {1: np.full(100, 0.0)},
    }
    hist = lab.distribution({"pts": 5.5}, 20, pools)["pts"]
    assert sum(hist) == 190 and hist[0] == 60 and hist[7] == 70 and hist[8] == 60
    assert lab.distribution({"pts": 5.5}, 25, pools)["pts"][6] == 100
    assert ev.over([40, 10, 50], 1) == 50 / 90
    assert ev.over([40, 10, 50], 1.5) == 0.5
    assert ev.over([96, 4], 0.5) is None
    assert ev.over([50, 49], 0.5) is None


def test_calibration_rejects_same_day_and_uses_only_prior_minutes():
    df = pd.DataFrame(
        [
            dict(run_kind="nightly", season="2026-27", game_date=DAY, has_actual=False),
            dict(run_kind="replay", season="2025-26", game_date=DAY, has_actual=True),
        ]
    )
    with pytest.raises(ValueError, match="precede"):
        lab.calibrate(df, None)
    prior = [
        dict(result(), minutes=2),
        dict(result(), actual=None, minutes=None, status="no_player"),
    ]
    p = lab.profile(forecast(), prior, (100, 80), None)
    assert p["availability"] == pytest.approx(5 / 7)
    assert p["expectedMinutes"] == pytest.approx(102 / 6)
    assert p["short"] == 1 and p["appearances"] == 1 and p["errors"] == [dict.fromkeys(STATS, 0.0)]
    assert lab.profile(forecast(), prior, (99, 80), None)["availability"] is None


def test_role_check_never_learns_from_same_date():
    first = [result(i) for i in range(100)]
    days = [dict(date=DAY, rows=first)]
    assert ev.role_check(days)["n"] == 0
    days.append(dict(date="2027-01-03", rows=[result(), dict(result(2), status="missing_game")]))
    roles = ev.role_check(days)
    assert roles["n"] == roles["presence"]["n"] == 1
    assert roles["baseline"] == 7
    assert roles["mae"] == pytest.approx(35 / 6)


def test_late_game_is_never_recoded_as_absence(capsys):
    rows = pd.DataFrame(
        dict(game_date=[DAY] * 2, has_actual=[True, False], box_score_game_id=["scored", "late"])
    )
    logs = pd.DataFrame(dict(game_id=["scored", "late"]))
    known = lab.scored_games(rows, logs, {DAY: dict(n_missing_game_not_ingested=1)})
    assert known == {"scored"}
    assert "late" in capsys.readouterr().out


def test_history_distinguishes_missing_game_no_player_and_zero():
    def row(pid, game, observed):
        return dict(
            player_id=pid,
            player_name="Example",
            game_date=date.fromisoformat(DAY),
            game_id=game,
            box_score_game_id=game,
            has_actual=observed,
            team="ATL",
            opponent="BOS",
            home=True,
            in_metrics_population=False,
            baseline_defined=False,
            minutes=1 if observed else None,
            tip_off_utc=pd.Timestamp("2027-01-02 22:00"),
            prediction_generated_at=pd.Timestamp("2027-01-02 16:00"),
            games_played_season=1,
            minutes_mean_last10=17,
            input_staleness_days=2,
            **{f"actual_{t}": 0 if observed else None for t in STATS},
            **{f"pred_{t}": 1 for t in STATS},
        )

    rows = pd.DataFrame([row(1, "a", True), row(2, "a", False), row(3, "b", False)])
    day = date.fromisoformat(DAY)
    m = dict(
        n_predicted=3,
        n_with_actuals=1,
        n_restricted=0,
        n_missing_game_not_ingested=1,
        n_missing_player_did_not_play=1,
        mae=dict.fromkeys(STATS, 1),
        rolling_30d={"days": 1},
    )
    history = lab.history(rows, {day: m}, {"a"})[0]["rows"]
    assert [r["status"] for r in history] == ["scored", "no_player", "missing_game"]
    assert lab.packed(history[0])[17] == [0, 0, 0]
    assert lab.packed(history[2])[17] is None
    m["mae"]["pts"] = 8
    with pytest.raises(ValueError, match="MAE mismatch"):
        lab.history(rows, {day: m}, {"a"})
    m["n_restricted"] = 2
    with pytest.raises(ValueError, match="Coverage mismatch"):
        lab.history(rows, {day: m}, {"a"})


@pytest.mark.parametrize(
    "change",
    [
        {"snapshot_at_utc": ISSUED.isoformat()},
        {"snapshot_at_utc": "2027-01-02T23:30:00Z"},
        {"commence_time_utc": "2027-01-02T19:59:59Z"},
        {"line_last_update_utc": "2027-01-02T20:10:00Z"},
        {"line": 1.25},
        {"over_price": -50},
        {"team": "BOS"},
        {"home_team": "CHI"},
        {"match_method": "unmatched"},
    ],
)
def test_no_credit_for_late_or_unverifiable_quotes(change):
    assert (
        ev._event(player(), ISSUED, result(), SimpleNamespace(**(quote() | change))) == "excluded"
    )


def test_real_line_report_separates_push_absence_and_unknown():
    q = SimpleNamespace(**quote())
    assert ev._event(player(), ISSUED, result(), q)[0] == pytest.approx(50 / 90)
    for status in ("no_player", "missing_game"):
        assert ev._event(player(), ISSUED, dict(result(), status=status, actual=None), q) == status
    assert ev._event(player(), ISSUED, dict(result(), actual={"pts": 1}), q) == "push"
    assert ev._event(player(), ISSUED, dict(result(), pred={"pts": 4}), q) == "excluded"
    assert ev._event(player(), ISSUED, dict(result(), game="other"), q) == "excluded"


def test_only_aggregate_real_line_report_can_leave_pipeline():
    ids = range(31)
    days = [dict(date=DAY, rows=list(map(result, ids)))]
    archives = {DAY: (ISSUED, list(map(player, ids)))}
    q = [*map(quote, ids), quote(0), dict(quote(), source="manual")]
    assert ev.prospective(days, {}, {DAY: pd.DataFrame(q)})["n"] == 0
    report = ev.prospective(days, archives, {DAY: pd.DataFrame(q)})
    assert report["n"] == 30 and report["counts"] == {"excluded": 2}
    assert report["metrics"]["brier"] == 0.198
    assert "price" not in json.dumps(report) and "player" not in json.dumps(report)
    assert ev.prospective(days, archives, {DAY: pd.DataFrame(q[:29])})["metrics"] is None


def test_retry_keeps_first_forecast_and_refuses_substitution(monkeypatch):
    def fake(root):
        return (
            dict(
                date=DAY,
                model=config.MODEL_REVISION,
                version="v1",
                dataset="abc",
                players=[dict(player(), sample=99)],
                days=[dict(date="2027-01-01", rows=[])],
            ),
            {},
        )

    monkeypatch.setattr(pub, "build", fake)
    first = pub.prepare(None, "first")
    assert set(first) == {pub.LATEST, pub.archive_path(DAY)}
    frozen = dict(player(), sample=2)
    monkeypatch.setattr(pub, "read_archives", lambda *a: {DAY: (ISSUED, [frozen])})
    retry = pub.prepare(None, "second", api=True)
    assert set(retry) == {pub.LATEST}
    assert json.loads(retry[pub.LATEST])["players"][0]["sample"] == 2
    frozen["game"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        pub.prepare(None, "third", api=True)
