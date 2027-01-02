"""Public slate analysis derived exclusively from the pinned gold export.

Prediction means and the registered paper rule never change. The 2025-26 replay
provides a fixed empirical error distribution, separate from nightly evaluation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba import config
from nba.ledger.rule import eligible

TARGETS = config.TARGETS
WIDTH = {"pts": 5, "reb": 2, "ast": 2}
HISTORY = 30
MIN_POOL = 100
VERSION = "v1"


def tier(minutes):
    return int(minutes >= 25) + int(minutes >= 32)


def calibrate(facts, logs):
    """Join pregame role features to replay rows, including short appearances."""
    replay = facts[
        (facts.run_kind == "replay") & (facts.season == config.HOLDOUT_SEASON) & facts.has_actual
    ]
    nightly = facts[facts.run_kind == "nightly"]
    if replay.empty or replay.game_date.max() >= nightly.game_date.min():
        raise ValueError("Calibration season must precede nightly evaluation")
    # Reconstruct only the two missing pregame features, using all earlier appearances.
    logs = logs[logs.game_date <= replay.game_date.max()].sort_values(["player_id", "game_date"])
    if logs.duplicated(["player_id", "game_date"]).any():
        raise ValueError("Ambiguous replay history")
    players = logs.groupby("player_id", sort=False)
    logs["prior"] = (
        players.minutes.shift()
        .groupby(logs.player_id, sort=False)
        .rolling(10, min_periods=1)
        .mean()
        .droplevel(0)
    )
    logs["gap"] = pd.to_datetime(logs.game_date) - pd.to_datetime(players.game_date.shift())
    rows = replay.merge(
        logs[["player_id", "game_id", "prior", "gap", "prior_games_season"]],
        on=["player_id", "game_id"],
        validate="1:1",
    )
    if len(rows) != len(replay):
        raise ValueError("Missing replay features")
    rows = rows[(rows.prior >= 15) & (rows.gap.dt.days <= 10) & (rows.prior_games_season >= 1)]
    pools = {}
    for role, sample in rows.groupby(rows.prior.map(tier)):
        for t in TARGETS:
            pred = sample[f"pred_{t}"]
            values = sample[f"actual_{t}"] - pred
            if len(values) < MIN_POOL or not np.isfinite(values).all():
                raise ValueError("Invalid replay calibration pool")
            pools[role, t] = {int(k): v.to_numpy() for k, v in values.groupby(pred // WIDTH[t])}
    if len(pools) != 3 * len(TARGETS):
        raise ValueError("Incomplete replay role coverage")
    return pools, len(rows)


def distribution(prediction, minutes, pools):
    """Expand symmetrically to neighboring prediction bins within this role if sparse."""
    result = {}
    for t, mu in prediction.items():
        bins = pools[tier(minutes), t]
        center = int(mu // WIDTH[t])
        by_distance = defaultdict(list)
        for k, v in bins.items():
            by_distance[abs(k - center)].append(v)
        selected = []
        for distance in sorted(by_distance):
            selected.extend(by_distance[distance])
            if sum(map(len, selected)) >= MIN_POOL:
                break
        draws = np.floor(mu + np.concatenate(selected) + 0.5).astype(int).clip(min=0)
        result[t] = np.bincount(draws).tolist()
    return result


def _number(v):
    return None if pd.isna(v) else float(v)


def _stats(row, prefix):
    return {t: float(getattr(row, f"{prefix}_{t}")) for t in TARGETS}


def _utc(ts):
    return None if pd.isna(ts) else pd.Timestamp(ts).tz_localize("UTC").isoformat()


def forecast(row):
    avg = _number(row.minutes_mean_last10)
    games = _number(row.games_played_season)
    gap = _number(row.input_staleness_days)
    return dict(
        id=int(row.player_id),
        name=row.player_name,
        team=row.team,
        opponent=row.opponent,
        game=row.game_id,
        home=row.home,
        pred=_stats(row, "pred"),
        baseline=_stats(row, "baseline_last10") if row.baseline_defined else None,
        avgMinutes=avg,
        games=games,
        rest=gap,
        tip=_utc(row.tip_off_utc),
        qualified=bool(
            eligible(games, avg, gap)[0]
            and gap >= 0
            and row.prediction_generated_at < row.tip_off_utc
        ),
    )


def scored_games(rows, logs, metrics):
    """Late box scores cannot turn an unresolved forecast into a zero or an absence."""
    # The scoring job and raw logs can advance at different times. Treat a game
    # as ingested only when the scorecard confirms it, even beyond the refresh
    # window. Any ambiguous zero-match game fails the daily totals check.
    complete = {d for d, m in metrics.items() if not m["n_missing_game_not_ingested"]}
    known = set(rows.loc[rows.has_actual | rows.game_date.isin(complete), "box_score_game_id"])
    available = set(logs.game_id)
    late = set(rows.loc[rows.game_date.isin(metrics), "box_score_game_id"]) & available - known
    if late:
        print(f"::warning::Game data available for reviewed scoring recovery: {sorted(late)}")
    return known.intersection(available)


def results(rows, known):
    for row in rows.itertuples():
        status = "no_player" if row.box_score_game_id in known else "missing_game"
        if row.has_actual:
            if status == "missing_game" or pd.isna(row.minutes):
                raise ValueError("Scored row lacks game or minutes")
            status = "scored"
        yield dict(
            **forecast(row),
            status=status,
            generated=_utc(row.prediction_generated_at),
            preTip=bool(row.prediction_generated_at < row.tip_off_utc),
            minutes=_number(row.minutes),
            actual=_stats(row, "actual") if row.has_actual else None,
            restricted=bool(row.in_metrics_population),
        )


def packed(row):
    """Positional wire format decoded by frontend/lib/slateLab.ts. Preserve full precision."""
    return [
        row[k]
        for k in (
            "id",
            "name",
            "team",
            "opponent",
            "game",
            "home",
            "avgMinutes",
            "games",
            "rest",
            "qualified",
            "tip",
            "status",
            "minutes",
            "restricted",
            "preTip",
        )
    ] + [
        [row[k][t] for t in TARGETS] if row[k] is not None else None
        for k in ("pred", "baseline", "actual")
    ]


def history(rows, metrics, known):
    """Reconcile each scorecard to the same rolling publication before enabling comparisons."""
    end = max(metrics)
    days = []
    for date, group in rows.groupby("game_date"):
        if not end - timedelta(days=HISTORY) < date <= end:
            continue
        day = list(results(group, known))
        m = metrics[date]
        observed = group[group.has_actual]
        restricted = group[group.in_metrics_population]
        if (
            len(day) != m["n_predicted"]
            or len(observed) != m["n_with_actuals"]
            or len(restricted) != m["n_restricted"]
            or sum(r["status"] == "missing_game" for r in day) != m["n_missing_game_not_ingested"]
            or sum(r["status"] == "no_player" for r in day) != m["n_missing_player_did_not_play"]
        ):
            raise ValueError(f"Coverage mismatch on {date}")
        for sub, key in ((observed, "mae"), (restricted, "mae_restricted")):
            for t in TARGETS:
                error = (sub[f"pred_{t}"] - sub[f"actual_{t}"]).abs().mean()
                if len(sub) and not np.isclose(error, m[key][t], rtol=0, atol=1e-9):
                    raise ValueError(f"MAE mismatch on {date}")
        days.append(dict(date=str(date), rows=day))
    if len(days) != metrics[end]["rolling_30d"]["days"]:
        raise ValueError("Missing daily forecast")
    return days


def profile(player, previous, pool, pools):
    observed = [r for r in previous if r["actual"] is not None]
    appearances = len(observed)
    errors = [{t: r["actual"][t] - r["pred"][t] for t in TARGETS} for r in observed]
    expected = None
    if player["avgMinutes"] is not None:
        expected = (sum(r["minutes"] for r in observed) + 5 * player["avgMinutes"]) / (
            appearances + 5
        )
    total, appeared = pool
    probability = None
    if total >= MIN_POOL:
        probability = (appearances + 5 * appeared / total) / (len(previous) + 5)
    return dict(
        **player,
        sample=len(previous),
        appearances=appearances,
        short=sum(r["minutes"] < 10 for r in observed),
        expectedMinutes=expected,
        availability=probability,
        errors=errors,
        hist=distribution(player["pred"], player["avgMinutes"], pools)
        if player["qualified"] and pools is not None
        else None,
    )


def candidates(slate, previous, known, pools):
    # The latest forecast can itself be fully scored during a schedule break.
    # Exclude its entire date, even for a player in a later time slot.
    prior = (
        previous[
            (previous.game_date < slate.game_date.iloc[0])
            & previous.box_score_game_id.isin(known)
            & (previous.prediction_generated_at < previous.tip_off_utc)
        ]
        .groupby("player_id")
        .tail(HISTORY)
    )
    cohorts = defaultdict(lambda: [0, 0])
    by_player = defaultdict(list)
    for row in results(prior, known):
        cohort = cohorts[row["qualified"]]
        cohort[0] += 1
        cohort[1] += int(row["actual"] is not None)
        by_player[row["id"]].append(row)
    players = []
    for row in slate.itertuples():
        p = forecast(row)
        players.append(
            dict(
                **profile(p, by_player[p["id"]], cohorts[p["qualified"]], pools),
                date=str(row.game_date),
                generated=_utc(row.prediction_generated_at),
            )
        )
    return players


def build(root: Path):
    gold = root / "gold"
    manifest = json.loads((gold / "_export_manifest.json").read_text())
    frames = {}
    for name in ("fct_prediction", "fct_player_game"):
        frame = pd.read_parquet(gold / f"{name}.parquet")
        records = [m for m in manifest if m["model"] == name]
        if (
            len(records) != 1
            or len(frame) != records[0]["row_count"]
            or records[0]["invocation_id"] != manifest[0]["invocation_id"]
        ):
            raise ValueError("Mismatched gold export")
        frames[name] = frame
    facts, logs = frames["fct_prediction"], frames["fct_player_game"]
    if set(facts.model_revision) != {config.MODEL_REVISION} or set(facts.feature_version) != {
        "asof_v1"
    }:
        raise ValueError("Unexpected model or feature revision")
    rows = facts[facts.run_kind == "nightly"].sort_values(["game_date", "game_id", "player_id"])
    if rows.empty or rows.duplicated(["game_date", "player_id"]).any():
        raise ValueError("Missing or ambiguous nightly slate")
    raw = (root / "predictions/rolling_metrics.json").read_text().splitlines()
    metrics = {pd.Timestamp(m["date"]).date(): m for m in map(json.loads, raw)}
    if len(metrics) != len(raw) or not metrics:
        raise ValueError("Invalid scoring history")
    known = scored_games(rows, logs, metrics)
    days = history(rows, metrics, known)
    latest = json.loads((root / "predictions/latest.json").read_text())
    date = rows.game_date.max()
    slate = rows[rows.game_date == date]
    if (
        latest["date"] != str(date)
        or latest["model_revision"] != config.MODEL_REVISION
        or {latest["dataset_revision"]} != set(slate.dataset_revision)
        or len(slate) != latest["n_players"]
        or len(slate) != len(latest["predictions"])
        or set(slate.prediction_generated_at.map(_utc)) != {latest["generated_at"]}
    ):
        raise ValueError("Gold and published slate disagree")
    lookup = {p["player_id"]: p for p in latest["predictions"]}
    for r in slate.itertuples():
        p = lookup[r.player_id]
        if (r.team, r.opponent, r.home) != (p["team"], p["opponent"], p["home"]) or any(
            abs(p[f"pred_{t}"] - getattr(r, f"pred_{t}")) > 0.00500001 for t in TARGETS
        ):
            raise ValueError("Mismatched archived player forecast")
    pools, n = calibrate(facts, logs)
    players = candidates(slate, rows[rows.game_date <= max(metrics)], known, pools)
    return dict(
        version=VERSION,
        date=str(date),
        model=config.MODEL_REVISION,
        dataset=latest["dataset_revision"],
        invocation=manifest[0]["invocation_id"],
        calibrationRows=n,
        players=players,
        days=days,
    ), pools
