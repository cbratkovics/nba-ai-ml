"""Check nightly backfills against the exported facts and daily metrics before publication."""

from datetime import date
from pathlib import Path

import pandas as pd

from nba import config
from nba.ingest.schedule import season_for_date


def _daily(rows: pd.DataFrame) -> pd.DataFrame:
    # Unlike rolling_metrics.json, the daily mart compares both models on the same rows.
    eligible = rows[rows["has_actual"] & rows["baseline_defined"]]
    metrics = []
    restricted = eligible[eligible["in_metrics_population"]]
    for population, group in [("all", eligible), ("min10", restricted)]:
        for revision, sample in group.groupby("model_revision"):
            for target in config.TARGETS:
                actual = sample[f"actual_{target}"]
                metrics.append(
                    (
                        revision,
                        population,
                        target,
                        len(sample),
                        (actual - sample[f"pred_{target}"]).abs().mean(),
                        (actual - sample[f"baseline_last10_{target}"]).abs().mean(),
                    )
                )
    return pd.DataFrame(
        metrics,
        columns=["model_revision", "population", "target", "n", "model_mae", "baseline_last10_mae"],
    )


def reconcile(root: Path, days: list[date]) -> None:
    """Fail if any requested date was skipped, duplicated, or changed in the gold exports."""
    if not days or len(set(days)) != len(days):
        raise ValueError("Expected distinct scoring dates")
    filters = [("run_kind", "==", "nightly"), ("game_date", "in", days)]
    facts = pd.read_parquet(root / "export/fct_prediction.parquet", filters=filters)
    daily = pd.read_parquet(root / "export/mart_daily_metrics.parquet", filters=filters)
    keys = ["player_id", "game_id", "model_revision"]
    baselines = {f"{t}_mean_last10": f"baseline_last10_{t}" for t in config.TARGETS}
    fields = [
        *keys,
        "dataset_revision",
        "prediction_generated_at",
        "tip_off_utc",
        "box_score_game_id",
        "has_actual",
        "in_metrics_population",
        "baseline_defined",
        "minutes",
        *baselines.values(),
    ]
    fields += [f"{prefix}_{t}" for t in config.TARGETS for prefix in ("pred", "actual")]
    for day in days:
        source = root / config.RESIDUALS_DIR / f"{day}.parquet"
        rows = pd.read_parquet(source).rename(columns=baselines)
        if (
            set(rows["date"].astype(str)) != {str(day)}
            or rows[keys].isna().any().any()
            or rows.duplicated(keys).any()
        ):
            raise ValueError(f"Invalid residuals for {day}")
        # Gold stores timezone-naive UTC. Compare both clocks to the original forecast
        # at DuckDB TIMESTAMP precision, independent of the runner's timezone.
        slate = pd.read_parquet(
            root / config.PREDICTIONS_DIR / f"{day}.parquet",
            columns=[*keys, "generated_at", "tip_off_utc"],
        ).rename(columns={"generated_at": "prediction_generated_at"})
        for clock in ("prediction_generated_at", "tip_off_utc"):
            slate[clock] = (
                pd.to_datetime(slate[clock], utc=True).dt.tz_localize(None).dt.as_unit("us")
            )
        rows = rows.drop(columns=["tip_off_utc"]).merge(slate, on=keys, how="left", validate="1:1")
        if rows["prediction_generated_at"].isna().any() or len(slate) != len(rows):
            raise ValueError(f"Missing or mismatched forecast timestamps for {day}")
        rows["box_score_game_id"] = rows["resolved_game_id"].fillna(rows["game_id"])
        rows["baseline_defined"] = rows[list(baselines.values())].notna().all(axis=1)
        fact = facts[facts["game_date"] == day]
        mart = daily[daily["game_date"] == day]
        season = season_for_date(day)
        if set(fact["season"]) != {season} or set(mart["season"]) - {season}:
            raise ValueError(f"Missing or inconsistent gold season for {day}")
        expected = _daily(rows)
        grain = ["model_revision", "population", "target"]
        try:
            pd.testing.assert_frame_equal(
                fact[fields].sort_values(keys, ignore_index=True),
                rows[fields].sort_values(keys, ignore_index=True),
                check_dtype=False,
                check_exact=True,
                obj=f"fct_prediction {day}",
            )
            pd.testing.assert_frame_equal(
                mart[expected.columns].sort_values(grain, ignore_index=True),
                expected.sort_values(grain, ignore_index=True),
                check_dtype=False,
                rtol=1e-10,
                atol=1e-12,
                obj=f"mart_daily_metrics {day}",
            )
        except AssertionError as exc:
            raise ValueError(f"Gold reconciliation failed for {day}: {exc}") from exc
        scored = rows["has_actual"].sum()
        print(f"RECONCILED {day}: {scored}/{len(rows)} scored, {len(mart)} metrics")
