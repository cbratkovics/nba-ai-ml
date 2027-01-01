"""Check nightly backfills against the exported facts and daily metrics before publication."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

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


def audit(root: Path, *, recent: bool = False) -> None:
    """Check archived originals against source, rolling metrics and both gold populations."""
    from nba.predict import refresh, residuals, verify_scoring

    def dates(folder: Path, suffix: str) -> set[date]:
        return {date.fromisoformat(p.stem) for p in (root / folder).glob(f"????-??-??.{suffix}")}

    # Use the latest successful run date. Today's pre-game publication is not due yet.
    through = max(dates(config.DAILY_REPORTS_DIR, "json")) - timedelta(days=1)
    first = through - timedelta(days=refresh.LOOKBACK - 1) if recent else date.min
    expected = {d for d in dates(config.PREDICTIONS_DIR, "parquet") if d <= through}
    available = dates(config.RESIDUALS_DIR, "parquet")
    metrics = root / config.PREDICTIONS_DIR / residuals.ROLLING_FILE
    rows = [json.loads(s) for s in metrics.read_text().splitlines() if s.strip()]
    lines = {date.fromisoformat(r["date"]): r for r in rows}
    if len(rows) != len(lines) or available != lines.keys() or expected != available:
        raise ValueError(
            f"Scoring dates disagree. Missing scores {sorted(expected - available)}, "
            f"unexpected scores {sorted(available - expected)}, "
            f"unpaired metrics {sorted(available ^ lines.keys())}, "
            f"duplicate metrics {len(rows) - len(lines)}"
        )
    days = sorted(d for d in expected if d >= first)
    if not days:
        return

    # Each season file and each residual window input is read at most once per pass.
    season_file = None
    cache = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for d in available:
            if d < first and (first - d).days < residuals.ROLLING_WINDOW_DAYS:
                p = root / config.RESIDUALS_DIR / f"{d}.parquet"
                (work / p.name).symlink_to(p.resolve())
        for day in days:
            pred, logs, scored, _ = verify_scoring.inputs(day)
            if logs != season_file:
                season_file = logs
                source = pd.read_parquet(root / logs).groupby("game_date")
            slate = pd.read_parquet(root / pred)
            refresh.validate_slate(day, slate)
            stamp = pd.Timestamp(day)
            daily = source.get_group(stamp) if stamp in source.groups else source.obj.iloc[:0]
            result = residuals.compute(day, slate, daily, work, cache=cache)
            cache = {
                k: v for k, v in cache.items() if (day - k).days < residuals.ROLLING_WINDOW_DAYS
            }
            actual = pd.read_parquet(root / scored)
            pd.testing.assert_frame_equal(
                actual.set_index(refresh.KEY).sort_index(),
                result.residuals.set_index(refresh.KEY).sort_index(),
                check_exact=True,
                check_dtype=False,
                obj=f"Published residuals {day}",
            )
            line = {k: v for k, v in result.line.items() if k != "generated_at"}
            if not verify_scoring.matches(lines[day], line):
                raise ValueError(f"Scoring metrics disagree with the archived forecast on {day}")
    reconcile(root, days)


def main() -> None:
    from huggingface_hub import hf_hub_download

    from nba.predict import residuals
    from nba.warehouse import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recent", action="store_true")
    parser.add_argument(
        "--staged", action="store_true", help="Read reviewed recovery metrics locally"
    )
    args = parser.parse_args()
    root = load.DEFAULT_ROOT
    if not args.staged:
        revision = json.loads((root / load.MANIFEST_FILE).read_text())["dataset_revision"]
        if not revision:
            raise ValueError("Missing pinned warehouse revision")
        name = config.PREDICTIONS_DIR / residuals.ROLLING_FILE
        source = hf_hub_download(
            config.HF_DATASET_REPO, name.as_posix(), repo_type="dataset", revision=revision
        )
        (root / name).write_bytes(Path(source).read_bytes())
    audit(root, recent=args.recent)


if __name__ == "__main__":
    main()
