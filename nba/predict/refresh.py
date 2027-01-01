"""Repair recent nightly scores without changing any archived predictions."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from nba import config
from nba.predict import residuals

# Keep within the incremental silver lookback (tested against dbt_project.yml).
LOOKBACK = config.SCORING_LOOKBACK_DAYS
KEY = ["game_id", "player_id", "model_revision"]


def validate_slate(day: date, slate: pd.DataFrame, *, pre_tip: bool = True) -> None:
    keys = ["game_id", "player_id"]
    if (
        slate.empty
        or set(slate["date"].astype(str)) != {str(day)}
        or slate[KEY].isna().any().any()
        or slate.duplicated(keys).any()
    ):
        raise ValueError(f"Invalid archived slate for {day}")
    if pre_tip:
        generated = pd.to_datetime(slate["generated_at"], utc=True)
        tip = pd.to_datetime(slate["tip_off_utc"], utc=True)
        if not (generated < tip).all():
            raise ValueError(f"Missing or late forecast timestamp for {day}")


def validate_update(
    day: date, old: pd.DataFrame, current: pd.DataFrame, reports: list[dict]
) -> int:
    """Allow new matches and only exact source-documented corrections to known outcomes."""
    before = old.set_index(KEY).sort_index()
    after = current.set_index(KEY).sort_index()
    if not before.index.is_unique or not after.index.is_unique:
        raise ValueError("Duplicate forecast keys")
    pd.testing.assert_index_equal(before.index, after.index)
    # Even pending forecasts must retain their model outputs, provenance and baselines.
    mutable = {
        "resolved_game_id",
        "game_ingested",
        "has_actual",
        "minutes",
        "in_metrics_population",
    }
    mutable.update(f"{p}_{t}" for p in ("actual", "resid") for t in config.TARGETS)
    pd.testing.assert_frame_equal(
        before.drop(columns=list(mutable)),
        after.drop(columns=list(mutable)),
        check_exact=True,
        check_dtype=False,
    )
    if (before.game_ingested & ~after.game_ingested).any():
        raise ValueError(f"Previously ingested game disappeared for {day}")
    known = before.has_actual
    expected = before[known].copy()
    actual = after[known]
    # Reports are bounded examples, not blanket approval. An absent or conflicting
    # old/new value, an unexplained minutes edit, or any lost match fails closed.
    corrections = 0
    for report in reports:
        for row in report.get("scoring_changes", report["changed_examples"]):
            if row["game_date"] != str(day):
                continue
            for target in config.TARGETS:
                if target not in row["fields"]:
                    continue
                delta = row["fields"][target]
                column = f"actual_{target}"
                selected = (expected.resolved_game_id == row["game_id"]) & (
                    expected.index.get_level_values("player_id") == row["player_id"]
                )
                if not selected.any():
                    continue
                prior = expected.loc[selected, column]
                replacement = actual.loc[selected, column]
                if prior.eq(replacement).all():
                    continue
                if prior.eq(delta["stored"]).all() and replacement.eq(delta["incoming"]).all():
                    resid = f"resid_{target}"
                    prediction = expected.loc[selected, f"pred_{target}"]
                    if not expected.loc[selected, resid].eq(prior - prediction).all():
                        raise ValueError(f"Invalid stored residual for {day}")
                    expected.loc[selected, column] = replacement
                    expected.loc[selected, resid] = replacement - prediction
                    corrections += int(selected.sum())
    pd.testing.assert_frame_equal(expected, actual, check_exact=True, check_dtype=False)
    return corrections


def read_reports(root: Path, days: list[date]) -> list[dict]:
    reports = []
    for day in days:
        report = json.loads((root / config.DAILY_REPORTS_DIR / f"{day}.json").read_text())
        if report["date"] != str(day):
            raise ValueError(f"Wrong ingest report for {day}")
        reports.append(report)
    return reports


def recent(
    root: Path, today: date, logs: pd.DataFrame, *, live: bool
) -> tuple[list[Path], list[dict]]:
    """Stage all checks before replacing any scores. Recompute windows oldest first."""
    predictions = root / config.PREDICTIONS_DIR
    scores = root / config.RESIDUALS_DIR
    metrics = predictions / residuals.ROLLING_FILE
    rows = (
        [json.loads(s) for s in metrics.read_text().splitlines() if s.strip()]
        if metrics.exists()
        else []
    )
    by_day = {date.fromisoformat(row["date"]): row for row in rows}
    if len(rows) != len(by_day) or any(d >= today for d in by_day):
        raise ValueError(
            "Duplicate or future scoring date. Use reviewed recovery for historical runs."
        )
    days = [today - timedelta(days=i) for i in range(LOOKBACK, 0, -1)]
    reports = read_reports(
        root,
        [d for d in [*days, today] if (root / config.DAILY_REPORTS_DIR / f"{d}.json").is_file()],
    )
    for d in [*days, today]:
        for path in (root / "ingest_changes").glob(f"{d}-*.json"):
            change = json.loads(path.read_text())
            if change["date"] != str(d):
                raise ValueError(f"Incorrect ingest changes for {d}")
            reports.append(change)
    updates = []
    written = []
    cache = {}
    scores.mkdir(parents=True, exist_ok=True)
    # Every earlier score needed by the first 30-day window must be present.
    start = days[0] - timedelta(days=residuals.ROLLING_WINDOW_DAYS - 1)
    with TemporaryDirectory(dir=scores) as tmp:
        work = Path(tmp)
        for offset in range((today - start).days):
            day = start + timedelta(days=offset)
            path = scores / f"{day}.parquet"
            if path.exists() != (day in by_day):
                raise ValueError(f"Incomplete residual and metrics pair for {day}")
            if day < days[0]:
                if path.exists():
                    (work / path.name).symlink_to(path.resolve())
                continue
            pred = predictions / path.name
            if not pred.exists():
                if path.exists():
                    raise ValueError(f"Missing archived forecast for {day}")
                continue
            slate = pd.read_parquet(pred)
            validate_slate(day, slate, pre_tip=live)
            daily = logs.loc[logs.game_date == pd.Timestamp(day)]
            result = residuals.compute(day, slate, daily, work, cache=cache)
            line = result.line
            corrected = 0
            matched = 0
            changed = True
            if path.exists():
                old = pd.read_parquet(path)
                corrected = validate_update(day, old, result.residuals, reports)
                matched = int(old.has_actual.sum())
                # Parquet readers may return nullable dtypes or a different row order.
                # Neither is a new score. Ignore only representational differences.
                try:
                    pd.testing.assert_frame_equal(
                        old.set_index(KEY).sort_index(),
                        result.residuals.set_index(KEY).sort_index(),
                        check_dtype=False,
                        check_exact=True,
                    )
                except AssertionError:
                    changed = True
                else:
                    changed = False
                if not changed:
                    line["generated_at"] = by_day[day]["generated_at"]
            if changed:
                written.append(path)
            if changed or line != by_day.get(day):
                updates.append(
                    {
                        "date": str(day),
                        "new_matches": line["n_with_actuals"] - matched,
                        "corrected_stats": corrected,
                        "scores_changed": changed,
                    }
                )
                by_day[day] = line
        if updates:
            text = "".join(json.dumps(by_day[d], allow_nan=False) + "\n" for d in sorted(by_day))
            for path in written:
                (work / path.name).replace(path)
            metrics.write_text(text)
            written.append(metrics)
    return written, updates
