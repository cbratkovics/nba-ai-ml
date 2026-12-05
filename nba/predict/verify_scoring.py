"""Read-only check of published scoring for a dated slate at one dataset revision."""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from nba import config
from nba.ingest.schedule import season_for_date
from nba.predict import residuals


def inputs(day: date) -> tuple[str, str, str, str]:
    return (
        f"predictions/{day}.parquet",
        f"game_logs/game_logs_{season_for_date(day)}.parquet",
        f"residuals/{day}.parquet",
        f"predictions/{residuals.ROLLING_FILE}",
    )


def history(day: date):
    for offset in range(1, residuals.ROLLING_WINDOW_DAYS):
        yield f"residuals/{day - timedelta(days=offset)}.parquet"


def matches(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            k in actual and matches(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, float):
        return type(actual) in (int, float) and math.isclose(
            actual, expected, rel_tol=1e-9, abs_tol=1e-12
        )
    return type(actual) is type(expected) and actual == expected


def verify(day: date, files: dict[str, Path]) -> dict:
    pred, logs, scored, metrics = inputs(day)
    evidence = {"date": str(day), "missing_files": [p for p in inputs(day) if p not in files]}
    if pred not in files or logs not in files:
        return dict(evidence, status="missing_inputs")
    slate = pd.read_parquet(files[pred])
    keys = ["game_id", "player_id"]
    if (
        slate.empty
        or not slate["date"].astype(str).eq(str(day)).all()
        or slate[keys].isna().any().any()
        or slate.duplicated(keys).any()
    ):
        raise ValueError("Empty, misdated or non-unique published slate")
    # Recompute from the same revision's box scores. Only temporary files are written.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in history(day):
            if name in files:
                (work / Path(name).name).symlink_to(files[name].resolve())
        result = residuals.compute(day, slate, pd.read_parquet(files[logs]), work)
    line = result.line
    evidence.update({k: line[k] for k in ("n_predicted", "n_games_predicted", "n_with_actuals")})
    if scored in files:
        expected = result.residuals.set_index(keys).sort_index()
        actual = pd.read_parquet(files[scored]).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
    if metrics in files:
        rows = [json.loads(s) for s in files[metrics].read_text().splitlines() if s.strip()]
        rows = [r for r in rows if r["date"] == str(day)]
        if len(rows) > 1:
            raise ValueError(f"Duplicate rolling metrics for {day}")
        if rows and not matches(rows[0], {k: v for k, v in line.items() if k != "generated_at"}):
            raise ValueError(f"Rolling metrics disagree with recomputed scores for {day}")
        if not rows:
            evidence["missing_metrics_date"] = str(day)
    games_scored = result.residuals.loc[result.residuals["has_actual"], "game_id"].nunique()
    evidence["games_with_actuals"] = int(games_scored)
    if games_scored < line["n_games_predicted"]:
        status = "awaiting_actuals"
    elif evidence["missing_files"] or "missing_metrics_date" in evidence:
        status = "missing_publication"
    else:
        status = "verified"
    return dict(evidence, status=status)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--revision", default="main", help="nightly products commit preferred")
    args = parser.parse_args(argv)
    repo = config.HF_DATASET_REPO
    info = HfApi(token=False).dataset_info(repo, revision=args.revision)
    if not info.sha or info.siblings is None:
        raise RuntimeError("Dataset revision or file listing unavailable")
    names = {s.rfilename for s in info.siblings}
    files = {
        p: Path(hf_hub_download(repo, p, repo_type="dataset", revision=info.sha, token=False))
        for p in (*inputs(args.date), *history(args.date))
        if p in names
    }
    result = verify(args.date, files)
    print(json.dumps(dict(result, revision=info.sha), indent=2))
    return 0 if result["status"] == "verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
