"""Rescore reviewed archives in a fresh warehouse load. Never write a new forecast."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml
from huggingface_hub import CommitOperationAdd, hf_hub_download

from nba import config
from nba.predict import residuals, verify_scoring
from nba.storage import dataset_card, hf
from nba.warehouse import load, publish
from nba.warehouse.reconcile_scoring import reconcile

METRICS = config.PREDICTIONS_DIR / residuals.ROLLING_FILE


def _validate_initial_slate(day: date, slate: pd.DataFrame) -> None:
    """A missing score can only be created for an intact, pre-tip archive."""
    keys = ["game_id", "player_id"]
    if (
        slate.empty
        or set(slate["date"].astype(str)) != {str(day)}
        or slate[keys].isna().any().any()
        or slate.duplicated(keys).any()
    ):
        raise ValueError(f"Invalid archived slate for {day}")
    generated = pd.to_datetime(slate["generated_at"], utc=True)
    tip = pd.to_datetime(slate["tip_off_utc"], utc=True)
    if not (generated < tip).all():
        raise ValueError(f"Missing or late forecast timestamp for {day}")


def _previous_matches(old: pd.DataFrame, current: pd.DataFrame) -> int:
    # Never lose or silently revise a previously scored row.
    keys = ["game_id", "player_id", "model_revision"]
    before = old.set_index(keys).sort_index()
    after = current.set_index(keys).sort_index()
    if not before.index.is_unique or not after.index.is_unique:
        raise ValueError("Duplicate forecast keys")
    pd.testing.assert_index_equal(before.index, after.index)
    known = before["has_actual"]
    pd.testing.assert_frame_equal(before[known], after[known], check_exact=True, check_dtype=False)
    return int(known.sum())


def rescore(root: Path, request: dict[date, dict]) -> None:
    """Fill reviewed gaps, then update every affected rolling window in date order."""
    rdir = root / config.RESIDUALS_DIR
    path = root / METRICS
    lines = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    by_day = {date.fromisoformat(row["date"]): row for row in lines}
    archived = {date.fromisoformat(p.stem): p for p in rdir.glob("*.parquet")}
    if len(by_day) != len(lines) or by_day.keys() != archived.keys():
        raise ValueError("Missing or duplicate daily metrics or residuals")

    # Score into scratch first. A failed review must leave the loaded archive intact.
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        for day, existing in archived.items():
            if day not in request:
                (work / existing.name).symlink_to(existing.resolve())
        for day, check in sorted(request.items()):
            pred, logs, _, _ = verify_scoring.inputs(day)
            if hashlib.sha256((root / pred).read_bytes()).hexdigest() != check["forecast_sha256"]:
                raise ValueError(f"Archived forecast changed for {day}")
            slate = pd.read_parquet(root / pred)
            initial = day not in archived
            if initial:
                if not check.get("initial_matches_by_game"):
                    raise ValueError(f"Missing scoring publication not approved for {day}")
                _validate_initial_slate(day, slate)

            result = residuals.compute(day, slate, pd.read_parquet(root / logs), work)
            current, line = result.residuals, result.line
            if initial:
                counts = current.groupby("game_id")["has_actual"].sum().to_dict()
                if counts != check["initial_matches_by_game"] or not all(counts.values()):
                    raise ValueError(f"Box score matches disagree with review for {day}")
                previous = 0
            else:
                previous = _previous_matches(pd.read_parquet(archived[day]), current)
            if line["n_with_actuals"] < check["min_scored"]:
                raise ValueError(f"Fewer matches than reviewed for {day}")
            added = line["n_with_actuals"] - previous
            print(f"{result.message}, newly scored={added}")
            if not initial and not added:
                line["generated_at"] = by_day[day]["generated_at"]
            by_day[day] = line

        for day, row in by_day.items():
            if day not in request and any(
                0 < (day - start).days < residuals.ROLLING_WINDOW_DAYS for start in request
            ):
                row["rolling_30d"] = residuals.rolling_mae(work, day)
        updated = "".join(json.dumps(by_day[d], allow_nan=False) + "\n" for d in sorted(by_day))
        for day in request:
            name = f"{day}.parquet"
            (work / name).replace(rdir / name)
        path.write_text(updated)


def stage(root: Path, revision: str, request: dict[date, dict]) -> None:
    # The warehouse loader already fetched the parquets at this exact revision.
    for name in (METRICS, Path(hf.DATASET_CARD_FILE)):
        src = hf_hub_download(
            config.HF_DATASET_REPO, name.as_posix(), repo_type="dataset", revision=revision
        )
        (root / name).write_text(Path(src).read_text())
    rescore(root, request)
    card = root / hf.DATASET_CARD_FILE
    card.write_text(dataset_card.configure_viewer(card.read_text()))


def check_and_publish(root: Path, revision: str, days: list[date], *, push: bool) -> None:
    files = {
        name: root / name
        for day in days
        for name in (*verify_scoring.inputs(day), *verify_scoring.history(day))
        if (root / name).is_file()
    }
    for day in days:
        check = verify_scoring.verify(day, files)
        if check["missing_files"] or "missing_metrics_date" in check:
            raise ValueError(f"Incomplete scoring publication for {day}")
        print(json.dumps(check))
    reconcile(root, days)
    if not push:
        return
    # Only dbt's public exports, the reviewed dates, rolling metrics and the card.
    # A concurrent update to the Hub aborts the entire commit.
    exports = root / "export"
    manifest = json.loads((exports / publish.MANIFEST_FILE).read_text())
    if not manifest or any(m["target"] != "motherduck" for m in manifest):
        raise ValueError("Refusing to publish a local rebuild")
    paths = [
        METRICS,
        Path(hf.DATASET_CARD_FILE),
        *(config.RESIDUALS_DIR / f"{d}.parquet" for d in days),
    ]
    updates = {p.as_posix(): root / p for p in paths}
    updates.update({f"{config.HF_GOLD_PREFIX}/{p.name}": p for p in publish.export_files(exports)})
    result = hf._api(require_token=True).create_commit(
        repo_id=config.HF_DATASET_REPO,
        repo_type="dataset",
        parent_commit=revision,
        operations=[
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
            for name, path in updates.items()
        ],
        commit_message="Recover archived scores, refresh rolling and gold metrics, scope viewer",
    )
    print(f"PUBLISH recovered scores and gold at {result.oid} from {revision}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "check", "publish"])
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = {
        date.fromisoformat(k): v for k, v in yaml.safe_load(args.request.read_text()).items()
    }
    root = load.DEFAULT_ROOT
    manifest = json.loads((root / load.MANIFEST_FILE).read_text())
    revision = manifest["dataset_revision"]
    if not revision or not request:
        raise ValueError("Expected a pinned load and at least one reviewed date")
    if args.action == "publish" and not manifest["families"].get(config.LINES_DIR.as_posix()):
        raise ValueError("Private lines missing, refusing to replace the published ledger")
    if args.action == "stage":
        stage(root, revision, request)
    else:
        check_and_publish(root, revision, sorted(request), push=args.action == "publish")


if __name__ == "__main__":
    main()
