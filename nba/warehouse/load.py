"""Load the warehouse's source files from Hugging Face into data/warehouse/.

Bronze reads files, never the Kaggle CSV: the five per-season game-log parquet files at a
pinned dataset revision, the nightly products (predictions/, residuals/, daily_reports/),
and the replay residuals for the holdout season. Every family lands under one root that the
dbt sources point at (var `warehouse_root`), and `load_manifest.json` records the revision,
file counts and load time so the warehouse can say which snapshot it was built from.

The committed reports (reports/*.json) are read by dbt in place; nothing copies them.

Usage:
    python -m nba.warehouse.load [--root data/warehouse] [--revision main|<sha>]
                                 [--season 2025-26] [--offline]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nba import config

DEFAULT_ROOT = Path("data") / "warehouse"
MANIFEST_FILE = "load_manifest.json"
# Product families copied from the dataset repo: (folder in the repo, glob inside it).
PRODUCT_FAMILIES: tuple[tuple[str, str], ...] = (
    (config.HF_PREDICTIONS_PREFIX, "*.parquet"),
    (config.HF_RESIDUALS_PREFIX, "*.parquet"),
    (config.HF_DAILY_REPORTS_PREFIX, "*.json"),
    (config.HF_DRIFT_PREFIX, "*.json"),
)


def replay_residuals_prefix(season: str) -> str:
    return f"{config.HF_REPLAY_PREFIX}/{season}/residuals"


def _count(root: Path, folder: str, pattern: str) -> int:
    d = root / folder
    return len(list(d.glob(pattern))) if d.is_dir() else 0


def write_manifest(
    root: Path, revision: str | None, season: str, loaded_at: str | None = None
) -> dict[str, Any]:
    families = {
        config.HF_DATASET_PREFIX: _count(root, config.HF_DATASET_PREFIX, "game_logs_*.parquet"),
        **{folder: _count(root, folder, pattern) for folder, pattern in PRODUCT_FAMILIES},
        replay_residuals_prefix(season): _count(root, replay_residuals_prefix(season), "*.parquet"),
        # From the private lines repo (ADR-0031); 0 without a token.
        config.LINES_DIR.as_posix(): _count(root, config.LINES_DIR.as_posix(), "*.parquet"),
        config.CAPTURES_DIR.as_posix(): _count(root, config.CAPTURES_DIR.as_posix(), "*.json"),
        # Written by the loader itself from the game logs (nba/warehouse/features.py).
        "features": _count(root, "features", "*.parquet"),
    }
    manifest = {
        "loaded_at": loaded_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_repo": config.HF_DATASET_REPO,
        "dataset_revision": revision,
        "replay_season": season,
        "model_revision": config.MODEL_REVISION,
        "model_commit": config.MODEL_COMMIT,
        "families": families,
        "root": root.as_posix(),
    }
    root.mkdir(parents=True, exist_ok=True)
    # export_gold copies the gold marts here; DuckDB's COPY does not create directories.
    (root / "export").mkdir(exist_ok=True)
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(root: Path = DEFAULT_ROOT, revision: str | None = None, season: str | None = None) -> dict:
    """Download every source family at one dataset-repo revision. Returns the manifest."""
    from huggingface_hub import HfApi, snapshot_download

    from nba.storage import hf

    season = season or config.HOLDOUT_SEASON
    api = HfApi(token=config.hf_token())
    sha = api.dataset_info(config.HF_DATASET_REPO, revision=revision).sha
    root.mkdir(parents=True, exist_ok=True)
    hf.pull_dataset(root / config.HF_DATASET_PREFIX, revision=sha)
    patterns = [f"{folder}/{pattern}" for folder, pattern in PRODUCT_FAMILIES]
    patterns.append(f"{replay_residuals_prefix(season)}/*.parquet")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            config.HF_DATASET_REPO,
            repo_type="dataset",
            revision=sha,
            allow_patterns=patterns,
            local_dir=tmp,
            token=config.hf_token(),
        )
        for folder in [f for f, _ in PRODUCT_FAMILIES] + [replay_residuals_prefix(season)]:
            src = Path(tmp) / folder
            dest = root / folder
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                for f in sorted(src.iterdir()):
                    if f.is_file():
                        shutil.copyfile(f, dest / f.name)
    n_lines = load_private_lines(root)
    stage_capture_archive(root, n_lines)
    write_features(root)
    return write_manifest(root, sha, season)


# At capture, the dataset revision printed by the pull step in Actions run 49759030153
# was exactly the first 2026-12-16 slate from run 49719412166. The second run replaced
# that date's file. Never replace the current forecast, residuals or public products.
CAPTURE_REVISION = "9b50348f4391778516d5b99249ecab917e8d9e1e"


def stage_capture_archive(root: Path, n_lines: int | None) -> None:
    """Stage only the original, independently recorded pre-capture forecast for the ledger."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    day = "2026-12-16"
    archive = root / "ledger_archive" / f"{day}.parquet"
    archive.unlink(missing_ok=True)
    if not n_lines or not (root / config.LINES_DIR / archive.name).is_file():
        return
    path = hf_hub_download(
        config.HF_DATASET_REPO,
        filename=f"{config.HF_PREDICTIONS_PREFIX}/{archive.name}",
        repo_type="dataset",
        revision=CAPTURE_REVISION,
        token=config.hf_token(),
    )
    frame = pd.read_parquet(path)
    generated = pd.to_datetime(frame["generated_at"], utc=True)
    if (
        len(frame) != 396
        or frame["player_id"].nunique() != 396
        or set(frame["date"].astype(str)) != {day}
        or set(frame["model_revision"]) != {config.MODEL_REVISION}
        or not frame["game_id"].astype(str).str.fullmatch(r"002[0-9]{7}").all()
        or generated.isna().any()
        or generated.nunique() != 1
        or not generated.iloc[0] < pd.Timestamp("2026-12-16T09:00:47Z")
    ):
        raise ValueError("Inconsistent pre-capture archive, refusing ledger substitution")
    archive.parent.mkdir(exist_ok=True)
    shutil.copyfile(path, archive)
    print(f"LOAD ledger archive: {day} at {CAPTURE_REVISION}")


def write_features(root: Path) -> int:
    """The feature module's output over the loaded game logs, for the parity proof
    (nba/warehouse/features.py, ADR-0032). Returns the row count."""
    from nba.warehouse import features

    path, n = features.write_features(root)
    print(f"LOAD features: {n} rows -> {path}")
    return n


def load_private_lines(root: Path) -> int | None:
    """Pull lines/ and captures/ from the private lines repo (ADR-0031) when a token is present;
    without one (CI, a fork) the families stay absent and bronze renders them empty and typed.
    Returns the number of line files, or None when the repo was not reachable."""
    from huggingface_hub.utils import HfHubHTTPError

    from nba.lines import store

    if not config.hf_token():
        return None
    for family in (config.LINES_DIR, config.CAPTURES_DIR):
        dest = root / family
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
    try:
        store.pull(root)
    except HfHubHTTPError as exc:  # the private repo may not exist yet
        print(
            f"LOAD lines: private repo unavailable ({exc.__class__.__name__}); families left empty"
        )
        return None
    return len(list((root / config.LINES_DIR).glob("*.parquet")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--revision", default=None, help="dataset-repo revision (default: main)")
    parser.add_argument("--season", default=config.HOLDOUT_SEASON, help="replay season to load")
    parser.add_argument(
        "--offline", action="store_true", help="only rewrite the manifest for files already present"
    )
    args = parser.parse_args(argv)
    if args.offline:
        existing = args.root / MANIFEST_FILE
        rev = json.loads(existing.read_text())["dataset_revision"] if existing.exists() else None
        if (args.root / config.HF_DATASET_PREFIX).is_dir():
            write_features(args.root)
        manifest = write_manifest(args.root, rev, args.season)
    else:
        manifest = load(args.root, args.revision, args.season)
    for family, n in manifest["families"].items():
        print(f"LOAD {family}: {n} files")
    print(f"LOAD dataset revision {manifest['dataset_revision']} -> {args.root / MANIFEST_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
