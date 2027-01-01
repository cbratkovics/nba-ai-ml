"""Push and pull Parquet game logs and model files to Hugging Face Hub.

Parquet is never committed to git; the dataset repo is the source of truth.
The write token is read once, in `nba.config.hf_token()`.

Layout in the dataset repo:
    README.md                              dataset card
    game_logs/game_logs_<season>.parquet   one file per season
    predictions/<date>.parquet, latest.json, rolling_metrics.json
    residuals/<date>.parquet
    replay/<season>/replay.json, daily_mae.json, sample_<date>.json, residuals/<date>.parquet,
                    slates/<date>.json, slates/index.json
    daily_reports/<date>.json
    brief/<date>.json, <date>.trace.json, latest.json, index.json
    decisions/<date>.json, latest.json            (written only on nights with a slate)
    drift/<date>.json                             (every nightly run)
    gold/<mart>.parquet, _export_manifest.json    (nba.warehouse.publish after a dbt build)

Usage:
    python -m nba.storage.hf push-dataset [--data-dir data/game_logs] \\
        [--card data/game_logs/README.md]
    python -m nba.storage.hf pull-dataset [--data-dir data/game_logs] [--revision SHA]
    python -m nba.storage.hf push-products [--root .]
    python -m nba.storage.hf pull-products [--root .]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

from nba import config
from nba.storage import local

DATASET_CARD_FILE = "README.md"


REHEARSAL_ENV = "NBA_REHEARSAL"


def _api(require_token: bool) -> HfApi:
    token = config.hf_token()
    if require_token and os.environ.get(REHEARSAL_ENV):
        # nba.rehearsal: the nightly path runs for real but may not touch the published repos.
        raise RuntimeError(f"{REHEARSAL_ENV} is set: Hugging Face writes are disabled")
    if require_token and not token:
        raise RuntimeError("HF_TOKEN is not set; a write token is required to push")
    return HfApi(token=token)


def dataset_parquet_pattern() -> str:
    return f"{config.HF_DATASET_PREFIX}/{local.FILE_PREFIX}*.parquet"


def push_dataset(
    data_dir: Path = config.DATA_DIR,
    repo_id: str = config.HF_DATASET_REPO,
    message: str = "Update game logs",
    card_path: Path | None = None,
    files: list[Path] | None = None,
    *,
    changes: dict | None = None,
    parent_commit: str | None = None,
) -> str:
    """Upload the per-season Parquet files (and the dataset card, if given) in one commit.

    `files` restricts the upload to those Parquet files (default: every per-season file
    in data_dir). Returns the new commit sha.
    """
    files = local.list_parquet(data_dir) if files is None else list(files)
    if not files:
        raise FileNotFoundError(f"nothing to push: no Parquet files in {data_dir}")
    api = _api(require_token=True)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    operations = [
        CommitOperationAdd(
            path_in_repo=f"{config.HF_DATASET_PREFIX}/{p.name}", path_or_fileobj=str(p)
        )
        for p in files
    ]
    if card_path is not None:
        operations.append(
            CommitOperationAdd(path_in_repo=DATASET_CARD_FILE, path_or_fileobj=str(card_path))
        )
    if changes:
        # A job can fail after ingest but before scoring. Keep exact correction
        # evidence in the same commit as the revised logs, including on retries.
        if not parent_commit:
            raise ValueError("Ingest changes require a pinned parent revision")
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"ingest_changes/{changes['date']}-{parent_commit}.json",
                path_or_fileobj=json.dumps(changes, allow_nan=False).encode(),
            )
        )
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=message,
        **({"parent_commit": parent_commit} if parent_commit is not None else {}),
    )
    return info.oid


def push_dataset_card(
    card_path: Path,
    repo_id: str = config.HF_DATASET_REPO,
    message: str = "Update dataset card",
    *,
    parent_commit: str | None = None,
) -> str:
    """Upload only README.md to the dataset repo. Returns the new commit sha."""
    api = _api(require_token=True)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        parent_commit=parent_commit,
        operations=[
            CommitOperationAdd(path_in_repo=DATASET_CARD_FILE, path_or_fileobj=str(card_path))
        ],
        commit_message=message,
    )
    return info.oid


def push_model_card(
    card_path: Path, repo_id: str = config.HF_MODEL_REPO, message: str = "Update model card"
) -> str:
    """Upload only README.md to the model repo; the model files and their revision are untouched."""
    api = _api(require_token=True)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_path))],
        commit_message=message,
    )
    return info.oid


def push_gold(
    files: list[Path],
    repo_id: str = config.HF_DATASET_REPO,
    message: str = "Export gold marts",
    *,
    parent_commit: str | None = None,
) -> str:
    """Upload exported gold marts under gold/ in the dataset repo, in one commit."""
    if not files:
        raise ValueError("no files given")
    api = _api(require_token=True)
    operations = [
        CommitOperationAdd(path_in_repo=f"{config.HF_GOLD_PREFIX}/{p.name}", path_or_fileobj=str(p))
        for p in files
    ]
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=message,
        **({"parent_commit": parent_commit} if parent_commit is not None else {}),
    )
    return info.oid


def fetch_dataset_card(
    repo_id: str = config.HF_DATASET_REPO, *, revision: str | None = None
) -> str:
    """Current README.md of the dataset repo."""
    path = hf_hub_download(
        repo_id, DATASET_CARD_FILE, repo_type="dataset", revision=revision, token=config.hf_token()
    )
    return Path(path).read_text()


def pull_dataset(
    data_dir: Path = config.DATA_DIR,
    repo_id: str = config.HF_DATASET_REPO,
    revision: str | None = None,
) -> str:
    """Download the per-season Parquet files into data_dir. Returns the commit sha.

    The sha is also written to `data_dir/.hf_revision` so later runs can record
    which dataset version they used.
    """
    api = _api(require_token=False)
    info = api.dataset_info(repo_id, revision=revision)
    sha = info.sha
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=sha,
            allow_patterns=[dataset_parquet_pattern()],
            local_dir=tmp,
            token=config.hf_token(),
        )
        pulled = sorted((Path(tmp) / config.HF_DATASET_PREFIX).glob("*.parquet"))
        if not pulled:
            raise FileNotFoundError(f"no {dataset_parquet_pattern()} files in {repo_id}@{sha}")
        names = {p.name for p in pulled}
        if info.siblings is None or names != {
            Path(s.rfilename).name
            for s in info.siblings
            if fnmatch.fnmatchcase(s.rfilename, dataset_parquet_pattern())
        }:
            raise ValueError("Incomplete game-log snapshot")
        if {p.name for p in local.list_parquet(data_dir)} - names:
            raise ValueError("Local-only season files in game-log directory. Use a clean root.")
        for src in pulled:
            shutil.copyfile(src, data_dir / src.name)
    (data_dir / local.REVISION_FILE).write_text(sha + "\n")
    return sha


PRODUCT_PREFIXES: tuple[str, ...] = (
    config.HF_PREDICTIONS_PREFIX,
    config.HF_RESIDUALS_PREFIX,
    config.HF_REPLAY_PREFIX,
    config.HF_DAILY_REPORTS_PREFIX,
    "ingest_changes",
    config.HF_BRIEF_PREFIX,
    config.HF_DECISIONS_PREFIX,
    config.HF_DRIFT_PREFIX,
    config.HF_GOLD_PREFIX,  # exported marts, read by the agent tools (pushed by push_gold)
)
# Only the ingest and warehouse publishers can write these two families.
WRITABLE_PRODUCTS = tuple(
    p for p in PRODUCT_PREFIXES if p not in {config.HF_GOLD_PREFIX, "ingest_changes"}
)
PRODUCT_PATTERNS: tuple[str, ...] = tuple(f"{p}/**" for p in PRODUCT_PREFIXES)
# The per-date replay slates (replay/<season>/slates/) are read by the site only, one
# date at a time; the pipeline and the agent tools never need them, so pulls skip them.
PRODUCT_IGNORE_PATTERNS: tuple[str, ...] = (f"{config.HF_REPLAY_PREFIX}/*/slates/*",)


def push_products(
    root: Path = Path("."),
    repo_id: str = config.HF_DATASET_REPO,
    message: str = "Update predictions and residuals",
    files: list[Path] | None = None,
    *,
    parent_commit: str | None = None,
) -> str | None:
    """Upload product files from the WRITABLE_PRODUCTS folders under <root> in one commit.

    `files` restricts the upload to those paths (each must live in one of the product
    folders; the nightly passes exactly the files it wrote); by default every file in each writable
    product folder is uploaded. Returns the commit sha, or None when there is nothing to
    upload.
    """
    if files is None:
        files = [
            p
            for prefix in WRITABLE_PRODUCTS
            if (root / prefix).is_dir()
            for p in sorted((root / prefix).rglob("*"))
            if p.is_file()
        ]
    operations = []
    for path in files:
        rel = path.resolve().relative_to(root.resolve())
        if rel.parts[0] not in WRITABLE_PRODUCTS:
            raise ValueError(f"{path} is not inside a product folder {WRITABLE_PRODUCTS}")
        operations.append(
            CommitOperationAdd(path_in_repo=rel.as_posix(), path_or_fileobj=str(path))
        )
    if not operations:
        return None
    api = _api(require_token=True)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=message,
        **({"parent_commit": parent_commit} if parent_commit is not None else {}),
    )
    return info.oid


def pull_products(
    root: Path = Path("."),
    repo_id: str = config.HF_DATASET_REPO,
    revision: str | None = None,
    *,
    patterns: list[str] | None = None,
) -> str:
    """Download the product folders from the dataset repo into <root>. Returns the sha.

    Skips the per-date replay slates (PRODUCT_IGNORE_PATTERNS), which only the site reads.
    """
    api = _api(require_token=False)
    info = api.dataset_info(repo_id, revision=revision)
    sha = info.sha
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=sha,
            allow_patterns=list(PRODUCT_PATTERNS) if patterns is None else patterns,
            ignore_patterns=list(PRODUCT_IGNORE_PATTERNS),
            local_dir=tmp,
            token=config.hf_token(),
        )
        if patterns is not None:
            if not info.siblings or sha != revision:
                raise ValueError("Missing pinned nightly inventory")
            expected = {
                s.rfilename
                for s in info.siblings
                if any(fnmatch.fnmatchcase(s.rfilename, pat) for pat in patterns)
            }
            actual = {
                p.relative_to(tmp).as_posix()
                for prefix in PRODUCT_PREFIXES
                for p in (Path(tmp) / prefix).rglob("*")
                if p.is_file()
            }
            existing = {
                p.relative_to(root).as_posix()
                for pat in patterns
                for p in root.glob(pat)
                if p.is_file()
            }
            if expected != actual or existing - expected:
                raise ValueError("Incomplete or mixed nightly snapshot. Use a clean root.")
        for prefix in PRODUCT_PREFIXES:
            src_dir = Path(tmp) / prefix
            if not src_dir.is_dir():
                continue
            for src in src_dir.rglob("*"):
                if src.is_file():
                    dest = root / src.relative_to(tmp)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
    return sha


BRIEF_DATE_PATTERN = re.compile(rf"^{config.HF_BRIEF_PREFIX}/(\d{{4}}-\d{{2}}-\d{{2}})\.json$")


def list_brief_dates(repo_id: str = config.HF_DATASET_REPO) -> list[str]:
    """Every brief date published in the dataset repo, from the repo's file listing (so the
    index never depends on which files a partial pull brought down; AUDIT.md risk 8)."""
    api = _api(require_token=False)
    dates = []
    for name in api.list_repo_files(repo_id, repo_type="dataset"):
        m = BRIEF_DATE_PATTERN.match(name)
        if m:
            dates.append(m.group(1))
    return sorted(dates)


def push_model(
    files: list[Path],
    repo_id: str = config.HF_MODEL_REPO,
    message: str = "Update model",
) -> str:
    """Upload model files (and a model card) to the model repo in one commit."""
    if not files:
        raise ValueError("no files given")
    api = _api(require_token=True)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files]
    info = api.create_commit(
        repo_id=repo_id, repo_type="model", operations=operations, commit_message=message
    )
    return info.oid


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_push = sub.add_parser("push-dataset")
    p_push.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p_push.add_argument("--message", default="Update game logs")
    p_push.add_argument("--card", type=Path, default=None, help="README.md to upload too")
    p_pull = sub.add_parser("pull-dataset")
    p_pull.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p_pull.add_argument("--revision", default=None)
    p_pushp = sub.add_parser("push-products", help="upload predictions/ and residuals/")
    p_pushp.add_argument("--root", type=Path, default=Path("."))
    p_pushp.add_argument("--message", default="Update predictions and residuals")
    p_pullp = sub.add_parser("pull-products", help="download predictions/ and residuals/")
    p_pullp.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    if args.command == "push-dataset":
        print(push_dataset(args.data_dir, message=args.message, card_path=args.card))
    elif args.command == "pull-dataset":
        sha = pull_dataset(args.data_dir, revision=args.revision)
        print(f"pulled {repo_files(args.data_dir)} at {sha}")
    elif args.command == "push-products":
        sha = push_products(args.root, message=args.message)
        print(f"pushed products at {sha}" if sha else "no product files to push")
    elif args.command == "pull-products":
        print(f"pulled products at {pull_products(args.root)}")


def repo_files(data_dir: Path) -> list[str]:
    return [p.name for p in local.list_parquet(data_dir)]


if __name__ == "__main__":
    main()
