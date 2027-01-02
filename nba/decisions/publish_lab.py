"""Publish a bounded, public read model and the first issuance for each slate.

Run after gold publication, or independently to retry. Pull at one immutable
revision. Never regenerate old probability archives. A rerun refreshes corrected
outcomes and coverage only. Raw quotes stay outside public artifacts.
"""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
from huggingface_hub import CommitOperationAdd, snapshot_download

from nba import config
from nba.decisions import joint_evaluation as joint
from nba.decisions import lab_evaluation
from nba.decisions.lab_evaluation import diagnostics, prospective, role_check
from nba.decisions.slate_lab import VERSION, build, packed
from nba.lines import pair_quotes
from nba.lines.store import private_snapshot
from nba.storage import hf

PREFIX = f"lab/{VERSION}"
LATEST = f"{PREFIX}/latest.json"
INPUTS = (
    "gold/_export_manifest.json",
    "gold/fct_prediction.parquet",
    "gold/fct_player_game.parquet",
    "predictions/rolling_metrics.json",
    "predictions/latest.json",
)


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()


def archive_path(day):
    return f"{PREFIX}/archive/{day}.json"


def read_archives(api, root, revision, dates, pairs=None):
    # The server's commit timestamp is authoritative, not an application clock.
    paths = {archive_path(d): d for d in dates}
    info = api.get_paths_info(
        config.HF_DATASET_REPO,
        paths=list(paths),
        repo_type="dataset",
        revision=revision,
        expand=True,
    )
    if not info:
        return {}
    snapshot_download(
        config.HF_DATASET_REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[f.path for f in info],
        local_dir=root,
        token=config.hf_token(),
    )
    archives = {}
    for file in info:
        day = paths[file.path]
        record = json.loads((root / file.path).read_text())
        if (
            record["date"] != day
            or record["model"] != config.MODEL_REVISION
            or record["version"] != VERSION
            or not file.last_commit
            or any(p["date"] != day for p in record["players"])
            or len({p["id"] for p in record["players"]}) != len(record["players"])
        ):
            raise ValueError("Invalid probability archive")
        archives[day] = (file.last_commit.date, record["players"])
        if pairs is not None and "pairs" in record:
            pairs[day] = (file.last_commit.date, record["pairs"])
    return archives


def quotes(api, dates, snapshot=None):
    if not dates:
        return {}
    revision, available = snapshot or private_snapshot(api)
    wanted = {day: f"lines/{day}.parquet" for day in dates if f"lines/{day}.parquet" in available}
    if not wanted:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            config.HF_LINES_REPO,
            repo_type="dataset",
            revision=revision,
            allow_patterns=list(wanted.values()),
            local_dir=tmp,
            token=config.hf_token(),
        )
        return {day: pd.read_parquet(Path(tmp) / path) for day, path in wanted.items()}


def prepare(root, revision, api=None):
    data, pools = build(root)
    data["source"] = revision
    date = data["date"]
    days = {d["date"] for d in data["days"]}
    pairs = {}
    archives = read_archives(api, root, revision, days | {date}, pairs) if api else {}
    snapshot = private_snapshot(api) if api and config.hf_token() else None
    lines = quotes(api, days.intersection(archives), snapshot) if api else {}
    data["prospective"] = prospective(data["days"], archives, lines)
    if snapshot:
        data["coverage"] = lab_evaluation.coverage(api, data["days"], archives, snapshot)
    settled = {day: pairs[day] for day in days.intersection(pairs)}
    data["joint"] = dict(
        historical=joint.historical(data["days"]),
        prospective=joint.prospective(data["days"], settled),
        tickets=pair_quotes.evaluate(
            data["days"], settled, pair_quotes.read(api, settled, snapshot)
        ),
    )
    data["checks"] = diagnostics(data["days"], pools)
    data["roles"] = role_check(data["days"])
    files = {}
    if date not in archives:
        # A date can be scored by the time of a retry. Never backdate issuance.
        if date > max(days):
            archive = {
                k: data[k] for k in ("version", "date", "model", "dataset", "source", "players")
            }
            archive["pairs"] = joint.freeze(data["players"], data["days"])
            files[archive_path(date)] = encode(archive)
    else:
        # Keep the pregame estimates frozen on repeated builds of the same slate.
        original = archives[date][1]

        def identity(rows):
            return {
                r["id"]: (r["game"], r["team"], r["opponent"], r["tip"], r["pred"], r["generated"])
                for r in rows
            }

        if identity(original) != identity(data["players"]):
            raise ValueError("Slate changed after archiving. Review before republishing.")
        data["players"] = original
    for day in data["days"]:
        day["rows"] = [packed(row) for row in day["rows"]]
    files[LATEST] = encode(data)
    return files


def publish():
    api = hf._api(require_token=True)
    info = api.dataset_info(config.HF_DATASET_REPO)
    if not info.sha:
        raise ValueError("Unpinned public input")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            config.HF_DATASET_REPO,
            repo_type="dataset",
            revision=info.sha,
            allow_patterns=list(INPUTS),
            local_dir=tmp,
            token=config.hf_token(),
        )
        files = prepare(Path(tmp), info.sha, api)
        result = api.create_commit(
            repo_id=config.HF_DATASET_REPO,
            repo_type="dataset",
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()
            ],
            commit_message="Refresh reconciled nightly analysis and freeze new slate probabilities",
        )
        print(f"LAB {result.oid}: {sorted(files)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--push", action="store_true")
    option.add_argument("--offline", type=Path, help="Verify a public snapshot without publishing")
    args = parser.parse_args()
    if args.push:
        publish()
    else:
        out = prepare(args.offline, "local")
        print(f"LAB verified {len(out[LATEST])} bytes, no publication")
