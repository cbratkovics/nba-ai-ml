"""Push the exported gold marts (dbt run-operation export_gold) to the dataset repo.

Files land under gold/<alias>.parquet, gold/<alias>.json for the small marts the site reads
(ADR-0033), plus gold/_export_manifest.json, so a consumer can read a mart the same way it
reads every other product: by public URL at resolve/main. The analyst tools read the parquet
files (nba/agent/tools.py); the site reads the JSON files with the product files as fallback
(frontend/lib/data.ts). Nothing else in the repo is touched. Run by warehouse.yml after every
full refresh and by nightly.yml after a night that built the warehouse (ADR-0022).

Usage:
    python -m nba.warehouse.publish [--export-dir data/warehouse/export] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from nba import config
from nba.warehouse import load

DEFAULT_EXPORT_DIR = Path("data") / "warehouse" / "export"


MANIFEST_FILE = "_export_manifest.json"


# Deliberately independent of the input manifest. The dbt exposure test checks these
# against the project so a new public export requires explicit review (ADR-0031).
JSON_MARTS = frozenset(
    {
        "mart_daily_metrics",
        "mart_holdout_metrics",
        "mart_ledger",
        "mart_ledger_by_edge",
        "mart_ledger_by_side",
        "mart_ledger_coverage",
        "mart_policy_metrics",
        "mart_policy_sweep",
        "mart_restatement_lag",
        "mart_season_coverage",
    }
)
PUBLIC_MARTS = JSON_MARTS | {
    "dim_game",
    "dim_player_asof",
    "dim_team",
    "fct_decision_policy",
    "fct_player_game",
    "fct_prediction",
    "mart_drift",
}


def _rows(rows: list) -> Counter:
    # The two COPY queries can return rows in different orders. Preserve duplicate
    # multiplicity and render DuckDB dates in the same ISO form as the JSON export.
    return Counter(json.dumps(r, sort_keys=True, default=str, allow_nan=False) for r in rows)


def export_files(export_dir: Path, *, revision: str | None = None) -> list[Path]:
    """Validate one complete public export before allowing either uploader to use it."""
    manifest = export_dir / MANIFEST_FILE
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Missing or unsafe {manifest}")
    records = json.loads(manifest.read_text())
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Invalid export manifest")
    if Counter(r.get("model") for r in records) != Counter(PUBLIC_MARTS):
        raise ValueError("Expected each public gold mart exactly once")
    if revision is not None and any(r.get("dataset_revision") != revision for r in records):
        raise ValueError("Gold exports disagree with loaded dataset revision")
    for key in ("invocation_id", "target", "exported_at_utc", "code_commit"):
        value = records[0].get(key)
        if (
            not isinstance(value, str)
            or (not value and key != "code_commit")
            or any(r.get(key) != value for r in records)
        ):
            raise ValueError(f"Missing or inconsistent export {key}")

    expected = {f"{name}.parquet" for name in PUBLIC_MARTS} | {
        f"{name}.json" for name in JSON_MARTS
    }
    found = {p.name for p in export_dir.iterdir() if p.suffix in (".json", ".parquet")}
    if found != expected | {MANIFEST_FILE}:
        raise ValueError("Missing or unexpected files in gold export directory")
    files = [export_dir / name for name in sorted(expected)]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Expected regular files in gold export directory")

    for record in records:
        name = record["model"]
        parquet = export_dir / f"{name}.parquet"
        mirror = parquet.with_suffix(".json")
        # Manifest paths may be absolute or relative. Never follow one outside export_dir.
        if Path(record.get("path") or "").name != parquet.name or (
            Path(record.get("json_path") or "").name != (mirror.name if name in JSON_MARTS else "")
        ):
            raise ValueError(f"Unexpected export path for {name}")
        with pq.ParquetFile(parquet) as table:
            count = record.get("row_count")
            if type(count) is not int or table.metadata.num_rows != count:
                raise ValueError(f"Export row count mismatch for {name}")
            # Large fact tables only need a footer read. For the small site marts,
            # check every value so a stale same-count JSON file cannot slip through.
            if name in JSON_MARTS:
                rows = json.loads(mirror.read_text())
                if not isinstance(rows, list) or _rows(rows) != _rows(table.read().to_pylist()):
                    raise ValueError(f"JSON and Parquet disagree for {name}")
    return [*files, manifest]


def publish(export_dir: Path = DEFAULT_EXPORT_DIR, dry_run: bool = False) -> str | None:
    from nba.storage import hf

    if dry_run:
        for f in export_files(export_dir):
            print(f"PUBLISH would upload {config.HF_GOLD_PREFIX}/{f.name}")
        return None
    snapshot = json.loads((export_dir.parent / load.MANIFEST_FILE).read_text())
    revision = snapshot.get("dataset_revision")
    if snapshot.get("dataset_repo") != config.HF_DATASET_REPO or not revision:
        raise ValueError("Expected a pinned dataset load for gold publication")
    families = snapshot["families"]
    for family in (config.LINES_DIR, config.CAPTURES_DIR):
        if not families.get(family.as_posix()):
            raise ValueError(f"Private {family} missing, refusing to replace the published ledger")
    return hf.push_gold(export_files(export_dir, revision=revision), parent_commit=revision)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    sha = publish(args.export_dir, dry_run=args.dry_run)
    if sha:
        print(f"PUBLISH pushed gold marts to {config.HF_DATASET_REPO} at {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
