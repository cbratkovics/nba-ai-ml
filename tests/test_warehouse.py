"""The warehouse loader's manifest, the nightly build gate, and the gold publisher."""

import json
from pathlib import Path

import pandas as pd
import pytest

from nba import config
from nba.storage import local
from nba.warehouse import gate, load, publish


def test_write_manifest_counts_families(tmp_path: Path, game_logs: pd.DataFrame) -> None:
    root = tmp_path / "wh"
    local.write_per_season(game_logs, root / config.HF_DATASET_PREFIX)
    (root / "daily_reports").mkdir()
    (root / "daily_reports" / "2026-01-01.json").write_text("{}")
    manifest = load.write_manifest(root, "abc123", "2025-26")
    assert manifest["dataset_revision"] == "abc123"
    assert manifest["families"]["game_logs"] == game_logs["season"].nunique()
    assert manifest["families"]["daily_reports"] == 1
    assert manifest["families"]["predictions"] == 0
    assert manifest["model_revision"] == config.MODEL_REVISION
    assert json.loads((root / load.MANIFEST_FILE).read_text()) == manifest


def test_gate_skips_off_season_zero_row_runs() -> None:
    idle = {
        "ingest": {"counts": {"new": 0, "changed": 0, "unchanged": 1234}},
        "residuals": {"status": "no_predictions"},
        "slate": {"status": "no_games"},
    }
    assert gate.decide(idle) == (
        False,
        "no new rows, no residuals, no slate (off-season zero-row run)",
    )
    assert gate.decide(idle, force=True) == (True, "forced")
    assert gate.decide({**idle, "ingest": {"counts": {"new": 3, "changed": 1}}})[0]
    assert gate.decide({**idle, "residuals": {"n_with_actuals": 200}})[0]
    assert gate.decide({**idle, "slate": {"status": "ok"}}) == (True, "slate written")
    assert gate.decide({}) == (
        False,
        "no new rows, no residuals, no slate (off-season zero-row run)",
    )


def test_gate_cli_prints_one_line(tmp_path: Path, capsys) -> None:
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"ingest": {"counts": {"new": 0, "changed": 0}}}))
    assert gate.main(["--summary", str(p)]) == 0
    assert capsys.readouterr().out.startswith("WAREHOUSE skip:")
    assert gate.main(["--summary", str(tmp_path / "missing.json")]) == 0
    assert capsys.readouterr().out.startswith("WAREHOUSE build:")


@pytest.fixture
def export(tmp_path: Path) -> Path:
    root = tmp_path / "export"
    root.mkdir()
    _write_export(root)
    snapshot = {
        "dataset_repo": config.HF_DATASET_REPO,
        "dataset_revision": "original",
        "families": {"lines": 1, "captures": 1},
    }
    (tmp_path / load.MANIFEST_FILE).write_text(json.dumps(snapshot))
    return root


def _write_export(root: Path, target: str = "local") -> None:
    rows = [{"x": 1}, {"x": 2}]
    manifest = []
    for model in sorted(publish.PUBLIC_MARTS):
        path = root / f"{model}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        mirror = path.with_suffix(".json") if model in publish.JSON_MARTS else None
        if mirror:
            mirror.write_text(json.dumps(rows[::-1]))
        manifest.append(
            {
                "model": model,
                "row_count": len(rows),
                "path": str(path),
                "json_path": str(mirror) if mirror else None,
                "target": target,
                "dataset_revision": "original",
                "invocation_id": "one",
                "exported_at_utc": "2026-12-14T00:00:00+00:00",
                "code_commit": "",
            }
        )
    (root / publish.MANIFEST_FILE).write_text(json.dumps(manifest))
    (root / "notes.txt").write_text("unrelated")


def test_publish_dry_run_lists_marts_and_manifest(export: Path, capsys, monkeypatch) -> None:
    assert publish.publish(export, dry_run=True) is None
    out = capsys.readouterr().out
    assert f"{config.HF_GOLD_PREFIX}/fct_prediction.parquet" in out
    assert f"{config.HF_GOLD_PREFIX}/mart_holdout_metrics.json" in out
    pushed = []
    monkeypatch.setattr(
        "nba.storage.hf.push_gold",
        lambda files, *, parent_commit: pushed.append((files, parent_commit)) or "sha1",
    )
    assert publish.publish(export) == "sha1"
    files = sorted([*export.glob("*.parquet"), *export.glob("mart_*.json")])
    assert pushed == [([*files, export / publish.MANIFEST_FILE], "original")]


@pytest.mark.parametrize(
    "defect",
    [
        "missing_manifest",
        "incomplete_manifest",
        "private_file",
        "private_model",
        "mixed_runs",
        "duplicate",
        "missing_file",
        "row_count",
        "stale_json",
        "symlink",
    ],
)
def test_refuse_invalid_export(export: Path, defect, monkeypatch) -> None:
    path = export / publish.MANIFEST_FILE
    records = json.loads(path.read_text())
    mirror = export / "mart_holdout_metrics.json"
    if defect == "missing_manifest":
        path.unlink()
    elif defect == "incomplete_manifest":
        records.pop()
    elif defect == "private_file":
        (export / "fct_paper_bet.parquet").touch()
    elif defect == "private_model":
        records[0]["model"] = "fct_paper_bet"
    elif defect == "mixed_runs":
        records[0]["invocation_id"] = "other"
    elif defect == "duplicate":
        records.append(records[0])
    elif defect == "missing_file":
        mirror.unlink()
    elif defect == "row_count":
        records[0]["row_count"] += 1
    elif defect == "stale_json":
        mirror.write_text('[{"x":1},{"x":1}]')
    elif defect == "symlink":
        mirror.symlink_to(mirror.rename(export.parent / mirror.name))
    if path.exists():
        path.write_text(json.dumps(records))
    monkeypatch.setattr(
        "nba.storage.hf.push_gold", lambda *args, **kw: pytest.fail("unsafe upload")
    )
    with pytest.raises(ValueError):
        publish.publish(export)


@pytest.mark.parametrize("missing", ["lines", "captures", "revision", "wrong_revision"])
def test_live_publish_requires_matching_load_and_private_inputs(export, missing, monkeypatch):
    path = export.parent / load.MANIFEST_FILE
    snapshot = json.loads(path.read_text())
    if missing == "revision":
        snapshot["dataset_revision"] = None
    elif missing == "wrong_revision":
        snapshot["dataset_revision"] = "another"
    else:
        snapshot["families"][missing] = 0
    path.write_text(json.dumps(snapshot))
    monkeypatch.setattr(
        "nba.storage.hf.push_gold", lambda *args, **kw: pytest.fail("unsafe upload")
    )
    assert publish.publish(export, dry_run=True) is None
    with pytest.raises(ValueError, match="Private|pinned|disagree"):
        publish.publish(export)


def test_pinned_reload_uses_one_snapshot_without_stale_inputs(tmp_path, game_logs, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    root = tmp_path / "warehouse"
    stale = [
        "game_logs/game_logs_2010-11.parquet",
        "daily_reports/old.json",
        "predictions/old.parquet",
        "residuals/old.parquet",
        "drift/old.json",
        "lines/old.parquet",
        "captures/old.json",
        "ledger_archive/old.parquet",
    ]
    for name in stale:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    keep = root / "game_logs" / "notes.txt"
    keep.write_text("local notes")
    pulls = []
    families = (*load.PRODUCT_FAMILIES, ("replay/2025-26/residuals", "*.parquet"))
    names = [f"game_logs/game_logs_{s}.parquet" for s in game_logs["season"].unique()]
    names.extend(f"{family}/{glob.replace('*', 'fresh')}" for family, glob in families)
    info = SimpleNamespace(sha="pinned", siblings=[SimpleNamespace(rfilename=n) for n in names])

    def download(repo_id, *, local_dir, allow_patterns, revision, **kwargs):
        assert repo_id == config.HF_DATASET_REPO and revision == "pinned"
        pulls.append(set(allow_patterns))
        stage = Path(local_dir)
        local.write_per_season(game_logs, stage / "game_logs")
        for family, glob in families:
            assert f"{family}/{glob}" in allow_patterns
            (stage / family).mkdir(parents=True)
            (stage / family / glob.replace("*", "fresh")).touch()

    monkeypatch.setattr(config, "hf_token", lambda: None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **k: info)
    snapshot = load.load(root, revision="main", season="2025-26")
    assert len(pulls) == 1 and "game_logs/game_logs_*.parquet" in pulls[0]
    assert snapshot["families"]["daily_reports"] == snapshot["families"]["features"] == 1
    assert snapshot["families"]["lines"] == snapshot["families"]["captures"] == 0
    assert local.dataset_fingerprint(root / "game_logs") == "hf:pinned"
    assert not any((root / name).exists() for name in stale)
    assert keep.read_text() == "local notes"
    assert (root / "predictions/fresh.parquet").exists()

    # A failed reload leaves the last valid load and manifest intact.
    info.siblings.append(SimpleNamespace(rfilename="daily_reports/missing.json"))
    with pytest.raises(ValueError, match="Snapshot file mismatch in daily_reports"):
        load.load(root, season="2025-26")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: None)
    with pytest.raises(FileNotFoundError, match="No game logs"):
        load.load(root)
    assert json.loads((root / load.MANIFEST_FILE).read_text()) == snapshot
    assert (root / "predictions/fresh.parquet").exists()


@pytest.mark.parametrize("available", [True, False])
def test_private_load_keeps_only_complete_warehouse_inputs(tmp_path, monkeypatch, available):
    import httpx
    from huggingface_hub.utils import HfHubHTTPError

    from nba.lines import store

    def pull(private):
        for name in (
            "usage/log.jsonl",
            "recommendations/picks.json",
            "lines/new.parquet",
            "captures/new.json",
        ):
            (private / name).parent.mkdir()
            (private / name).touch()
        if not available:
            request = httpx.Request("GET", "https://example.org")
            raise HfHubHTTPError("offline", response=httpx.Response(503, request=request))

    monkeypatch.setattr(config, "hf_token", lambda: "test")
    monkeypatch.setattr(store, "pull", pull)
    assert load.load_private_lines(tmp_path) == (1 if available else None)
    assert (tmp_path / "lines/new.parquet").exists() == available
    assert (tmp_path / "captures/new.json").exists() == available
    assert not (tmp_path / "usage").exists()
    assert not (tmp_path / "recommendations").exists()
