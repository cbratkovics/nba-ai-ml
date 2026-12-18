"""Historical recovery reads a verified snapshot and keeps current products independent."""

import json

import pandas as pd
import pytest

from nba import config
from nba.ledger import recommend
from nba.warehouse import load


def test_historical_slate_is_pinned_and_validated(tmp_path, monkeypatch):
    day = "2026-12-16"
    name = f"{day}.parquet"
    current = tmp_path / config.PREDICTIONS_DIR / name
    current.parent.mkdir()
    current.write_bytes(b"unchanged")
    capture = tmp_path / config.LINES_DIR / name
    capture.parent.mkdir()
    capture.touch()
    original = tmp_path / name
    frame = pd.DataFrame(
        {
            "player_id": range(396),
            "date": day,
            "game_id": "0022600001",
            "generated_at": "2026-12-16T04:36:35Z",
            "model_revision": config.MODEL_REVISION,
        }
    )
    frame.to_parquet(original)

    def read_revision(repo, *, filename, repo_type, revision, token):
        assert repo == config.HF_DATASET_REPO and repo_type == "dataset"
        assert revision == "9b50348f4391778516d5b99249ecab917e8d9e1e"
        assert filename == f"predictions/{name}"
        return original

    monkeypatch.setattr("huggingface_hub.hf_hub_download", read_revision)
    archive = tmp_path / "ledger_archive" / name
    load.stage_capture_archive(tmp_path, 1)
    assert archive.read_bytes() == original.read_bytes()
    assert current.read_bytes() == b"unchanged"
    load.stage_capture_archive(tmp_path, None)
    assert not archive.exists()
    for field, invalid in (
        ("date", "2026-12-17"),
        ("game_id", "evt-provisional"),
        ("generated_at", "2026-12-16T09:00:47Z"),
    ):
        frame.assign(**{field: invalid}).to_parquet(original)
        with pytest.raises(ValueError, match="Inconsistent pre-capture archive"):
            load.stage_capture_archive(tmp_path, 1)
        assert not archive.exists()


def test_recommendation_rows_stay_out_of_logs(tmp_path, capsys, monkeypatch):
    sample = {"decision": "under", "player_name": "Synthetic Player"}
    monkeypatch.setattr(recommend, "load_lines", lambda *a: pd.DataFrame([sample]))
    monkeypatch.setattr(recommend, "build", lambda *a: [sample])
    assert (
        recommend.main(["--date", "2026-12-16", "--root", str(tmp_path), "--no-pull", "--no-push"])
        == 0
    )
    output = capsys.readouterr().out
    assert "1 matched lines" in output and sample["player_name"] not in output
    path = tmp_path / config.RECOMMENDATIONS_DIR / "2026-12-16.json"
    assert sample["player_name"] in json.dumps(json.loads(path.read_text()))


def test_no_capture_preserves_recommendations(tmp_path):
    path = tmp_path / config.RECOMMENDATIONS_DIR / "2026-12-16.json"
    path.parent.mkdir()
    path.write_text("unchanged")
    assert recommend.main(["--date", "2026-12-16", "--root", str(tmp_path), "--no-pull"]) == 0
    assert path.read_text() == "unchanged"
