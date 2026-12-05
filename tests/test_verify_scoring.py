import json

import pandas as pd
import pytest

from nba.predict import residuals
from nba.predict.verify_scoring import inputs, verify
from tests.test_residuals import _predictions_from_actuals


def test_verified_requires_dated_publication_and_actuals(game_logs, tmp_path):
    dates = sorted(game_logs.game_date.unique())
    day = pd.Timestamp(dates[5]).date()
    pred, logs, scored, metrics = inputs(day)
    files = {p: tmp_path / p for p in (pred, logs, scored, metrics)}
    for path in files.values():
        path.parent.mkdir(exist_ok=True)
    slate = _predictions_from_actuals(game_logs, pd.Timestamp(day))
    slate.to_parquet(files[pred])
    prior = game_logs[game_logs.game_date < pd.Timestamp(day)]
    prior.to_parquet(files[logs])
    sources = {p: files[p] for p in (pred, logs)}
    assert verify(day, sources)["status"] == "awaiting_actuals"
    # Partial game coverage cannot close recovery either.
    game_logs[game_logs.game_id != slate.game_id.iloc[0]].to_parquet(files[logs])
    assert verify(day, sources)["status"] == "awaiting_actuals"
    game_logs.to_parquet(files[logs])
    assert verify(day, sources)["status"] == "missing_publication"

    for stamp in (pd.Timestamp(dates[4]), pd.Timestamp(day)):
        result = residuals.compute(
            stamp.date(),
            _predictions_from_actuals(game_logs, stamp),
            game_logs,
            files[scored].parent,
        )
        residuals.append_rolling_line(files[metrics].parent, result.line)
        name = f"residuals/{stamp.date()}.parquet"
        files[name] = tmp_path / name
    assert verify(day, files)["status"] == "verified"

    saved = files[metrics].read_text()
    rows = [json.loads(s) for s in saved.splitlines()]
    rows[-1]["rolling_30d"]["n"] += 1
    files[metrics].write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Rolling metrics disagree"):
        verify(day, files)
    files[metrics].write_text(saved.splitlines()[0] + "\n")
    assert verify(day, files)["status"] == "missing_publication"
    files[metrics].write_text(saved)
    corrupted = pd.read_parquet(files[scored])
    corrupted.loc[0, "actual_pts"] += 1
    corrupted.to_parquet(files[scored])
    with pytest.raises(AssertionError):
        verify(day, files)
