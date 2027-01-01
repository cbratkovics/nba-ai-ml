from datetime import date

import pandas as pd
import pytest

from nba import config
from nba.warehouse.reconcile_scoring import reconcile

DAY = date(2026, 12, 10)


@pytest.fixture
def staged(tmp_path):
    (tmp_path / "predictions").mkdir()
    (tmp_path / "residuals").mkdir()
    (tmp_path / "export").mkdir()
    # Three scored forecasts, two with all baselines, one in the restricted population.
    rows = pd.DataFrame(
        {
            "date": str(DAY),
            "player_id": [1, 2, 3, 4],
            "game_id": ["game", "game", "game", "missing"],
            "resolved_game_id": ["box", "box", "box", None],
            "model_revision": "model",
            "dataset_revision": "source",
            "tip_off_utc": pd.Timestamp("2026-12-11T00:00:00Z"),
            "minutes": [20.0, 5.0, 21.0, None],
            "has_actual": [True, True, True, False],
            "in_metrics_population": [True, False, False, False],
        }
    )
    for target in config.TARGETS:
        rows[f"pred_{target}"] = 6.0
        rows[f"actual_{target}"] = [4.0, 10.0, 30.0, None]
        rows[f"{target}_mean_last10"] = 5.0
    rows.loc[2, "ast_mean_last10"] = None
    rows.to_parquet(tmp_path / f"residuals/{DAY}.parquet", index=False)

    slate = rows[["player_id", "game_id", "model_revision", "tip_off_utc"]].copy()
    slate["generated_at"] = "2026-12-10T17:00:00-05:00"
    slate.to_parquet(tmp_path / f"predictions/{DAY}.parquet", index=False)

    labels = {"game_date": DAY, "season": "2026-27", "run_kind": "nightly"}
    facts = rows.rename(
        columns={f"{t}_mean_last10": f"baseline_last10_{t}" for t in config.TARGETS}
    )
    facts = facts.assign(
        **labels,
        prediction_generated_at=pd.Timestamp("2026-12-10T22:00:00"),
        tip_off_utc=pd.Timestamp("2026-12-11T00:00:00"),
        box_score_game_id=["box", "box", "box", "missing"],
        baseline_defined=[True, True, False, True],
    )
    daily = pd.DataFrame(
        [
            dict(
                **labels,
                model_revision="model",
                population=p,
                target=t,
                n=n,
                model_mae=model,
                baseline_last10_mae=baseline,
            )
            for p, n, model, baseline in [("all", 2, 3.0, 3.0), ("min10", 1, 2.0, 1.0)]
            for t in config.TARGETS
        ]
    )
    for name, frame in [("fct_prediction", facts), ("mart_daily_metrics", daily)]:
        combined = pd.concat([frame.iloc[::-1], frame.assign(run_kind="replay")])
        combined.to_parquet(tmp_path / f"export/{name}.parquet", index=False)
    return tmp_path


def test_reconciles_matched_populations_and_pending_game(staged, capsys):
    reconcile(staged, [DAY])
    assert "3/4 scored, 6 metrics" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("name", "column", "value"),
    [
        ("fct_prediction", "player_id", 1),
        ("fct_prediction", "pred_pts", 7.0),
        ("fct_prediction", "tip_off_utc", pd.Timestamp("2026-12-10T19:00:00")),
        ("fct_prediction", "prediction_generated_at", pd.Timestamp("2026-12-10T17:00:00")),
        ("fct_prediction", "actual_reb", 3.0),
        ("fct_prediction", "model_revision", "stale"),
        ("mart_daily_metrics", "n", 99),
        ("mart_daily_metrics", "model_mae", 8.0),
        ("mart_daily_metrics", "baseline_last10_mae", 9.0),
        ("mart_daily_metrics", "run_kind", "replay"),
    ],
)
def test_rejects_inconsistent_exports(staged, name, column, value):
    path = staged / f"export/{name}.parquet"
    frame = pd.read_parquet(path)
    frame.loc[1, column] = value
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Gold reconciliation"):
        reconcile(staged, [DAY])
