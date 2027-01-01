import numpy as np
import pandas as pd
import pytest

from nba.features import asof


def _features_for(features: pd.DataFrame, player_id: int, game_id: str) -> pd.Series:
    row = features[(features["player_id"] == player_id) & (features["game_id"] == game_id)]
    assert len(row) == 1
    return row.iloc[0][asof.FEATURE_COLUMNS]


def _pick_target(game_logs: pd.DataFrame) -> tuple[int, str, pd.Timestamp]:
    """A player's game somewhere in the middle of their history."""
    pid = int(game_logs["player_id"].iloc[0])
    history = game_logs[game_logs["player_id"] == pid].sort_values("game_date")
    row = history.iloc[len(history) // 2]
    return pid, str(row["game_id"]), row["game_date"]


def test_no_future_leakage_by_construction(game_logs: pd.DataFrame) -> None:
    """Changing the target game's own stats, or any later game, must not move its features."""
    pid, gid, gdate = _pick_target(game_logs)
    before = _features_for(asof.build_features(game_logs), pid, gid)

    perturbed = game_logs.copy()
    same_or_later = (perturbed["player_id"] == pid) & (perturbed["game_date"] >= gdate)
    assert same_or_later.sum() > 1
    for col in ("pts", "reb", "ast"):
        perturbed.loc[same_or_later, col] = perturbed.loc[same_or_later, col] + 100
    perturbed.loc[same_or_later, "minutes"] = 48.0

    after = _features_for(asof.build_features(perturbed), pid, gid)
    pd.testing.assert_series_equal(before, after, check_names=False)


def test_past_games_do_change_features(game_logs: pd.DataFrame) -> None:
    """Sanity check for the leakage test: an earlier game must influence the features."""
    pid, gid, gdate = _pick_target(game_logs)
    before = _features_for(asof.build_features(game_logs), pid, gid)

    perturbed = game_logs.copy()
    earlier = (perturbed["player_id"] == pid) & (perturbed["game_date"] < gdate)
    assert earlier.any()
    perturbed.loc[earlier, "pts"] = perturbed.loc[earlier, "pts"] + 100

    after = _features_for(asof.build_features(perturbed), pid, gid)
    assert after["pts_mean_last5"] == pytest.approx(before["pts_mean_last5"] + 100)
    assert after["reb_mean_last5"] == pytest.approx(before["reb_mean_last5"])


def test_feature_values_by_hand(game_logs: pd.DataFrame) -> None:
    features = asof.build_features(game_logs)
    pid = int(game_logs["player_id"].iloc[0])
    hist = game_logs[game_logs["player_id"] == pid].sort_values("game_date").reset_index(drop=True)
    feat = features[features["player_id"] == pid].sort_values("game_date").reset_index(drop=True)

    # First game ever: no history.
    first = feat.iloc[0]
    assert np.isnan(first["pts_mean_last5"])
    assert np.isnan(first["pts_mean_season"])
    assert np.isnan(first["days_rest"])
    assert first["games_played_season"] == 0
    assert first["back_to_back"] == 0

    # Fourth game: mean of the first three, rest days from the third.
    i = 3
    assert feat.loc[i, "pts_mean_last5"] == pytest.approx(hist.loc[:2, "pts"].mean())
    assert feat.loc[i, "pts_mean_last20"] == pytest.approx(hist.loc[:2, "pts"].mean())
    assert feat.loc[i, "minutes_mean_last10"] == pytest.approx(hist.loc[:2, "minutes"].mean())
    assert (
        feat.loc[i, "days_rest"] == (hist.loc[i, "game_date"] - hist.loc[i - 1, "game_date"]).days
    )
    assert feat.loc[i, "home"] == int(hist.loc[i, "home"])

    # Season-to-date resets at a season boundary.
    season_starts = hist.index[hist["season"] != hist["season"].shift(1)].tolist()
    second_season_first = season_starts[1]
    assert np.isnan(feat.loc[second_season_first, "pts_mean_season"])
    assert feat.loc[second_season_first, "games_played_season"] == 0
    # ... but the rolling window does not reset.
    assert not np.isnan(feat.loc[second_season_first, "pts_mean_last5"])

    # Back-to-back flag matches a one-day gap.
    b2b = feat.index[feat["days_rest"] == 1]
    assert len(b2b) > 0
    assert (feat.loc[b2b, "back_to_back"] == 1).all()

    # Prior-games-vs-opponent mean uses only earlier games against that opponent.
    j = len(hist) - 1
    opp = hist.loc[j, "opponent"]
    prior_vs = hist.loc[: j - 1]
    prior_vs = prior_vs[prior_vs["opponent"] == opp]
    if prior_vs.empty:
        assert np.isnan(feat.loc[j, "pts_mean_vs_opp"])
    else:
        assert feat.loc[j, "pts_mean_vs_opp"] == pytest.approx(prior_vs["pts"].mean())


def test_no_same_game_stat_columns_among_features() -> None:
    for col in asof.FEATURE_COLUMNS:
        assert col not in ("pts", "reb", "ast", "minutes")
    assert asof.FEATURE_COLUMNS == asof.feature_columns()
    assert len(asof.FEATURE_COLUMNS) == len(set(asof.FEATURE_COLUMNS))


def test_pending_features_equal_full_history_features(game_logs: pd.DataFrame) -> None:
    """Treating a real game as pending reproduces exactly the features the full build gives it."""
    full = asof.build_features(game_logs)
    pid, gid, _ = _pick_target(game_logs)
    target = full[(full["player_id"] == pid) & (full["game_id"] == gid)].iloc[0]
    row = game_logs[(game_logs["player_id"] == pid) & (game_logs["game_id"] == gid)].iloc[0]

    history = game_logs[~((game_logs["player_id"] == pid) & (game_logs["game_id"] == gid))]
    pending = pd.DataFrame([{c: row[c] for c in asof.PENDING_COLUMNS}])
    got = asof.features_for_pending(history, pending)
    assert len(got) == 1
    pd.testing.assert_series_equal(
        got.iloc[0][asof.FEATURE_COLUMNS].astype("float64"),
        target[asof.FEATURE_COLUMNS].astype("float64"),
        check_names=False,
    )


def test_pending_rows_do_not_see_each_other_or_their_own_zeros(game_logs: pd.DataFrame) -> None:
    last_date = game_logs["game_date"].max()
    players = game_logs.drop_duplicates("player_id").head(3)
    pending = pd.DataFrame(
        {
            "player_id": players["player_id"].to_numpy(),
            "player_name": players["player_name"].to_numpy(),
            "game_id": ["0029999901", "0029999901", "0029999902"],
            "game_date": [last_date + pd.Timedelta(days=3)] * 3,
            "season": players["season"].to_numpy(),
            "team": players["team"].to_numpy(),
            "opponent": players["opponent"].to_numpy(),
            "home": [True, False, True],
        }
    )
    got = asof.features_for_pending(game_logs, pending)
    assert len(got) == 3
    one = asof.features_for_pending(game_logs, pending.iloc[[0]])
    pd.testing.assert_series_equal(
        got.iloc[0][asof.FEATURE_COLUMNS], one.iloc[0][asof.FEATURE_COLUMNS], check_names=False
    )
    # Zero-filled pending stats never leak: the last-5 mean is a real average, not 0-diluted.
    hist = game_logs[game_logs["player_id"] == pending["player_id"].iloc[0]].sort_values(
        "game_date"
    )
    assert got.iloc[0]["pts_mean_last5"] == pytest.approx(hist.tail(5)["pts"].mean())
    assert got.iloc[0]["days_rest"] == 3.0 or got.iloc[0]["days_rest"] > 0


def test_pending_key_clash_is_an_error(game_logs: pd.DataFrame) -> None:
    row = game_logs.iloc[0]
    pending = pd.DataFrame([{c: row[c] for c in asof.PENDING_COLUMNS}])
    with pytest.raises(ValueError, match="already exist"):
        asof.features_for_pending(game_logs, pending)


def test_feature_version_is_declared() -> None:
    assert asof.FEATURE_VERSION == "asof_v1"
    assert len(asof.FEATURE_COLUMNS) == 23


def test_vectorized_means_match_the_original_formulas_exactly(game_logs: pd.DataFrame) -> None:
    shuffled = game_logs.sample(frac=1, random_state=42)
    ordered = shuffled.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    actual = asof.build_features(shuffled)
    for stat in asof.STAT_COLUMNS:
        for window in (5, 10, 20):
            expected = ordered.groupby("player_id")[stat].transform(
                lambda s, w=window: s.shift().rolling(w, min_periods=1).mean()
            )
            pd.testing.assert_series_equal(
                actual[f"{stat}_mean_last{window}"], expected, check_exact=True, check_names=False
            )
        for key, suffix in (("season", "season"), ("opponent", "vs_opp")):
            if key == "opponent" and stat not in asof.VS_OPP_STATS:
                continue
            expected = ordered.groupby(["player_id", key])[stat].transform(
                lambda s: s.shift().expanding().mean()
            )
            pd.testing.assert_series_equal(
                actual[f"{stat}_mean_{suffix}"], expected, check_exact=True, check_names=False
            )


def test_pending_dates_for_one_player_use_only_played_games(game_logs: pd.DataFrame) -> None:
    last = game_logs.sort_values("game_date").tail(1)[list(asof.PENDING_COLUMNS)]
    future = pd.concat(
        [
            last.assign(game_id=f"future-{i}", game_date=last.game_date + pd.Timedelta(days=i))
            for i in (5, 2)
        ]
    )
    batch = asof.features_for_pending(game_logs, future)
    single = asof.features_for_pending(game_logs, future.iloc[:1])
    assert batch.days_rest.tolist() == [2.0, 5.0]
    pd.testing.assert_frame_equal(batch.tail(1).reset_index(drop=True), single, check_exact=True)


def test_ambiguous_same_day_history_is_rejected(game_logs: pd.DataFrame) -> None:
    extra = game_logs.iloc[:1].assign(game_id="0000000000")
    with pytest.raises(ValueError, match="same player and date"):
        asof.build_features(pd.concat([game_logs, extra]))
