"""Point-in-time ("as-of") features.

Every feature for a (player, game) row is computed from that player's games with
game_date strictly before the row's game_date. This is enforced by construction:
each statistic is shifted by one game within the player's chronologically
sorted history before any rolling or expanding aggregate is taken. No column
from the target game itself is used, except `home`, which is fixed by the
schedule before tip-off.

Features
  {stat}_mean_last{w}   rolling mean of the previous w games, for w in ROLLING_WINDOWS
                        and stat in pts, reb, ast, minutes
  {stat}_mean_season    season-to-date mean of previous games in the same season
  games_played_season   number of previous games in the same season
  days_rest             days since the previous game (NaN for the first game)
  back_to_back          1 if the previous game was yesterday
  home                  1 if the player's team is at home
  {stat}_mean_vs_opp    mean of pts/reb/ast in previous games against this opponent
"""

from __future__ import annotations

import pandas as pd

from nba import config, schema

# Version of this feature scheme. Metadata only: it names the set of 23 as-of features below
# and the rules that build them, so a prediction, residual or mart can say which feature
# module produced it. Bump when a feature is added, removed, or its formula changes; the
# published model fb427de was trained on asof_v1.
FEATURE_VERSION: str = "asof_v1"

# Statistics that get rolling and season-to-date means.
STAT_COLUMNS: tuple[str, ...] = ("pts", "reb", "ast", "minutes")
# Statistics that get a prior-games-vs-opponent mean.
VS_OPP_STATS: tuple[str, ...] = ("pts", "reb", "ast")

# Non-feature columns carried through for splitting, filtering, and targets.
ID_COLUMNS: tuple[str, ...] = ("player_id", "game_id", "game_date", "season", "team", "opponent")
TARGET_COLUMNS: tuple[str, ...] = ("minutes", "pts", "reb", "ast")


def feature_columns(windows: tuple[int, ...] = config.ROLLING_WINDOWS) -> list[str]:
    cols: list[str] = []
    for stat in STAT_COLUMNS:
        cols.extend(f"{stat}_mean_last{w}" for w in windows)
    cols.extend(f"{stat}_mean_season" for stat in STAT_COLUMNS)
    cols += ["games_played_season", "days_rest", "back_to_back", "home"]
    cols.extend(f"{stat}_mean_vs_opp" for stat in VS_OPP_STATS)
    return cols


FEATURE_COLUMNS: list[str] = feature_columns()


def _prior_means(df: pd.DataFrame, key: str, stats: tuple[str, ...]) -> pd.DataFrame:
    """Shift within each group before expanding, retaining the original row index."""
    groups = [df["player_id"], df[key]]
    prior = df.groupby(groups, sort=False)[list(stats)].shift()
    return prior.groupby(groups, sort=False).expanding().mean().droplevel([0, 1])


def build_features(
    game_logs: pd.DataFrame,
    windows: tuple[int, ...] = config.ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Return one row per input row with ID_COLUMNS, TARGET_COLUMNS, and FEATURE_COLUMNS.

    Rows with no prior history have NaN for the history-based features.
    """
    df = schema.validate(game_logs)
    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)

    # There is no tip-off order in a date-only history. Breaking a same-day tie
    # by game_id would allow one game's box score into the other's features.
    if df.duplicated(["player_id", "game_date"]).any():
        raise ValueError("multiple games for the same player and date")
    out = df[list(ID_COLUMNS) + list(TARGET_COLUMNS)].copy()

    by_player = df.groupby("player_id", sort=False)
    by_player_season = df.groupby(["player_id", "season"], sort=False)

    # Aggregate all statistics together. Avoid a Python callback per player,
    # season and opponent for every feature in training, replay and nightly runs.
    prior = by_player[list(STAT_COLUMNS)].shift().groupby(df["player_id"], sort=False)
    for w in windows:
        means = prior.rolling(w, min_periods=1).mean().droplevel(0)
        out[[f"{stat}_mean_last{w}" for stat in STAT_COLUMNS]] = means
    out[[f"{stat}_mean_season" for stat in STAT_COLUMNS]] = _prior_means(df, "season", STAT_COLUMNS)
    out["games_played_season"] = by_player_season.cumcount().astype("int64")

    days_rest = by_player["game_date"].diff().dt.days.astype("float64")
    out["days_rest"] = days_rest
    out["back_to_back"] = (days_rest == 1).astype("int64")
    out["home"] = df["home"].astype("int64")

    out[[f"{stat}_mean_vs_opp" for stat in VS_OPP_STATS]] = _prior_means(
        df, "opponent", VS_OPP_STATS
    )

    return out[list(ID_COLUMNS) + list(TARGET_COLUMNS) + feature_columns(windows)]


PENDING_COLUMNS: tuple[str, ...] = (
    "player_id",
    "player_name",
    "game_id",
    "game_date",
    "season",
    "team",
    "opponent",
    "home",
)


def features_for_pending(game_logs: pd.DataFrame, pending: pd.DataFrame) -> pd.DataFrame:
    """As-of features for games that have not been played yet.

    `pending` has one row per (player_id, game_id) with PENDING_COLUMNS. Each pending
    row is appended to the history with zeroed statistics so `build_features` can run;
    each slate date is evaluated independently so earlier placeholders never contribute
    to a later slate. Only players on the slate need their history processed.
    Returns ID_COLUMNS + FEATURE_COLUMNS for the pending rows only.
    """
    missing = [c for c in PENDING_COLUMNS if c not in pending.columns]
    if missing:
        raise KeyError(f"pending rows are missing columns: {missing}")
    history = schema.validate(game_logs)
    keys = list(schema.KEY_COLUMNS)
    filler = pd.DataFrame({c: pending[c] for c in PENDING_COLUMNS})
    for col, dtype in schema.COLUMNS.items():
        if col in filler.columns:
            continue
        filler[col] = 0.0 if dtype == "float64" else 0 if dtype == "int64" else "pending"
    filler = schema.validate(schema.coerce(filler))
    clash = filler.merge(history[keys], on=keys, how="inner")
    if not clash.empty:
        raise ValueError(f"{len(clash)} pending rows already exist in the game logs")

    columns = list(ID_COLUMNS) + FEATURE_COLUMNS
    if filler.empty:
        return pd.DataFrame(columns=columns)
    parts = []
    for day, slate in filler.groupby("game_date"):
        prior = history[
            (history["game_date"] < day) & history["player_id"].isin(slate["player_id"])
        ]
        features = build_features(pd.concat([prior, slate], ignore_index=True))
        parts.append(features.loc[features["game_date"] == day, columns])
    return pd.concat(parts).sort_values(["player_id", "game_date"]).reset_index(drop=True)
