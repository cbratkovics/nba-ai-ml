"""Pipeline settings in one place.

This is the only module in the package that reads the process environment.
Everything else imports the constants and helpers defined here.

A `.env` file at the repository root is loaded first (it is git-ignored).
Variables already present in the environment win over values in the file.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

# Seasons in the dataset. The last one is held out for evaluation.
SEASONS: tuple[str, ...] = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26")
HOLDOUT_SEASON: str = "2025-26"
TRAIN_SEASONS: tuple[str, ...] = tuple(s for s in SEASONS if s != HOLDOUT_SEASON)

# Kaggle `gameType` values kept during backfill. NBA Cup (in-season tournament)
# group and knockout games count as regular-season games in official accounting;
# the dump labels them inconsistently by season, so every Cup label is kept and the
# Cup final is excluded separately in nba.ingest.kaggle_backfill.
GAME_TYPES: tuple[str, ...] = (
    "Regular Season",
    "NBA Emirates Cup",
    "Emirates NBA Cup",
    "NBA Cup",
    "in-season-knockout",
)

# Feature settings.
ROLLING_WINDOWS: tuple[int, ...] = (5, 10, 20)

# Rows where the player logged fewer minutes than this are excluded from
# training and evaluation. They still count as history for feature building.
MIN_MINUTES: float = 10.0

TARGETS: tuple[str, ...] = ("pts", "reb", "ast")

# Backfill sanity thresholds per season. Below the minimums the backfill stops;
# a season with fewer than FULL_SEASON_GAMES games only warns (known upstream gaps).
MIN_ROWS_PER_SEASON: int = 20_000
MIN_GAMES_PER_SEASON: int = 1_200
FULL_SEASON_GAMES: int = 1_230  # 30 teams x 82 games / 2

# Hugging Face repositories.
HF_DATASET_REPO: str = "cbratkovics/nba-game-logs"
HF_MODEL_REPO: str = "cbratkovics/nba-stat-predictor"
# Folder inside the dataset repo that holds the per-season Parquet files.
HF_DATASET_PREFIX: str = "game_logs"

# Kaggle dump used for the backfill and the daily incremental ingest. There is no other
# automated source: stats.nba.com is unreachable from GitHub Actions runners (see the
# probe workflow and docs/reconciliation.md), so the dataset and model cards must describe
# this dataset as both the backfill and the daily source. They are rendered from these
# constants, never typed by hand.
KAGGLE_DATASET: str = "eoinamoore/historical-nba-data-and-player-box-scores"
KAGGLE_DATASET_TITLE: str = "Historical NBA Data and Player Box Scores"
KAGGLE_DATASET_AUTHOR: str = "Eoin Moore"
KAGGLE_DATASET_VERSION: int = 515
KAGGLE_DATASET_LICENSE: str = "CC0 1.0"
# Value written to the `source` column by the daily ingest.
KAGGLE_DAILY_SOURCE: str = "kaggle_daily"
# The daily ingest re-reads rows from this many days before the newest stored game.
DAILY_LOOKBACK_DAYS: int = 7
SCORING_LOOKBACK_DAYS: int = 14
DAILY_REPORT_PATH: Path = Path("data") / "daily_report.json"
# Where the daily ingest puts the downloaded dump files (the slate reads the schedule here).
DUMP_DIR: Path = Path("data") / "dump"

# Published model used for scoring, pinned to a commit of HF_MODEL_REPO, and the git commit
# of the training code that produced it (reports/metrics.json `git_sha`). The model has one
# identity, shown everywhere as `commit 50a3b2e / HF fb427de` (see model_identity()).
MODEL_REVISION: str = "fb427de136e1d6c4b591ae30cf30488f44935182"
MODEL_COMMIT: str = "50a3b2e33b443d1db19274cea27467072ebfb3f8"
# Revision of HF_DATASET_REPO the published model was trained and evaluated on
# (reports/metrics.json `dataset.version`). The provenance report hashes every file at it.
DATASET_REVISION: str = "b20b5601de213fa8e704ebffaafd18f182ea68c3"
# Analyst-agent model on Groq, pinned from the catalogue queried on 2026-09-12: no Llama
# chat model was listed; openai/gpt-oss-120b was the largest model with verified native
# tool calls (0.53 s on a one-tool probe). Fallback if rate-limited: openai/gpt-oss-20b.
GROQ_MODEL: str = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK: str = "openai/gpt-oss-20b"
# gpt-oss models reason before answering; "low" keeps a 5-7 step loop inside the 60 s wall
# clock (medium spent ~10 s per step on 2026-03-10). Valid: low, medium, high.
GROQ_REASONING_EFFORT: str = "low"

# A player is on a team's slate if they appeared in any of the team's last N games.
ROSTER_LOOKBACK_GAMES: int = 10
# Prediction and residual products (local dirs and folders in the dataset repo).
PREDICTIONS_DIR: Path = Path("predictions")
RESIDUALS_DIR: Path = Path("residuals")
HF_PREDICTIONS_PREFIX: str = "predictions"
HF_RESIDUALS_PREFIX: str = "residuals"
# Replay products: replay/<season>/{replay.json, daily_mae.json, sample_<date>.json,
# residuals/<date>.parquet}.
REPLAY_DIR: Path = Path("replay")
HF_REPLAY_PREFIX: str = "replay"
# Daily ingest reports pushed as products so later runs can read any date.
DAILY_REPORTS_DIR: Path = Path("daily_reports")
HF_DAILY_REPORTS_PREFIX: str = "daily_reports"
# Analyst-agent briefs: brief/<date>.json, brief/<date>.trace.json, latest.json, index.json.
BRIEF_DIR: Path = Path("brief")
HF_BRIEF_PREFIX: str = "brief"
# Exported gold marts from the warehouse: gold/<mart>.parquet, gold/_export_manifest.json.
HF_GOLD_PREFIX: str = "gold"
# Decision products: decisions/<date>.json and decisions/latest.json, the directional calls
# for the slate under the committed policy (nba/decisions/decide.py).
DECISIONS_DIR: Path = Path("decisions")
HF_DECISIONS_PREFIX: str = "decisions"

# Decision policy (ADR-0001, ADR-0006, ADR-0015): a line-free directional call per
# (player, game, target) against the last-10 mean. `over` when the model's prediction exceeds
# the last-10 mean by more than the threshold, `under` when it falls short by more, else
# `no_call`. Thresholds are chosen per target and population on the holdout-season replay
# rows (in-sample) from this grid: (start, stop, step) in the target's unit.
POLICY_THRESHOLD_GRID: dict[str, tuple[float, float, float]] = {
    "pts": (0.0, 8.0, 0.25),
    "reb": (0.0, 4.0, 0.1),
    "ast": (0.0, 4.0, 0.1),
}
# The chosen threshold is the largest grid value that still calls at least this share of
# the population's rows (the strictest policy that keeps a quarter of the slate).
POLICY_MIN_COVERAGE: float = 0.25
# Residual quantiles (actual - prediction) that bound the 50% and 80% bands around a prediction.
POLICY_BAND_QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.75, 0.90)
POLICY_REPORT_TEMPLATE: str = "policy_{season}.json"

# Drift monitoring (ADR-0016 to ADR-0018): PSI per model feature between the window of games
# played before a run date and a reference built by the feature module over the training rows
# of the gold marts (population min10, TRAIN_SEASONS), decile bins. Products: drift/<date>.json.
DRIFT_DIR: Path = Path("drift")
HF_DRIFT_PREFIX: str = "drift"
DRIFT_WINDOW_DAYS: int = 14
# Seasons whose rows form the day-aligned reference: the training seasons except the first
# season in the data, whose career-long features (<stat>_mean_vs_opp) are missing for most
# rows only because no earlier season exists in the data (85% missing at its day 15 against
# 9% to 12% in every later season and in 2025-26; ADR-0017). Bin edges and the season-long
# comparison still use every training season.
DRIFT_REFERENCE_SEASONS: tuple[str, ...] = TRAIN_SEASONS[1:]
DRIFT_MIN_ROWS: int = 500
DRIFT_BINS: int = 10
# Candidate PSI thresholds swept by the calibration; the provisional one applies until
# reports/drift_calibration_<season>.json exists (then its chosen threshold does).
DRIFT_CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
DRIFT_PROVISIONAL_THRESHOLD: float = 0.20
# The rule fires (WARN uncalibrated, HOLD calibrated) when this many features are at or
# above the threshold in one window; one flagged feature is a WARN either way.
DRIFT_MIN_FEATURES: int = 3
DRIFT_REFERENCE_TEMPLATE: str = "drift_reference_{feature_version}_{model_revision}.json"
DRIFT_CALIBRATION_TEMPLATE: str = "drift_calibration_{season}.json"
# Season positions (calendar facts for 2025-26; opening and april are generic). The opening
# position is the season's first OPENING_GAME_DATES game dates; its windows are compared with
# the opening windows of the training seasons (ADR-0017).
OPENING_GAME_DATES: int = 10
ALL_STAR_RETURN_GAME_DATES: int = 7
SEASON_CALENDAR: dict[str, dict[str, tuple[str, str]]] = {
    "2025-26": {
        "cup": ("2025-10-31", "2025-12-16"),  # Emirates NBA Cup group play to the final
        "deadline_week": ("2026-02-02", "2026-02-08"),  # trade deadline Thursday 2026-02-05
        "all_star_break": ("2026-02-13", "2026-02-18"),  # no games; All-Star Game 2026-02-15
    },
}
# Consecutive nightly runs ending at the no-schedule line before a WARN with an issue
# (ADR-0018). The dump's schedule-file publish timing for 2025-26 is not recorded, so 14.
NO_SCHEDULE_STREAK_WARN: int = 14

# Paper ledger (ADR-0030): the frozen model against DraftKings points lines from The Odds API
# free plan, captured once a day at a fixed time, settled from the box scores when they arrive.
# Raw lines are private (HF_LINES_REPO); the public repo and site carry aggregates only.
HF_LINES_REPO: str = "cbratkovics/nba-lines"  # private dataset repo
ODDS_API_BASE: str = "https://api.the-odds-api.com/v4"
ODDS_SPORT: str = "basketball_nba"
ODDS_REGIONS: str = "us"
ODDS_BOOKMAKERS: tuple[str, ...] = ("draftkings",)  # Caesars is paid-only on the free plan
ODDS_MARKETS: tuple[str, ...] = ("player_points",)  # rebounds and assists only by hand
# Credit guard (nba/lines/guard.py): the free plan's monthly quota, the share never planned
# into (docs/AE_AUDIT.md §9.2), and a reserve inside the plan for a manual re-capture.
ODDS_MONTHLY_CREDITS: int = 500
ODDS_SAFETY_MARGIN: float = 0.15
ODDS_RESERVE_CREDITS: int = 50
# The scheduled snapshot (UTC; 16:00 EDT / 15:00 EST). Games that commenced before the
# snapshot are out of scope by rule and counted (ADR-0030).
CAPTURE_SNAPSHOT_UTC: str = "20:00"
# Regular-season windows per season (Eastern dates, inclusive). The capture prices only
# `basketball_nba` events whose game date falls inside the current season's window, so no
# credit is ever spent on preseason, All-Star, play-in or playoff games (ADR-0031). The end
# date is None until the league schedule is published; until then the window is open-ended
# and must be closed before the regular season ends (docs/RUNBOOK.md).
REGULAR_SEASON_WINDOWS: dict[str, tuple[str, str | None]] = {
    "2025-26": ("2025-10-21", "2026-04-12"),
    "2026-27": ("2026-10-20", None),
}
ODDS_SPORT_KEYS_IN_SCOPE: tuple[str, ...] = ("basketball_nba",)
LINES_DIR: Path = Path("lines")
CAPTURES_DIR: Path = Path("captures")
RECOMMENDATIONS_DIR: Path = Path("recommendations")
ODDS_USAGE_FILE: Path = Path("usage") / "odds_api.jsonl"

# Local paths (relative to the repo root).
DATA_DIR: Path = Path("data") / "game_logs"
MODELS_DIR: Path = Path("models")
REPORTS_DIR: Path = Path("reports")
METRICS_PATH: Path = REPORTS_DIR / "metrics.json"

# Value written to the `source` column by the Kaggle backfill.
KAGGLE_SOURCE: str = "kaggle_v515"

RANDOM_SEED: int = 42

# One LightGBM regressor per target, same settings for each.
LGBM_PARAMS: dict[str, object] = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}


# Hugging Face write token from the environment or the repo-root .env file.
HF_TOKEN: str | None = os.environ.get("HF_TOKEN") or None
# Kaggle API credentials (same sources). Only the daily ingest's download uses them.
KAGGLE_USERNAME: str | None = os.environ.get("KAGGLE_USERNAME") or None
KAGGLE_KEY: str | None = os.environ.get("KAGGLE_KEY") or None
# Groq API key for the analyst agent (free tier). Read here only.
GROQ_API_KEY: str | None = os.environ.get("GROQ_API_KEY") or None
# The Odds API key (free plan). Read here only; used by nba.lines.odds_api.
ODDS_API_KEY: str | None = os.environ.get("ODDS_API_KEY") or None


def groq_api_key() -> str | None:
    return GROQ_API_KEY


def model_identity(commit: str = MODEL_COMMIT, revision: str = MODEL_REVISION) -> str:
    """The one string that names the published model: `commit <git> / HF <revision>`."""
    return f"commit {commit[:7]} / HF {revision[:7]}"


def source_lines() -> dict[str, str]:
    """Markdown bullets describing the data sources, shared by the dataset and model cards."""
    backfill = (
        f"**Historical backfill:** {KAGGLE_DATASET_AUTHOR}, *{KAGGLE_DATASET_TITLE}*, Kaggle "
        f"(`{KAGGLE_DATASET}`), version {KAGGLE_DATASET_VERSION}, {KAGGLE_DATASET_LICENSE}. "
        "Only `PlayerStatistics.csv` and `TeamHistories.csv` are used; rows carry "
        f"`source = {KAGGLE_SOURCE}`."
    )
    daily = (
        "**Daily updates:** the nightly GitHub Actions job downloads the same Kaggle dataset. "
        f"It checks the latest {DAILY_LOOKBACK_DAYS} days of stored games and extends the scan "
        f"to cover archived forecasts in the previous {SCORING_LOOKBACK_DAYS} calendar days. "
        f"New and changed rows carry `source = {KAGGLE_DAILY_SOURCE}`. "
        "The job has no live NBA.com feed."
    )
    return {"backfill": backfill, "daily": daily}


def hf_token() -> str | None:
    """Hugging Face write token, or None when unset."""
    return HF_TOKEN
