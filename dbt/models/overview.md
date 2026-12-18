{% docs __overview__ %}

# nba_dbt — analytics warehouse for the NBA stat predictor

DuckDB runs the local and CI builds. The weekly full refresh targets MotherDuck and
can fall back to a local file. The [November 29, 2026 run](https://github.com/cbratkovics/nba-ai-ml/actions/runs/46278210438)
built on MotherDuck and published gold marts to Hugging Face. The Vercel site reads
files. Nightly predictions are a separate publication with a conditional incremental build.
See [run evidence](https://github.com/cbratkovics/nba-ai-ml#run-evidence) for the distinction.

## Freshness

Daily ingest and drift generation times warn after two days and flag errors after four.
The load manifest warns after eight days. These checks are advisory and separate from
the historical evaluation. See [publication status and incidents](https://github.com/cbratkovics/nba-ai-ml/blob/main/docs/PUBLICATION.md).

## Layers

**Bronze** (`brz_*`) — typed one-to-one copies of the source files pulled by
`python -m nba.warehouse.load`: per-season game logs, nightly predictions and residuals, daily
ingest reports, nightly drift reports, the holdout-season replay residuals, and the committed reports
(`reports/metrics.json`, `reports/replay_<season>.json`, `reports/replay_all_rows_<season>.json`,
`reports/policy_<season>.json`).
Every row carries `source_file`; the game logs carry the dataset-repo revision of the load.

**Silver** (`slv_*`) — grain-enforced; the data contracts are its tests. `slv_game_logs`,
`slv_predictions` and `slv_residuals` are incremental (delete+insert with a 14-day restatement
lookback); the unique tests on `(player_id, game_id)` and `(player_id, game_id, model_revision)`
are what the writers only imply. A plausibility test warns on a box score above 70 points, 30
rebounds or 25 assists unless the `known_stat_exceptions` seed lists it with a verification.

**Intermediate** (`int_*`) — `int_ledger_quarantine` isolates the December 8, 2026 late pairs
for aggregate coverage alone. For the parity proof (ADR-0032), `int_player_game_features`
renders the model's 23 `asof_v1` features in SQL over `slv_game_logs`; `assert_int_features_match_feature_module`
compares it row for row with the Python feature module's own output over the same files
(`brz_features_asof_v1`, written by the loader) and fails on any difference above 1e-12 (the
largest observed is 2.1e-14, on the minutes means; `reports/feature_parity_asof_v1.json`).
Not exported and not on the serving path: SQL is proven equal, Python serves.

**Snapshot** (`snp_player_team`) — SCD2 history of each player's current team.

**Gold** — contracted marts: `dim_game`, `dim_team`, `dim_player_asof` (team stints, the
roster rule's as-of answer), `dim_player_current` (snapshot view), `fct_player_game` (box
scores with the population flag), `fct_prediction` (prediction, actual, errors of the model
and of the last-10 baseline), `mart_holdout_metrics` and `mart_daily_metrics` (both
populations), `mart_season_coverage` (the 1,230-game contract with declared exceptions),
`mart_restatement_lag` (observed restatement lag against the lookback), and the decision
policy: `fct_decision_policy` (v1, aliased to the plain name: the over / under / no_call
call per prediction, population and target against the last-10 mean, its bands, and its
outcome once the box score exists), `mart_policy_metrics` (coverage and hit rate at the
chosen threshold against a coin flip and the season-mean sign) and `mart_policy_sweep`
(the whole coverage curve). Thresholds come from `reports/policy_<season>.json` through
`brz_policy_report`; the policy marts are empty until that artifact exists. `mart_drift`
(one row per run date and feature) copies the nightly drift reports `drift/<date>.json`:
PSI per feature against the day-aligned reference and the run's verdict (ADR-0016 to
ADR-0018).

## Populations

In the replay evaluation marts, `min10` is the restricted sample (at
least 10 minutes and both baselines defined), `all` is every row with a box score. The model
beats the last-10 baseline on `min10` and loses to it on `all`; the marts report both. The
decision policy's calls beat both causal baselines on `min10` and lose to the season-mean
sign on `all` (ADR-0015); `mart_policy_metrics` reports both.

## How trust is established

- `assert_holdout_metrics_reconcile_to_replay_report` and
  `assert_daily_metrics_reconcile_to_all_rows_report` recompute the replay's numbers from
  the residual rows and fail on any disagreement above float noise (1e-6).
- `assert_holdout_metrics_reconcile_to_metrics_json` checks the restricted replay MAE
  against `reports/metrics.json` within 0.005 (the populations differ by the 169 rows the
  roster rule never slated; ADR-0011 records the observed gap).
- `assert_population_flag_matches_replay` proves the warehouse's history counts reproduce the
  feature module's population rule row for row.
- `assert_replay_roster_rule_reproduces_from_asof` proves the replay's team assignments
  reproduce from the stint table.
- `assert_policy_metrics_reconcile_to_policy_report` and
  `assert_policy_sweep_reconciles_to_policy_report` recompute the decision policy's hit
  rates, both baselines and every point of the coverage curve from `fct_decision_policy`
  and fail on any disagreement with `reports/policy_<season>.json` (counts exact, rates
  within 1e-6); the same tests run in pytest on fixture rows with a fixture artifact.
- Every gold model has a contract. Pull requests run a full local build. Main publishes docs to GitHub Pages.

- Repository: https://github.com/cbratkovics/nba-ai-ml
- Site: https://nba-ai-ml.vercel.app

{% enddocs %}
