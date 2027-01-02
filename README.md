# NBA Stat Predictor

A frozen LightGBM model predicts NBA points, rebounds and assists from prior games. A dbt warehouse reconciles historical replay metrics against committed reports. The Vercel site reads published files, so visitors can inspect the historical evaluation even when a nightly prediction is missing.

[![CI](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/ci.yml)
[![Nightly](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/nightly.yml/badge.svg)](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/nightly.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-lightgrey)](pyproject.toml)

[Publication status](https://nba-ai-ml.vercel.app/#publication) · [Incident history](docs/PUBLICATION.md) · [dbt docs](https://cbratkovics.github.io/nba-ai-ml/) · [Live site](https://nba-ai-ml.vercel.app) · [Evaluation](https://nba-ai-ml.vercel.app/ledger)

[Compare fantasy players](https://nba-ai-ml.vercel.app/compare) · [Check predicted vs actual](https://nba-ai-ml.vercel.app/predictions#results) · [Evaluate parlay legs](https://nba-ai-ml.vercel.app/legs) · [Methods and limitations](docs/slate-analysis.md)

The fantasy tool compares scoring weights, expected minutes, recent misses and manually verified player status. The leg tool compares a line against both quoted sides and lets you enter a combined ticket price. The scorecard separates historical simulation, forecasts archived before tipoff and paper returns at recorded prices. There is no automated injury feed or established betting advantage.

```mermaid
flowchart LR
    S["Sources<br/>HF dataset files · committed reports · private lines"] --> B["Bronze<br/>16 typed copies"]
    B --> V["Silver<br/>6 grain-enforced, incremental"]
    V --> I["Intermediate<br/>23 features in SQL and ledger quarantine"]
    M["Python feature module<br/>asof_v1, the one that serves"] -.parity proof.- I
    V --> G["Gold<br/>19 contracted marts"]
    G --> E["Exposures<br/>8 site pages · agent · HF gold/ export · analyses · private ledger view"]
```

**What it found.** LightGBM had lower mean absolute error than the last-10 mean on the restricted 2025-26 holdout. The last-10 mean won on all three targets across the broader replay. Actual minutes are unknown before tip-off, so the restricted result alone cannot justify a pregame choice.

**How trust is established**

- **Contracts** on every gold model and the silver table all of them read. [→](#contracts)
- **Reconciliation**: marts recompute the replay and match its reports to float noise, and `metrics.json` within 0.0022. [→](#reconciliation-to-committed-artifacts)
- **Feature parity**: 23 features in SQL equal the Python module over 130,414 rows; tolerance set from the measurement. [→](#feature-parity)
- **Tests**: 94 data tests and a unit test of the settlement rule; a reconciliation failure blocks the gold export. [→](#tests)
- **Run evidence**: "ran" means a recorded run id; counts are rendered from the manifest. [→](#run-evidence)
- **Pre-registered out-of-sample evaluation** against market lines, behind a credit guard, reported with n and intervals. [→](#pre-registered-out-of-sample-evaluation)

**Start here**: [`int_player_game_features.sql`](dbt/models/intermediate/int_player_game_features.sql) with [`assert_int_features_match_feature_module.sql`](dbt/tests/intermediate/assert_int_features_match_feature_module.sql); [`assert_policy_sweep_reconciles_to_policy_report.sql`](dbt/tests/gold/assert_policy_sweep_reconciles_to_policy_report.sql); [`exposures.yml`](dbt/models/exposures.yml).

**Deployment evidence.** A scheduled MotherDuck refresh published gold marts on November 29, 2026. The separate December 4 nightly job failed before publishing a slate. [Run evidence](#run-evidence) distinguishes these events from the [current nightly status](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/nightly.yml).

## Evidence

Every claim above, with its artifact keys and decision records ([docs/DECISIONS.md](docs/DECISIONS.md)). The citable facts per phase are listed in [docs/STORIES.md](docs/STORIES.md).

### Contracts

Enforced on every gold model and on `slv_game_logs`, the one silver table every mart and the feature parity proof read; the other silver tables are incremental and keep their contracts as tests (ADR-0025). `dbt build`: <!-- dbt-counts -->43 models (16 bronze, 6 silver, 2 intermediate, 19 gold; 3 incremental, 20 with enforced contracts), 4 seeds, 1 snapshot, 94 data tests (16 singular, 78 generic), 1 unit test, 15 sources, 13 exposures, 922 documented columns<!-- /dbt-counts -->. Every pull request rebuilds the full warehouse in a fresh local DuckDB so timestamp checks see current files. A separate weekly workflow targets MotherDuck with a local DuckDB fallback. Main publishes the dbt documentation to GitHub Pages.

### Reconciliation to committed artifacts

The gold marts recompute the replay's numbers from the residual rows and match [reports/replay_2025-26.json](reports/replay_2025-26.json) and [reports/replay_all_rows_2025-26.json](reports/replay_all_rows_2025-26.json) to within 1e-14 with exact row counts, and [reports/metrics.json](reports/metrics.json) to within 0.0022 (the replay never slated 169 of the 22,244 holdout rows; ADR-0011). `fct_decision_policy` applies the committed thresholds to every prediction, and two singular tests recompute every number in [reports/policy_2025-26.json](reports/policy_2025-26.json), including every point of the coverage curve (counts exact, rates within 1e-6; ADR-0015). A mart never replaces an artifact; a reconciliation failure is severity `error` and blocks the gold export for that build, while an operational threshold warns and opens one idempotent issue (ADR-0026).

### Feature parity

The model's 23 `asof_v1` features are rendered in SQL (`int_player_game_features`, a non-exported intermediate layer) and compared row for row with the Python feature module's own output over all 130,414 game logs, when the parity test is selected. Measured ([reports/feature_parity_asof_v1.json](reports/feature_parity_asof_v1.json), `make parity`): the largest absolute difference is 0.0 on 19 features and 2.1e-14 on the four minutes means (summation order on fractional minutes); zero null mismatches. The test's tolerance, 1e-12, is set from that measurement, about 50× the largest observed difference and a thousand times below any formula difference; at a tolerance of 0 the test fails on 42,828 rows, all on those four columns, and a pytest perturbs one value by 0.01 and asserts the test fails on exactly that row. The Python module stays the one that serves (ADR-0032).

### Tests

94 data tests (16 singular, 78 generic) and one dbt unit test. The unit test fixes the paper-ledger settlement rule on constructed rows: `pending` while the game's box score is absent, `void` only when the box score exists and the player has no row in it, and a row with any minutes played, even under one, stands (ADR-0030). Two singular tests enforce the ledger's timestamp rule: no entry whose prediction was generated after its line, none whose line was read after tip-off (ADR-0031). The Python suite runs the dbt proofs on fixture rows as well: two opening nights end to end, a restatement inside the lookback, the parity test, and the exposures kept in step with the pages.

### Run evidence

[Run records](reports/runs.json) link each cited Actions run to a workflow, commit and conclusion. The following observations are dated. The [scoring checks](docs/RUNBOOK.md#nightly-scoring-and-publication-checks) cover late box scores, verified stat corrections, rolling error and public export validation. Use the [recovery checks](docs/RUNBOOK.md#recovering-a-missing-nightly-publication) to verify a later night.

| Process | Verified result | Boundary |
|---|---|---|
| [Weekly refresh](https://github.com/cbratkovics/nba-ai-ml/actions/runs/46278210438) | November 29, 2026. MotherDuck full refresh on `a05b6c3`, 140 passes, no warnings or errors. [Export manifest at c410bd32](https://huggingface.co/datasets/cbratkovics/nba-game-logs/resolve/c410bd32e6ffb18e8e87c4637087eb6f002d04a5/gold/_export_manifest.json) lists 17 Parquet marts, 10 also in JSON. | A weekly refresh can rebuild historical marts without producing a current slate. |
| [Nightly processing](https://github.com/cbratkovics/nba-ai-ml/actions/runs/47398531066) | December 4, 2026. An unresolved schedule team ID stopped the run before slate publication. The incremental build and gold push were skipped. | [PR #13](https://github.com/cbratkovics/nba-ai-ml/pull/13) corrected schedule handling after this failure. Verify a subsequent game night and its dated files separately. |
| [Line capture](https://github.com/cbratkovics/nba-ai-ml/actions/runs/47465684536) | A live capture succeeded for the December 4 Eastern game date. Raw lines stay private. | The November 29 export had zero ledger and coverage rows. It predates this capture and cannot establish its outcome. |

Synthetic incremental rehearsals used local DuckDB (`38008927282`) and a scratch MotherDuck database (`38011203767`) with publishing disabled. Earlier scheduled builds skipped the push despite successful dbt checks (ADR-0022). The October 10 dispatch (`38094691169`) published the first gold JSON files at `aa30dde9`.

### Pre-registered out-of-sample evaluation

The paper ledger pairs eligible predictions with captured market lines under a rule written and hashed before the first game ([`nba/ledger/rule.py`](nba/ledger/rule.py); ADR-0030, approved with amendments before the first live date). The rule: a player is eligible with a prior game this season, a last-10 minutes mean of at least 15 and inputs at most 10 days old (chosen on the 2025-26 replay, [reports/ledger_rule_evidence_2025-26.json](reports/ledger_rule_evidence_2025-26.json): proxy precision 0.957, recall 0.863); an entry is recorded when the prediction sits at least 1.75 points from the line, over above it and under below it; flat one unit; settled from the box scores whenever they arrive. Capture is scheduled once a day from a documented odds API behind a credit guard that fails closed at 425 of the free plan's 500 monthly credits, with the decision to capture written before any line is fetched so no night can be dropped afterwards, names matched deterministically with unmatched counts published, and a dbt test rejecting any row that breaks the timestamp rule (ADR-0031). Raw lines stay in a private repository; the public marts (`mart_ledger`, `mart_ledger_by_side`, `mart_ledger_by_edge`, `mart_ledger_coverage`) carry aggregates with sample sizes and 95% half-widths, labelled out of sample and never pooled with the in-sample replay. Under 100 settled entries the verdict is "too early"; above that, the interval and the break-even rate implied by the prices are shown and a verdict is given only when the interval excludes break-even. Separating a 55% hit rate from the 52.4% break-even of −110 takes about 1,400 settled entries; how many entries a season produces is unknown until it runs and will be reported. Check the [published ledger](https://nba-ai-ml.vercel.app/ledger) for available results.

## Architecture

```mermaid
flowchart TB
    subgraph Data
        direction LR
        K[Kaggle dump<br/>CC0 box scores] -->|nightly.yml| I[Nightly ingest]
        I --> D[(HF dataset<br/>game_logs parquet)]
    end
    subgraph Model
        direction LR
        T[Train on Actions] --> M[(HF model<br/>lgbm pts reb ast)]
    end
    subgraph Nightly
        direction LR
        S[Slate + residuals] -->|nightly.yml| A[Agent brief]
    end
    subgraph Serve
        direction LR
        P[(HF dataset<br/>predictions decisions drift<br/>residuals brief gold/)] --> V[Vercel site]
    end
    subgraph Warehouse
        direction LR
        W[dbt Core + DuckDB<br/>MotherDuck nba] --> G[gold marts<br/>exported to gold/]
    end
    Data -->|train.yml| Model
    Data -->|nightly.yml| Nightly
    Model --> Nightly
    Nightly -->|decisions drift| Serve
    Nightly -->|nightly.yml step 6| Warehouse
    Warehouse -->|gold/*.parquet + *.json| Serve
```

Next.js on Vercel fetches published files server-side with one-hour revalidation. No request queries MotherDuck or runs inference. The overview reads pinned model metrics and compares replay results with warehouse exports. Replay and decisions can use historical reports if selected marts are missing. The ledger reads its own exported aggregates. Predictions, current decisions and briefs depend on separate product files. A missing file leaves that product unavailable.

| Stage | Evidence-backed status | Artifact |
|---|---|---|
| Ingest from the Kaggle dump | Ran in GitHub Actions (`34668092730`); the recorded off-season run reconciled without a data change | `game_logs/<season>.parquet`, `daily_reports/<date>.json` |
| Train and evaluate | Ran in Actions and reached the HF model repo at revision `fb427de` | `lgbm_{pts,reb,ast}.txt`, `reports/metrics.json` |
| Slate, residuals and season replay | Replay ran in Actions (`34668262142`) and its products reached HF; replay covers 164 game dates | `reports/replay_2025-26.json`, `replay/2025-26/` |
| Agent evaluation | Repeated live evaluations ran in Actions (`35073930571` through `35499665725`); all 25 completed runs are recorded | `reports/agent_pass_rates.json` |
| Site | Vercel serves the file-backed application. Individual products can be unavailable. | [Overview](https://nba-ai-ml.vercel.app), [replay](https://nba-ai-ml.vercel.app/replay), [predictions](https://nba-ai-ml.vercel.app/predictions) |
| Decision policy and drift | The October 9 off-season run (`37960899102`) published a drift report. Decisions require a slate. | `reports/policy_2025-26.json`, `reports/drift_calibration_2025-26.json` |
| Warehouse | Full refresh and publication verified separately from incremental rehearsals. | [Run evidence](#run-evidence) |
| Line capture and ledger | Capture runs independently. A public result requires eligible predictions and settlement data. | [Run evidence](#run-evidence), `mart_ledger*` |

## Results

Source: [reports/metrics.json](reports/metrics.json) for model `commit 50a3b2e / HF fb427de` (the one identity used everywhere: the git commit of the training code and the Hugging Face revision holding the files; both are pinned in `nba/config.py`). Train on 2021-22 through 2024-25 (88,257 rows), holdout is all of 2025-26 (22,630 rows, 2025-10-21 to 2026-04-12). **Population: rows with at least 10 minutes played, scored on the 22,244 rows where both baselines exist (the restricted holdout).** Baselines are the player's last-10-game mean and season-to-date mean.

| Target | Model MAE | Last-10 MAE | Season MAE | Model RMSE | Model R² | Keys in `reports/metrics.json` |
|---|---:|---:|---:|---:|---:|---|
| pts | 4.764 | 4.908 | 4.946 | 6.160 | 0.457 | `metrics.pts.{model,baseline_last10,baseline_season}.mae`, `metrics.pts.model.{rmse,r2}` |
| reb | 1.942 | 2.009 | 2.008 | 2.527 | 0.402 | `metrics.reb.*` |
| ast | 1.431 | 1.460 | 1.456 | 1.909 | 0.461 | `metrics.ast.*` |

The evaluation id is the model identity, `commit 50a3b2e / HF fb427de` (`git_sha` and the
Hugging Face revision in `metrics.json`; `n` = 22,244 for every predictor). The model card,
[docs/MODEL_CARD.md](docs/MODEL_CARD.md), is rendered from this file and the config and is
the canonical statement of what the model is and how it was evaluated; this README quotes
it and never adds a number the artifacts do not carry.

Replay equivalence ([reports/replay_2025-26.json](reports/replay_2025-26.json), keys `mae_restricted.<target>`, `diff_vs_metrics_json.<target>`, `n_restricted` = 22,075): same eligibility rules applied to the smaller replay sample. MAE differs from metrics.json by +0.0021 pts, +0.0008 reb, +0.0010 ast, within the 0.05 tolerance. The 169 holdout rows the slate path never produces are why the two are not identical (ADR-0011).

**All rows (replay population).** On every replayed player-game with a box score and a last-10 baseline for every target (26,031 rows over the 164 dates; this includes games under 10 minutes) the last-10 mean has the lower MAE on every target: pts 4.679 vs 4.864, reb 1.939 vs 2.023, ast 1.374 vs 1.403 (row-weighted from [reports/replay_all_rows_2025-26.json](reports/replay_all_rows_2025-26.json), a committed copy of `replay/2025-26/daily_mae.json` at dataset-repo revision `6cbc915b`, keys `days[].model` and `days[].baseline_last10` weighted by `days[].n`; the site reads the warehouse's `mart_holdout_metrics`, which a dbt test holds to this report, with the derived `frontend/lib/all_rows_baseline.json` as fallback; the model's all-rows MAE is also `mae_unrestricted` in the committed replay report). The model's edge is confined to the restricted comparison; the decision policy below is evaluated on both.

**Decision policy** ([reports/policy_2025-26.json](reports/policy_2025-26.json), keys `populations.<population>.targets.<target>.{threshold,coverage,n_resolved,hit_rate,baselines.season_mean_sign.hit_rate,coverage_curve}`; ADR-0001, ADR-0006, ADR-0015). A line-free call per player and stat: over when the prediction exceeds the player's last-10 mean by more than a threshold, under when it falls short by more, else no call; a call resolves against the same mean. Thresholds are the largest grid value that still calls 25% of the rows, chosen on the replay rows themselves (in-sample), and the artifact carries the whole coverage curve. Hit rates on resolved calls, against the season-mean sign scored on exactly the same rows (a coin flip is 0.5; where the season-mean sign has no side it is scored as a coin flip and the abstentions are counted in the artifact):

| Population | Points | Rebounds | Assists |
|---|---|---|---|
| Training population (22,075 rows) | 0.667 vs 0.592 at threshold 1.75 (6,680 calls) | 0.660 vs 0.590 at 0.70 (6,516) | 0.633 vs 0.595 at 0.50 (5,914) |
| All rows (26,031 rows) | 0.547 vs 0.566 at 2.25 (6,890) | 0.539 vs 0.566 at 0.90 (6,780) | 0.537 vs 0.564 at 0.50 (8,108) |

On all rows the model's calls hit less often than the season-mean sign on the same rows, so the policy is not recommended there; the site's `/decisions` page says so and the nightly decisions file carries both populations' calls.

**Drift monitoring** ([reports/drift_reference_asof_v1_fb427de.json](reports/drift_reference_asof_v1_fb427de.json), [reports/drift_calibration_2025-26.json](reports/drift_calibration_2025-26.json) keys `chosen.threshold`, `false_positives_total`, `positions.<position>.{psi,false_positives}`, `sensitivity`; ADR-0016 to ADR-0018). The 14-day check compares each feature with a season-day-aligned reference. It was calibrated retrospectively on all 164 replay dates; 157 had enough rows to score. The selected rule—HOLD when at least three features have PSI ≥ 0.15—had no alerts on those calibration dates, while 0.05 would have fired on 69. That is a calibration-set observation, not a prospective false-positive guarantee: an untouched season remains untested. The nightly path writes `drift/<date>.json` (and has, every run since 2026-09-16; `reports/runs.json`), opens a labelled issue on HOLD, and never blocks the slate. What each alert means and what to do is in [docs/RUNBOOK.md](docs/RUNBOOK.md).

Provenance: [reports/provenance_b20b5601.json](reports/provenance_b20b5601.json) records the SHA-256 of every parquet file at dataset revision `b20b5601`, of the model files and `metrics.json` at HF revision `fb427de`, of the committed reports (including the all-rows file above), and of the replay products the site reads.

Agent evals ([reports/agent_evals.json](reports/agent_evals.json) keys `grounding_pass`, `n_briefs`, `golden_pass`, `golden_total`, `golden_facts`; [reports/agent_pass_rates.json](reports/agent_pass_rates.json) key `overall`), model `openai/gpt-oss-120b`. The agent is a consumer of the warehouse: four of its seven read-only tools read the exported gold marts, and every number in a finding must match its cited tool output.

| Check | Result |
|---|---|
| Grounding: every number in a finding matches its cited tool output within 0.01 | 6 of 6 briefs (23 of 23 findings) |
| Golden set (version 2): a finding names the day's largest-points-residual player, a finding carries the decision policy's hit rate to date, a finding names the drift status | 5 of 5 dates, all three facts each |
| Pass rates over repeated runs (`agent-eval.yml`, 5 per date; row rendered from the report) | <!-- pass-rates -->grounding 25 of 25, golden 25 of 25 (5 dates × 5 runs, `openai/gpt-oss-120b`)<!-- /pass-rates -->; see [docs/agent.md](docs/agent.md#reliability) |

<details>
<summary>Running it locally</summary>

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

python -m nba.storage.hf pull-dataset          # game logs from the HF dataset repo
python -m nba.models.train                     # writes reports/metrics.json
python -m nba.nightly --date 2026-04-12        # ingest, slate, residuals, brief for one date
python -m nba.agent.loop --date 2026-04-12     # brief only; needs GROQ_API_KEY

make dbt-load && make dbt-full && make dbt-docs   # warehouse on a local DuckDB file (dbt/, ADR-0003..0014)
make parity                                       # reports/feature_parity_asof_v1.json from the built warehouse
```

LightGBM needs OpenMP at runtime (`brew install libomp` on macOS). Secrets used by the workflows: `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `GROQ_API_KEY`, `MOTHERDUCK_TOKEN`, `ODDS_API_KEY`. Repo ids, the model identity (`MODEL_COMMIT`, `MODEL_REVISION`), the dataset revision, and thresholds live in `nba/config.py`. The dataset and model cards are rendered from that config (`python -m nba.storage.dataset_card`, `python -m nba.models.publish --card-only`); their canonical copies are `docs/DATASET_CARD.md` and `docs/MODEL_CARD.md`.

</details>

## Limitations

- **The model's edge exists on one population.** On the restricted holdout (10+ minutes, both baselines defined; 22,244 holdout rows) the model beats the last-10 mean on every target. On all replayed rows (26,031, including games under 10 minutes) the last-10 mean has the lower MAE on every target, and the decision policy's calls hit less often than the season-mean sign on the same rows (0.547 vs 0.566 on points). Every page names its population; the policy is not recommended on all rows (ADR-0002, ADR-0015).
- **Thresholds, bands and the drift rule are in-sample on 2025-26.** The policy's thresholds and residual bands were chosen on the same replay rows used for its reported hit rates; those rates are policy-fit results, not out-of-sample validation. The drift rule was likewise selected on 164 replay dates (157 scoreable), where it produced no alerts. Neither result guarantees prospective reliability; 2026-27 is the first out-of-sample test (ADR-0006, ADR-0017, ADR-0018).
- **One upstream data source, lagging, with known gaps.** The Kaggle dump is the only automated source of box scores: stats.nba.com is unreachable from GitHub Actions runners (HTTP 403), so the pipeline lags the dump's own refresh and settles nothing while it is silent. Seven 2024-25 games have no box scores in it (1,223 of 1,230; the ids are in docs/reconciliation.md and `list_data_gaps`) and are not filled in from anywhere. The nightly workflow uses The Odds API event list as a schedule fallback when the dump has no schedule file and credentials are available. This fallback supplies no box scores.
- **Ledger coverage depends on matched inputs.** A captured line requires a timely prediction to qualify for evaluation. One book (DraftKings) and the points market only through the free API; rebounds, assists and a second book enter only by hand, in rows reported apart from the headline. One snapshot a day; games already under way are excluded and counted. Every number carries its n and interval; in-sample results are never pooled with it (ADR-0030, ADR-0031).
- **No availability input.** The model does not know who is injured, resting or starting; it does not predict minutes or whether a player plays, and a player with no game in their team's previous ten is not slated (169 holdout rows). A line set after news the model has not seen is a line it will look wrong about. Did-not-play entries are void and counted, by the rule.
- **The agent brief is not deterministic.** At temperature 0 the model's output can still vary, so a future brief can drop an ungrounded finding or miss a golden fact. Five Actions runs completed 25 of 25 briefs under golden set version 2, all passing both checks; that is evidence on five selected historical dates, not a guarantee for future dates.
- **Model scope.** One LightGBM regressor per target on 23 rolling and situational features, frozen at `fb427de`; a new target would be a separately versioned model with its own committed evaluation.
- **Publication boundary.** The nightly job can update source data before a later step fails. Check the slate date, product revision and gold manifest independently. See [run evidence](#run-evidence).
- **No-slate dates.** No usable schedule and a schedule with no games are distinct outcomes. Neither creates predictions or decisions. A previously published file can remain visible.

## How this was built

The original build used Claude Code under owner direction and review, starting with a [read-only audit](docs/AE_AUDIT.md). The [decision records](docs/DECISIONS.md) explain the modeling choices. The [runbook](docs/RUNBOOK.md) covers operations, and the [evidence index](docs/STORIES.md) links findings to artifacts.

## Operational follow-up

1. Verify the next game-night publication and following residuals using the [runbook](docs/RUNBOOK.md#recovering-a-missing-nightly-publication). Record the run ID, target and pushed revision.
2. Check the rendered site against the exported files after deployment and cache revalidation.
3. Push the regenerated model card to Hugging Face after review (the HF card `7dc0eafc` predates PR #6); the pinned model files and revision remain untouched.
4. Set the 2026-27 regular-season end date in `nba/config.py` when the league schedule is published, so nothing outside the regular season is ever priced.


<details>
<summary>Data-source terms</summary>

- Backfill and daily updates come from [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) by Eoin Moore on Kaggle, released under CC0. The code takes a local path or the Kaggle single-file download with your own credentials; none are stored here.
- The dump is derived from NBA.com box scores. This project uses it for non-commercial personal study, publishes derived per-season Parquet and prediction files on Hugging Face, and does not redistribute the raw CSVs.
- Market lines come from The Odds API under its free plan and terms: stored and aggregated, never redistributed; the raw rows live in a private repository.
- The agent sends Groq only the outputs of its tools, which are aggregates of the published files. No credentials or request headers are recorded in the traces.

</details>

<details>
<summary>Repository layout</summary>

```
nba/
  config.py          seasons, thresholds, HF repo ids, model revision, secrets
  schema.py          canonical game-log schema
  ingest/            kaggle_backfill, kaggle_daily, kaggle_dump rules, schedule
  features/asof.py   point-in-time features
  models/            train, evaluate, publish
  predict/           model loading, slate, residuals, replay
  decisions/         policy rule, artifact writer, nightly decisions
  drift/             PSI, day-aligned reference, check, policy, calibration, nightly runner, notifier
  agent/             tools (over the exported marts), loop, evals, golden, pass_rates
  warehouse/         loader (+ the feature module's output for the parity proof), build gate, gold publisher, parity report, warning notifier
  nightly.py         ingest -> residuals -> brief -> slate -> decisions -> drift for one date
  rehearsal.py       the nightly on a synthetic game night, nothing pushed (ADR-0028)
  lines/             odds API client, credit guard, capture, manual CSV, name matching, schedule fallback (ADR-0031)
  ledger/            the pre-registered rule, its replay evidence, the private recommendations view (ADR-0030)
frontend/            Next.js pages over the published files; /, /replay, /decisions and /ledger read the gold JSON exports first and the product files as fallback (ADR-0033)
dbt/                 medallion warehouse (bronze/silver/intermediate/gold, snapshot, seeds, selectors.yml, exposures.yml, tests, docs overview)
docs/                reconciliation.md, agent.md, DECISIONS.md, RUNBOOK.md, AE_AUDIT.md, STORIES.md, DATASET_CARD.md, MODEL_CARD.md
reports/             metrics, replay, policy, drift reference and calibration, feature parity, ledger rule evidence, provenance, agent evals, golden set, pass rates, runs.json (run evidence)
scripts/             check_dbt_descriptions, render_dbt_counts (README counts from the manifest), record_run (runs.json)
AUDIT.md             read-only audit before the template pass (2026-09-15); docs/AE_AUDIT.md is the analytics-engineering audit (2026-10-09)
tests/               unit tests and recorded agent traces
.github/workflows/   ci (ruff, sqlfluff, tests, full dbt build, docs to Pages), nightly (+ warehouse step, rehearsal input), warehouse (weekly full refresh), capture (daily lines behind the credit guard), train, replay, agent, agent-eval, probe-nba-api
```

</details>

---

Built by Christopher Bratkovics. [Portfolio](https://cbratkovics.dev) · [LinkedIn](https://www.linkedin.com/in/cbratkovics/) · [GitHub](https://github.com/cbratkovics)
