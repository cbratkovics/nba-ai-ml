# Runbook

What each signal from the nightly and weekly jobs means, what to do about it, and when a
full refresh is required. Signals arrive as GitHub issues (labels below), as lines in the
job summary, or as a red run. Every number a decision rests on should be read from the
artifact named, not from the log.

## Where to look first

| Where | What it tells you |
|---|---|
| Actions → the run → "Job summary" | the `NIGHTLY / INGEST / RESIDUALS / AGENT / SLATE / DECISIONS / DRIFT` outcome lines, the `WAREHOUSE build/skip` verdict, and dbt's `Done. PASS=… WARN=… ERROR=…` line |
| `data/nightly_summary.json` (run artifact `nightly-<run id>`) | the same facts as JSON, plus the list of product files pushed and the dataset revision |
| `drift/<date>.json` in the dataset repo | the drift verdict, PSI per feature, the slate outcome and the no-schedule streak |
| `gold/_export_manifest.json` in the dataset repo | which run exported the marts, when, from which commit, on which target |
| `reports/runs.json` | every cited run with its conclusion; append with `scripts/record_run.py <run id>` |

## Issues the jobs open

All issues are idempotent: an open issue with the same title is reused, so a condition that
persists for days produces one issue. Close the issue when the condition is gone.

### `nightly-warn` — "Nightly WARN: no schedule file for the season"

The streak reached `NO_SCHEDULE_STREAK_WARN` consecutive runs without a usable
schedule. Check the downloaded file list and the fallback log. When the season
file is missing and credentials are available, the nightly job tries The Odds API
events. Distinguish an unavailable schedule from a valid schedule with no games.
Neither outcome demonstrates that a fresh slate was published.

### `nightly-hold` — "Nightly HOLD: feature drift"

**Means:** at least three model features had PSI ≥ 0.15 against the day-aligned reference
in the 14-day window (ADR-0018). The slate and decisions were still written; HOLD never
blocks. Early in a season the reference for `day_NNN` comes from three earlier openings and
a fourth may sit outside them (ADR-0018, "the first out-of-sample test").

**Do:** open `drift/<date>.json`: the `flagged` list and each feature's PSI. Compare the
window's distribution with the reference block for that season day
(`reports/drift_reference_asof_v1_fb427de.json`). A HOLD on `games_played_season` or
`days_rest` alone is calendar, not data; a HOLD on the rolling means of pts/reb/ast after a
rule change or a data outage is the one to take seriously. Record what you concluded in the
issue; the rule and thresholds are not to be re-tuned on this season (they are the
pre-registered out-of-sample test).

### `warehouse-warn` — "Warehouse WARN: <test name>" (ADR-0026)

One issue per dbt test with severity `warn` that returned rows. The build and the export
were not blocked.

- **`assert_lookback_covers_restatement_lag`** — the ingest restated a row older than
  `lookback_days` (14), so the incremental silver models did not pick it up.
  **Do:** run a full refresh (below), then raise `lookback_days` in `dbt/dbt_project.yml` to
  the observed maximum plus 7 and note the counts in ADR-0004, as it says. The observed lags
  are in `mart_restatement_lag` (`max_lag_days`, `p90_lag_days`).
- **`relationships_slv_*_season__season__ref_seasons_`** — rows carry a season the
  `seasons` seed does not list (ADR-0024). **Do:** add the row to `dbt/seeds/seasons.csv`
  (season, start year, status, note); `tests/test_project_config.py` will have been failing
  on the current season too. The next build loads the seed (it is in the nightly selection).
- **`assert_plausible_box_scores`** — a box score above 70 points, 30 rebounds or 25
  assists that the `known_stat_exceptions` seed does not list. **Do:** verify the line
  against another source (the owner's machine can reach nba.com; runners cannot) and seed it
  with the verification, as `docs/reconciliation.md` finding 9 did.

### `source-stalled` — "Nightly WARN: box scores not arriving (source stalled)" (ADR-0031)

**Means:** two or more consecutive slated nights scored no box score at all
(`n_with_actuals = 0` in `predictions/rolling_metrics.json`). The Kaggle dump has not
published those games; this is the second ADR-0029 risk, distinct from "no schedule" (the
schedule came from The Odds API, the slate ran, the lines were captured, nothing settles).

**Do:** check the dataset's `lastUpdated` on Kaggle. Nothing in the pipeline needs
changing: predictions and captures continue, paper bets stay `pending` and settle on the
first build after the box scores arrive (settlement is computed from the facts, never
stored). `mart_ledger_coverage.bets_pending` shows how much is waiting. If the dump has
stopped for good, there is no free, documented box-score source (docs/AE_AUDIT.md §9.5) and
the ledger cannot settle; say so on the ledger page rather than finding a scraper.

## Lines and the paper ledger (ADR-0030, ADR-0031)

| Signal | Means | Do |
|---|---|---|
| `capture.yml` summary `CAPTURE <date>: REFUSED by the credit guard (...)` | the night's plan would cross the monthly ceiling (375 scheduled, 425 manual) or the provider reports fewer credits left than the margin keeps back | nothing tonight; the night is recorded as `refused` and counts against coverage. Read `usage/odds_api.jsonl` in the private repo. A manual `Run workflow` with `use_reserve` may capture it if the reserve allows |
| `CAPTURE ... no in-scope games` | every game had tipped before the snapshot (a holiday matinee slate) | expected; counted as `games_out_of_scope` |
| `CAPTURE ... out of season` | the date is outside `config.REGULAR_SEASON_WINDOWS` (preseason, or the window's end has passed) | expected before 2026-10-20; **set the 2026-27 end date in `nba/config.py` as soon as the league schedule is published**, so the play-in and playoffs are never priced |
| `Capture not armed: missing repository secret(s)` | `ODDS_API_KEY` (or `HF_TOKEN`) is not set | add the secret (Settings → Secrets → Actions); the free key comes from the-odds-api.com |
| `n_unmatched > 0` in the capture record | a sportsbook name did not match a player deterministically | look at `lines/<date>.parquet` rows with `match_method = unmatched`; add a confirmed row to `nba/lines/aliases.csv` (raw name, player_id, date, how you confirmed it); never a fuzzy match |
| `UnknownTeamError` in the capture log | The Odds API used a team name not in `nba/lines/teams.py` | add it (abbreviation as the game logs spell it; San Antonio is SAN) |
| `RECOMMEND <date>: 0 paper bets` early in the season | every player is a season debut (`no prior game this season`) | expected on opening night and the first few days; the rule needs one prior game |
| a hand-read line to add | | `python -m nba.lines.manual template > lines.csv`, fill it from your own account (prices as American odds, time read in UTC with `Z`), then `python -m nba.lines.manual ingest lines.csv` |
| `assert_predictions_precede_their_lines` fails | a prediction was stamped after its line was captured: the nightly and the capture ran out of order | find why (a re-run of the nightly after 20:00 UTC?); do not change the test; the bet is already excluded |

How many bets before the numbers mean anything (ADR-0030): under 100 settled bets the
`verdict` column reads "too early"; above that the interval and the break-even rate implied
by the prices taken are shown, and a verdict is given only when the interval excludes
break-even. Separating a true 55 % hit rate from the 52.4 % break-even of −110 takes about
1,400 settled bets ((1.96 × √(0.55 × 0.45) / 0.026)² ≈ 1,406); at 100 the half-width is
±0.10, at 400 ±0.05. Headline numbers are API lines only; manual lines are reported in their
own rows.

## Red runs

| Symptom | Likely cause | Do |
|---|---|---|
| `nightly.yml` fails in "Require secrets" | a repository secret was deleted or renamed | restore `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` (`GROQ_API_KEY` is optional) |
| `INGEST` raises a schema error | the dump changed a column name or type | the error names the column; fix `nba/ingest/kaggle_dump.py` and add a fixture row; do not relax `nba/schema.py` |
| download failure for `PlayerStatistics.csv` | Kaggle outage or a renamed file | re-run later; if the file was renamed, `kaggle_dump.BOX_SCORE_FILE` |
| dbt `ERROR` in a reconciliation test (`assert_*_reconcile_*`) | a mart no longer reproduces a committed report | the gold export is blocked for this build; read the failing rows (`dbt test --select <test> --store-failures` locally), compare with the report's keys; a legitimate change to a published number is a new report plus a new ADR, never a tolerance change |
| dbt `ERROR` in a contract (`slv_game_logs`, any gold model) | a column changed type or name | the model's SQL or YAML changed; fix the one that is wrong; incremental models need a full refresh after a column change |
| dbt `ERROR` in `assert_int_features_match_feature_module` (ADR-0032) | the SQL features and the Python feature module disagree, or `features/asof_v1.parquet` is missing or stale (every row fails with `row on one side only`) | the failing rows name the first feature that disagreed; if the file is missing, the loader step did not run (`python -m nba.warehouse.features --root data/warehouse`); if a formula changed on purpose, change the other side to match and re-run `make parity` so `reports/feature_parity_asof_v1.json` records the new largest difference; never raise `tol_feature_parity` to make it pass |
| dbt `ERROR: on_schema_change='fail'` on a silver model | an incremental model's columns changed | full refresh (below) |
| `publish` fails with "HF_TOKEN is not set" or "writes are disabled" | token missing, or `NBA_REHEARSAL` is set outside a rehearsal | check the secret; make sure the step is not running with the rehearsal environment |
| `relationships … ref('seasons')` reports **ERROR** (not warn) | the `seasons` seed table does not exist in the target | the selection skipped seeds; run `dbt seed` or a full refresh once; the nightly selector includes seeds for this reason (ADR-0023) |

## When a full refresh is required

`warehouse.yml` runs one every Sunday 06:00 UTC and pushes `gold/`; dispatch it (Actions →
Warehouse full refresh → Run workflow) when you cannot wait:

1. After any change to an incremental model's SQL or columns (`slv_game_logs`,
   `slv_predictions`, `slv_residuals` have `on_schema_change='fail'`).
2. After a restatement older than `lookback_days` (the `warehouse-warn` above).
3. At the start of a season, and after the first in-season nightly build, to confirm the
   incremental and full paths agree (`mart_season_coverage`, `mart_holdout_metrics` nightly
   rows).
4. After a change to a seed, a var in `dbt_project.yml`, or the model/dataset revision pins.
5. When the `gold/` export must be refreshed now (the nightly only exports on nights it
   built).

A dispatched run with `publish: true` (the default) pushes `gold/`; record the run with
`python scripts/record_run.py <run id> --target motherduck --pushed cbratkovics/nba-game-logs@<revision>`.

## Game-night verification

- [ ] Confirm the schedule source and game date. Check capture independently of the slate.
- [ ] Verify predictions, decisions, the warehouse gate, dbt result and gold publication
      using the [recovery checklist](#recovering-a-missing-nightly-publication).
- [ ] The next night shows `RESIDUALS <date>: N predicted, M with actuals`; `M` close to `N`
      means the dump author published the box scores (if `M = 0` for several days the dump
      has stopped updating: ADR-0029's second risk, nothing settles until it resumes).
- [ ] Drift stays `insufficient` until a window holds 500 training-population rows (about
      the second week); the first `ok` is the first out-of-sample verdict.
- [ ] `/predictions` and `/decisions` on the site show the expected date. Historical replay
      is separate and cannot establish current publication.

## Rehearsing before a change (ADR-0028)

Actions → Nightly → Run workflow → `rehearsal: true` (optionally a `date`). It runs the full
nightly path on a synthetic game night. The publish step only lists files. The artifact
`warehouse-local-<run id>` contains exportable marts and build logs. Use it
after any change to the warehouse steps of `nightly.yml`, the loader, the selector or the
publisher.

## Recovering a missing nightly publication

A successful ingest can update game logs before the slate fails. Check the first
exception in the nightly log and the product commit separately. A weekly gold
export alone does not refresh predictions, decisions or briefs.

1. For a team lookup error, check the named Eastern game date and season file.
   A zero team ID may be an undecided participant. Only the requested date is
   resolved for nightly scoring. An unresolved team on that date blocks the
   entire slate. Check the source correction before retrying. Full-season
   replay still validates every included game.
2. Use the corrected revision for the next scheduled pregame run. For a manual
   production run, leave the date blank and verify the games have not started.
   Re-running a failed job on the old commit repeats the old code. Never publish
   historical reruns as live predictions to fill missed dates.
3. For a game night, check the run summary for a nonempty slate, the product
   commit, and both dated and latest files under predictions/ and decisions/.
   Confirm the latest JSON dates and player counts match the summary, and check
   the latest brief's run date separately. No-game nights can retain a prior slate.
4. Verify the dbt build passed, the gold push succeeded, and gold/_export_manifest.json
   identifies the expected code commit and export time. Check /predictions,
   /decisions and /brief after the one-hour cache window. Confirm residuals on
   the following run once actuals are available. A missing file is not proof
   of a game-free date.

For the scoring check, take the products SHA from the **following scheduled
nightly** and pass the original slate date. For the December 5 recovery use
`--date 2026-12-05`. The check reads the public dataset at that single commit.

```sh
python -m nba.predict.verify_scoring --date YYYY-MM-DD --revision PRODUCTS_SHA
```

Exit 0 means each slated game has matched actuals, the published residual rows
match the dated predictions and box scores, and the single daily metrics line
agrees with the daily and rolling 30-day calculations. Individual players can
legitimately have no actual. Exit 2 means inputs, publication or actuals are
still missing. A mismatch or read error fails the check. Use the product commit
from the run to avoid comparing historical scores with later box-score revisions.
This command does not regenerate predictions, publish data or dispatch a run.

## Nightly scoring and publication checks

Each live run rechecks the prior 14 calendar days against the archived pre-tip
forecasts. When needed, ingestion extends its normal seven-day scan to the oldest
slate in that interval. This also catches games with partial box scores. New
matches and documented changes to points, rebounds and assists update the affected
30-day windows. A missing player row stays unscored. An absent game and an absent
player within an ingested game are counted separately.

- Check `scoring_updates` in the nightly summary for dates, new matches and corrected
  fields. A rolling-only change leaves the dated score file alone.
- A revised statistic requires matching game, player, prior value and replacement
  in the source evidence. Ingestion stores these records under `ingest_changes/`
  in the same Hub commit as the game logs. This allows a retry if scoring fails.
  A missing previously scored row, a changed forecast, or an unverified correction
  stops the update. Inspect the source revision before retrying.
- At the last automatic retry, a missing game produces an Actions warning. If its
  box score arrives later, first reconcile the source game log, then follow the
  reviewed recovery procedure below and rebuild the full warehouse.
- Before publishing gold, the job checks the complete date inventory. It compares
  scores, MAE and rolling totals to the source, then tests both scoring populations
  against the fact and daily mart. Nightly runs recheck the recent window. Weekly
  and recovery builds recheck all dates. To repeat after a local build and export,
  run `python -m nba.warehouse.reconcile_scoring` from the repository root. Use
  `--staged` only for a local, staged recovery with its updated rolling metrics.
- A public export requires all 17 approved Parquet tables, 10 equivalent JSON
  copies, one matching source revision and a complete manifest. An absent private
  lines or captures family prevents a live upload. Raw lines, prices and individual
  bets remain private. Use `--dry-run` on the publisher to check a local build.
- A Hub conflict means another writer advanced the dataset. Restart with a clean
  root and a new snapshot. Never force the old export over newer products.

These checks verify data lineage, coverage and arithmetic. They cannot establish
that a source is complete, or that a forecast will beat the last-10 baseline.

## Recover scores from archived forecasts

The December 2026 request in `ops/scoring/2026-12.yml` pins the seven reviewed forecast
files by SHA-256. The minimum counts allow a late box score for December 23. An absent
game stays unscored. Never use a historical nightly dispatch for this operation.

If a date has neither residuals nor daily metrics, first verify the published
forecast against its original pre-tip revision. Record the reviewed match count
for each game in `initial_matches_by_game`. Recovery checks those counts and
timestamps before creating both outputs. A partial publication still blocks the
run. On retry, the existing scores receive the same checks as any other date.

The December 8 [original forecast](https://huggingface.co/datasets/cbratkovics/nba-game-logs/commit/afb94e53075dd7e8f1a1c9f3b282a334582ae854)
was published before tip-off but after the morning line capture. The 41 matched
forecasts count toward player-stat evaluation. The 31 late line pairings remain
ineligible for the [paper ledger](PUBLICATION.md#december-2026--capture-ordering-and-recovery).

The December 20 review also pins the prior residual file. The December 22 and
23 ingest reports document three rebound and two assist corrections. The repair
requires all five exact changes or an already reconciled score file. It preserves
the pregame model outputs and the set of matched players.

A merge changing this request triggers **Warehouse full refresh** on main.
For another check, select **Run workflow**, enable **recover_december**, select
`local` and disable **publish**. To publish a later correction, select
`motherduck` and enable **publish**. Weekly runs leave archived scores alone.

The job stages missing scores and updates affected 30-day windows, then rebuilds
all dbt models. It checks the staged scores, nightly facts and daily MAEs before
committing the reviewed residual files, rolling metrics, dataset card and public gold
exports together. If the Hub revision changes, restart from a fresh load. Check
the output commit with `nba.predict.verify_scoring` for each date. An
`awaiting_actuals` status can persist while a game is absent upstream.
