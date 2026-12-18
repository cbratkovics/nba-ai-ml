# Publication status and incident history

[Public status](https://nba-ai-ml.vercel.app/#publication) · [Nightly runs](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/nightly.yml) · [Weekly builds](https://github.com/cbratkovics/nba-ai-ml/actions/workflows/warehouse.yml)

## What the clocks mean

- The overview checks the most recent scheduled nightly attempt on main. A manual dispatch or rehearsal cannot replace that observation. If the public GitHub API is unavailable, the page links to history and still checks the products.
- Predictions and decisions use their own game date in Eastern time and generation timestamp. A past game remains historical even if it was regenerated recently. The latest brief uses its own generation timestamp and agent status. The 48-hour age warning allows one missed daily cycle. A stale slate alone cannot establish an outage because a game-free day can retain the previous slate.
- The evaluation export uses the holdout mart's timestamp in the gold manifest, with an eight-day window for a weekly refresh. A rebuild can refresh this clock without publishing new predictions. The 2025-26 replay is historical.
- Site reads are cached for up to an hour between revalidations. Use the displayed check time and run link when investigating a discrepancy.

## Operator evidence

After a warehouse build, dbt checks the downloaded daily and drift reports by their UTC generation timestamps (warning after two days, error after four). The load manifest warns after eight days. Its timestamp records a loader invocation, not the age of box scores. A fresh load can contain stale reports. To reproduce locally after loading the files, run:

```sh
TZ=UTC DBT_TARGET=local dbt source freshness --project-dir dbt --profiles-dir dbt --target-path target/freshness
```

A separate target directory preserves the build results. Source ages are advisory. Contracts and reconciliation still block the gold export. If the gate skips a build, no source check is claimed.

The nightly and weekly workflows write an Actions summary and a `publication-<run>-<attempt>` artifact with `publication-status.json` and, when available, dbt's `sources.json`. Rehearsals are excluded. The report separates product revision, warehouse build and gold push. Missing summaries, partial game-night publications and failed jobs are incidents. Optional brief failures or stale sources raise warnings. A no-games result with a published daily report can be healthy. If a runner stops before reporting, inspect Actions directly.

## December 4, 2026 · Missing nightly products

**Impact.** The public site lacked a current prediction slate and calls. The last visible brief covered October 16. The historical replay and [November 29 warehouse export](https://github.com/cbratkovics/nba-ai-ml/actions/runs/46278210438) were still available.

**Evidence.** [Nightly run 47398531066](https://github.com/cbratkovics/nba-ai-ml/actions/runs/47398531066) failed while resolving an undecided team in the season schedule. The incremental warehouse and gold publication steps were skipped. No conclusion about game availability follows from a missing file.

**Mitigation and verification.** [PR #13](https://github.com/cbratkovics/nba-ai-ml/pull/13) scopes resolution to the requested date and still rejects unresolved participants on that date. At the December 4 checkpoint, post-fix delivery was unverified. To confirm recovery, check the [game-night product revision, dated files, gold export and following residuals](RUNBOOK.md#recovering-a-missing-nightly-publication). Never backdate a forecast to fill the gap.

## December 2026 · Capture ordering and recovery

The 20:00 UTC schedule describes a requested start. The runner can wake on a different
Eastern date. The ledger uses observed timestamps and keeps both order checks blocking.

- On December 8 the morning capture preceded the first published slate. The warehouse
  isolates those pairings in `int_ledger_quarantine`. They count toward late and
  ineligible coverage and never receive an outcome. The scope is tied to the recorded
  snapshot and the [forecast run](https://github.com/cbratkovics/nba-ai-ml/actions/runs/48167362493).
- On December 16 the capture pulled the exact revision published by the
  [first forecast run](https://github.com/cbratkovics/nba-ai-ml/actions/runs/49719412166).
  A later run replaced the dated file. The warehouse stages the first slate separately
  for that snapshot, verifies its date, roster size, identifiers, model and timestamp,
  and keeps the published replacement in the standard prediction and residual tables.
  The loader leaves both source revisions intact.
- Scheduled capture defers before its window and refuses priced requests without a
  dated pre-capture slate. Repeat publications retain existing forecasts and decisions.
  Detailed rows stay in the private output. Public logs report totals.

A change to the registered quarantine count, a missing archive for the recorded capture,
or a new ordering violation blocks the build. Run the full build with the private feed
to verify recovery. A cached build or an empty private feed cannot verify the incident.
