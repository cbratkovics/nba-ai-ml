# Using the nightly NBA forecasts

[Start or sit](https://nba-ai-ml.vercel.app/compare) compares two players. [Predicted vs actual](https://nba-ai-ml.vercel.app/predictions#results) shows what the model missed. [Parlay legs](https://nba-ai-ml.vercel.app/legs) lets you enter a hypothetical line and check how sensitive it is to the underlying assumptions.

## What to check before a decision

1. Verify the forecast date, scheduled tip, injury report, expected role and league lock rules. There is no live injury or lineup feed. Projections cover points, rebounds and assists only.
2. Compare against the last ten appearances. Use the minutes controls to test a shorter rotation. A minutes change scales production linearly, which is a sensitivity assumption.
3. Inspect previous misses for the individual player. A large gap between two projections is more informative when both players have a stable role. The tool abstains on close or conflicting comparisons.
4. For a leg, enter the exact line and optionally its American price. A quoted price sets a raw break-even rate. The example is hypothetical. Entries stay in the browser. No ticket is submitted or saved.

## Forecasts and outcomes

The original model remains pinned to training code `50a3b2e` and model revision `fb427de`. The analysis reads only nightly forecasts for current outcomes. It checks counts and errors against the published daily scorecard for the last 30 calendar days through the latest evaluated date. Model and trailing mean absolute error use identical rows with both estimates. A game awaiting data stays unresolved. A missing player row in an ingested game is distinct from a recorded zero.

The pregame filter checks the timestamp before scheduled tip, at least one prior appearance in the season, a last-ten minutes mean of at least 15 and a prior appearance within ten days. The 10+ actual minutes sample is retrospective. The browser checks scheduled game time and a 36-hour forecast age limit. Timing depends on the device clock. Started games and stale slates are for review only.

## Fantasy comparisons

- Each category can stand alone. The default sums points, rebounds and assists. You can specify nonnegative weights, including zero. The tool omits defensive stats, turnovers and bonuses.
- Each player contributes up to 30 earlier pre-tip forecasts with a known game. Expected minutes conditional on playing equal the sum of minutes on prior observed forecasts plus five times the current trailing mean, divided by observed appearances plus five. The chance of a player row uses the same smoothing weight with the historical rate for the player's eligibility group. It requires at least 100 group observations. These estimates are proxies. They cannot confirm a starter or injury.
- The personal average miss uses the absolute weighted sum of the three errors per game, averaged across appearances. This keeps the categories together.
- A start suggestion requires two eligible unlocked players, at least five scored forecasts each, an availability estimate, agreement with the last-ten ranking, and agreement under both the minutes scenario and a zero-for-absence scenario. The original and minutes-adjusted leads must each exceed 10% of the higher projection and the larger historical average miss.
- The ranking check uses all overlapping, same-date qualified pairs with both actuals and both baselines. It excludes tied outcomes and gives half credit for tied predictions. Each pair weighs equally, so larger slates count more. The close-call breakdown uses the original model difference within 10% of the higher projection.
- The rule check starts empty at the beginning of the window, adds results only after evaluating the date, and uses the default minutes setting with your weights. It reports suggestions, exclusions and non-tied outcomes both when both played and when an absent player scores zero. Missing games are always excluded. Both predictors agree on suggested pairs by design. This measures a shared decision and cannot show incremental model skill. Results use corrected history and may include corrections unavailable on the day. These are overlapping comparisons, not independent observations or full lineup outcomes.

## Probability estimates and evaluation

The role calibration sample uses 2025-26 replay appearances with prior history satisfying the minutes, season and recency rules. Short actual appearances remain in the sample. Role tiers start at 15, 25 and 32 minutes. Within each tier, pool actual minus forecast by prediction bins of width 5 for points and 2 for rebounds or assists. Add equally distant adjacent bins within that tier until at least 100 records are available. Add each error to the current prediction, round to the nearest integer and floor at zero. This calibration uses historical error frequencies. A replay percentile is not a guaranteed coverage level for a new player.

The display withholds a probability if either tail has fewer than five examples. A whole line can push. The price comparison conditions on appearing and excludes pushes. It assumes a push returns the stake. Check the applicable settlement rules separately.

Two different checks run on the subsequent nightly season. Both report mean squared probability error (Brier score) and observed over rates grouped by estimated probability. Lower scores are better. A good Brier score alone does not demonstrate calibration or profitability.

- **Hypothetical lines.** Use the integer part of each last-ten mean plus 0.5, with 50% as a constant reference. This check covers all three targets and is retrospective.
- **Forward test.** Score only archived player-points distributions that the Hub recorded before the API snapshot, with the snapshot before both scheduled tip times. Require one matching DraftKings line, the same player and matchup, a valid update timestamp, two prices and a supported, non-push result. The benchmark divides the over implied probability by the sum of both implied probabilities. No scores are shown before 30 comparisons. Reliability groups below ten are withheld. The original pre-registered [paper ledger](https://nba-ai-ml.vercel.app/ledger) stays separate. The forward test considers eligible observations regardless of the ledger's minimum gap. User entries never enter this evaluation.

For two to four legs in one game the scenario engine finds the nearest joint assignment of distinct players in each earlier scored game. It preserves the home/away relationship and all categories of the same player together. Candidates must be within five average minutes and within eight projected points, three rebounds or two assists for each relevant target. Cost is absolute minutes difference divided by five plus mean normalized target difference. Each historical game contributes at most one joint outcome. A push removes the whole scenario. Require 30 resolved games across five dates. The independence comparison multiplies marginal rates from those same scenarios. Omitting each date once shows sensitivity. This is a different sample from the single-leg calibration pool. There is no validated joint payout model. Mixed-game combinations show individual comparisons only.

## Reproduction and recovery

After a successful gold publication, `python -m nba.decisions.publish_lab --push` downloads the public inputs at one immutable revision. It writes only `lab/v1/latest.json` and, for a newly issued slate, `lab/v1/archive/YYYY-MM-DD.json`. A parent-revision check prevents a stale overwrite. The first archive per date is preserved. Changes to the forecast identity require review. The delivery job checks prior archives using server commit times and reads available matching snapshots from the private repository. It never calls an odds service. Only aggregate evaluation leaves the process.

For an offline check, place the five public files listed in `nba.decisions.publish_lab.INPUTS` under a common root with their paths intact, then run the following from the repository root.

```bash
python -m nba.decisions.publish_lab --offline path/to/snapshot
python -m pytest tests/test_slate_lab.py
node --experimental-strip-types --test frontend/tests/*.test.mjs
```

The offline check omits private market evaluation. The site reads the compact analysis through a same-origin endpoint, validates the latest roster, predictions and scorecard, and pauses on inconsistent publication. If the gold upload succeeded but the analysis failed, resolve the reported discrepancy and retry **Refresh slate analysis**. For older missing games use the reviewed scoring recovery procedure before refreshing the analysis. A new raw log alone never makes a missing forecast an absence.
