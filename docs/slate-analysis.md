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
- Status changes are user assumptions for this tab. Unknown uses the historical appearance estimate. Active assumes an appearance. Out sets the scenario score to zero. Limited or questionable withholds the availability adjustment. A player marked out, a limited or questionable player or a zero-minute scenario pauses the suggestion. Changing players resets that slot. The rule check always uses the original, unedited assumptions.
- The personal average miss uses the absolute weighted sum of the three errors per game, averaged across appearances. This keeps the categories together. After eight appearances the comparison also shows the 25th to 75th percentiles of signed errors (actual less forecast), with linear interpolation. Positive errors mean the forecast was low. This describes recent results only.
- A start suggestion requires two eligible unlocked players, at least five scored forecasts each, an availability estimate, agreement with the last-ten ranking, and agreement under both the minutes scenario and a zero-for-absence scenario. The original and minutes-adjusted leads must each exceed 10% of the higher projection and the larger historical average miss.
- The ranking check uses all overlapping, same-date qualified pairs with both actuals and both baselines. It excludes tied outcomes and gives half credit for tied predictions. Each pair weighs equally, so larger slates count more. The close-call breakdown uses the original model difference within 10% of the higher projection.
- The rule check starts empty at the beginning of the window, adds results only after evaluating the date, and uses the default minutes setting with your weights. It reports suggestions, exclusions and non-tied outcomes both when both played and when an absent player scores zero. Missing games are always excluded. Both predictors agree on suggested pairs by design. This measures a shared decision and cannot show incremental model skill. Results use corrected history and may include corrections unavailable on the day. These are overlapping comparisons, not independent observations or full lineup outcomes.

## Probability estimates and evaluation

The role calibration sample uses 2025-26 replay appearances with prior history satisfying the minutes, season and recency rules. Short actual appearances remain in the sample. Role tiers start at 15, 25 and 32 minutes. Within each tier, pool actual minus forecast by prediction bins of width 5 for points and 2 for rebounds or assists. Add equally distant adjacent bins within that tier until at least 100 records are available. Add each error to the current prediction, round to the nearest integer and floor at zero. This calibration uses historical error frequencies. A replay percentile is not a guaranteed coverage level for a new player.

The display withholds a probability if either tail has fewer than five examples. A whole line can push. The price comparison conditions on appearing and excludes pushes. Enter the opposite price for the same book, time and line to compare against a proportional no-vig benchmark. Both implied rates must sum to at least 100%. The nearby-line scenarios use the same errors one unit above and below, with no assumption of a matching price. It assumes a push returns the stake. Check the applicable settlement rules separately.

Two different checks run on the subsequent nightly season. Both report mean squared probability error (Brier score) and observed over rates grouped by estimated probability. Lower scores are better. A good Brier score alone does not demonstrate calibration or profitability.

- **Hypothetical lines.** Use the integer part of each last-ten mean plus 0.5, with 50% as a constant reference. This check covers all three targets and is retrospective.
- **Forward test.** Score only archived player-points distributions that the Hub recorded before the API snapshot, with the snapshot before both scheduled tip times. Require one matching DraftKings line, the same player and matchup, a valid update timestamp, two prices and a supported, non-push result. The game, forecast generation time, player, teams and projection must still match the archived row. The forecast can be at most 36 hours old at capture. The coverage panel counts evaluated dates with an API capture that produced lines and dates with a probability archive separately. A capture time is the actual job snapshot recorded before the requests. Its offset from 20:00 UTC can cross midnight. A delayed job can still contribute games that have yet to start. The benchmark divides the over implied probability by the sum of both implied probabilities. No scores are shown before 30 comparisons. Reliability groups below ten are withheld. The original pre-registered [paper ledger](https://nba-ai-ml.vercel.app/ledger) stays separate. The forward test considers eligible observations regardless of the ledger's minimum gap. User entries never enter this evaluation.

For two to four legs in one game the scenario engine finds the nearest joint assignment of distinct players in each earlier scored game. It preserves the home/away relationship and all categories of the same player together. Candidates must be within five average minutes and within eight projected points, three rebounds or two assists for each relevant target. Cost is absolute minutes difference divided by five plus mean normalized target difference. Each historical game contributes at most one joint outcome. A push removes the whole scenario. Require 30 resolved games across five dates. The independence comparison multiplies marginal rates from those same scenarios. Omitting each date once shows sensitivity. This is a different sample from the single-leg calibration pool. There is no validated joint payout model. Mixed-game combinations show individual comparisons only.

### Measuring same-game performance

The interactive tool accepts the price of the entire ticket only for supported, pregame combinations with half lines. It never derives the offered price by multiplying single-leg prices. A change clears the ticket price. Only the combined offer sets the raw break-even threshold.

The scorecard tests **one fixed pair per game**. Select the highest projected eligible points scorer on each side, with ties broken by lower player ID. Take each player's points over the integer part of the last-ten mean plus 0.5. Never substitute another player after observing results. These lines can differ from available offers.

- **Historical replay** starts with no games and adds a date only after scoring it. Each earlier game supplies one matched home and away role at most. The paired estimate uses their joint success frequency. The independent estimate multiplies their success frequencies in exactly those same games. Both need 30 matches across five dates and at least five joint wins and five joint misses.
- **Forward check** uses the counts frozen in each new public archive. Publication must follow forecast generation and precede both tips. Players, roles, lines, timestamps and projections must match at evaluation. A missing box score, missing game or unsupported sample is excluded. An old archive without pairs remains unissued for this test. Refreshing a corrected history can change the interactive example and historical replay while the issued counts stay fixed.
- Both checks cover the displayed 30-day window. After 30 scored pairs on five dates, compare mean squared probability errors on the same outcomes. Negative paired minus independent favors pairing. After ten dates, sample whole dates with replacement 2,000 times (NumPy seed 42), keep games equally weighted and report the 2.5th and 97.5th percentiles of the difference. Overlapping histories and repeat players limit inference. This one scenario cannot validate arbitrary parlays.

### Optional private paper quotes

The owner can list exact issued pairs for a slate and record one observed DraftKings combined price per game. There is no automated source of combined offers. No odds credits or bets are involved. The public browser never saves a user's ticket. With the repository's existing private dataset credentials, use the following commands, substituting actual observations only.

```bash
python -m nba.lines.pair_quotes "$DATE" list
python -m nba.lines.pair_quotes "$DATE" record --game "$GAME" \
  --legs "$HOME_ID_AND_LINE" "$AWAY_ID_AND_LINE" \
  --observed "$TIME_WITH_OFFSET" --american "$COMBINED_PRICE"
```

Use the two `PLAYER_ID:LINE` values in home then away order. Record only the exact two points overs at one combined price, without promotions, and use ISO 8601 with an offset for the observation time. Never substitute a different line. The first private commit is guarded against concurrent changes. Its server time must be at or after observation and strictly before both scheduled tips. The observation must follow archive publication. A stale, overwritten after tip, invalid or unpriced ticket cannot earn credit.

After 30 qualifying tickets across five dates in the window, show the one-unit paper return for every eligible recorded offer. Both players must appear. Losses cost one unit. Wins earn the American price divided by 100 for positive prices, or 100 divided by the absolute price for negative prices. Return is net units divided by settled tickets. Manual selection, limited availability, promotions and book-specific settlement rules limit comparability. This is a separate experiment from the registered single-leg ledger.

## Reproduction and recovery

After a successful gold publication, `python -m nba.decisions.publish_lab --push` downloads the public inputs at one immutable revision. It writes only `lab/v1/latest.json` and, for a newly issued slate, `lab/v1/archive/YYYY-MM-DD.json`. A parent-revision check prevents a stale overwrite. The first archive per date is preserved. Changes to the forecast identity require review. The delivery job checks prior archives using server commit times and reads captures, matching lines and any manually observed ticket prices at a single pinned private revision. It never calls an odds service. Only aggregate evaluation leaves the process.

For an offline check, place the five public files listed in `nba.decisions.publish_lab.INPUTS` under a common root with their paths intact, then run the following from the repository root.

```bash
python -m nba.decisions.publish_lab --offline path/to/snapshot
python -m pytest tests/test_slate_lab.py tests/test_slate_coverage.py tests/test_joint_evaluation.py tests/test_pair_quotes.py
node --experimental-strip-types --test frontend/tests/*.test.mjs
```

The offline check omits private market evaluation. The site reads the compact analysis through a same-origin endpoint, validates the latest roster, predictions and scorecard, and pauses on inconsistent publication. If the gold upload succeeded but the analysis failed, resolve the reported discrepancy and retry **Refresh slate analysis**. For older missing games use the reviewed scoring recovery procedure before refreshing the analysis. A new raw log alone never makes a missing forecast an absence.
