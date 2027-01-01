import Link from 'next/link'
import { ledgerSources } from '@/lib/results'
import {
  LEDGER_RULE,
  LEDGER_SEASON,
  LINKS,
  getGoldManifest,
  getGoldMart,
  goldSourceNote,
  type GoldLedgerBySide,
  type GoldLedgerCoverage,
  type GoldLedgerRow,
} from '@/lib/data'

export const revalidate = 3600

const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(digits)}%`)
const pm = (v: number | null | undefined, half: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? '–' : `${pct(v, digits)}${half === null || half === undefined ? '' : ` ± ${(half * 100).toFixed(digits)}`}`
const units = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}`)
const MARKET_LABEL: Record<string, string> = {
  player_points: 'Points',
  player_rebounds: 'Rebounds',
  player_assists: 'Assists',
}

function LedgerTable({ rows }: { rows: GoldLedgerRow[] }) {
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-white/10 text-left text-xs uppercase tracking-wide text-text-secondary">
            <th className="py-2 pr-4">Market</th>
            <th className="py-2 pr-4">Book</th>
            <th className="py-2 pr-4 text-right">Entries</th>
            <th className="py-2 pr-4 text-right">Settled</th>
            <th className="py-2 pr-4 text-right">Won / lost / push / void</th>
            <th className="py-2 pr-4 text-right">Pending</th>
            <th className="py-2 pr-4 text-right">Hit rate (95%)</th>
            <th className="py-2 pr-4 text-right">Break-even</th>
            <th className="py-2 pr-4 text-right">Units and ROI (95%)</th>
            <th className="py-2 pr-4">Verdict</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.source_group}-${r.book}-${r.market}`} className="border-b border-white/5 text-text-primary">
              <td className="py-2 pr-4">{MARKET_LABEL[r.market] ?? r.market}</td>
              <td className="py-2 pr-4">{r.book}</td>
              <td className="py-2 pr-4 text-right tabular-nums">{r.n_bets.toLocaleString()}</td>
              <td className="py-2 pr-4 text-right tabular-nums">{r.n_settled.toLocaleString()}</td>
              <td className="py-2 pr-4 text-right tabular-nums">
                {r.n_won} / {r.n_lost} / {r.n_push} / {r.n_void}
              </td>
              <td className="py-2 pr-4 text-right tabular-nums">{r.n_pending.toLocaleString()}</td>
              <td className="py-2 pr-4 text-right tabular-nums">{pm(r.hit_rate, r.hit_rate_half_width_95)}</td>
              <td className="py-2 pr-4 text-right tabular-nums">{pct(r.breakeven_hit_rate)}</td>
              <td className="py-2 pr-4 text-right tabular-nums">
                {units(r.units_profit)}
                {r.roi_half_width_95 === null ? '' : ` (ROI ${pm(r.roi_units, r.roi_half_width_95)})`}
              </td>
              <td className="py-2 pr-4">{r.verdict}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default async function LedgerPage() {
  const [ledger, bySide, coverage, manifest] = await Promise.all([
    getGoldMart<GoldLedgerRow>('mart_ledger'),
    getGoldMart<GoldLedgerBySide>('mart_ledger_by_side'),
    getGoldMart<GoldLedgerCoverage>('mart_ledger_coverage'),
    getGoldManifest(),
  ])
  const rule = LEDGER_RULE.rule
  const cov = (coverage.data ?? []).find((r) => r.season === LEDGER_SEASON) ?? null
  const { api: headline, manual, sides, consistent, apiPending, sidesMatch } = ledgerSources(
    (ledger.data ?? []).filter(r => r.season === LEDGER_SEASON),
    (bySide.data ?? []).filter(r => r.season === LEDGER_SEASON),
    cov,
  )
  const mismatch = ledger.data !== null && !consistent
  const thresholds = Object.entries(rule.edge.threshold_by_market)

  return (
    <div className="space-y-8">
      <section className="glass-card p-8">
        <h1 className="text-2xl font-bold text-text-primary">Out-of-sample evaluation against market lines, {LEDGER_SEASON}</h1>
        <p className="mt-4 max-w-3xl text-text-secondary">
          This paper ledger tracks how a frozen model performed against player-points lines from one book.
          It makes no picks and places no wagers. The rule was fixed before the season.
          An entry requires a matching pregame forecast. Raw lines and prices stay private.
          The warehouse publishes <span className="text-text-primary">out-of-sample</span> aggregates here.
          The in-sample replay results on the{' '}
          <Link href="/decisions" className="text-secondary hover:underline">
            decisions page
          </Link>{' '}
          stay separate.
        </p>
      </section>

      <section className="glass-card p-8">
        <h2 className="text-xl font-semibold text-text-primary">The pre-registered rule</h2>
        <p className="mt-2 text-sm text-text-secondary">
          {rule.version}, status {rule.status}, registered {rule.registered_on} for a first live date of {rule.first_live_date};
          sha256 {LEDGER_RULE.rule_hash.slice(0, 12)} of the rule text is written on every ledger row. Model{' '}
          {rule.model.revision.slice(0, 7)} ({rule.model.feature_version}), unchanged.
        </p>
        <dl className="mt-4 grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
          <div className="rounded-lg bg-white/5 p-3">
            <dt className="text-xs uppercase tracking-wide text-text-secondary">Lines</dt>
            <dd className="mt-1 text-text-primary">
              {rule.books.api.join(', ')} {rule.markets.api.map((m) => MARKET_LABEL[m] ?? m).join(', ')} at {rule.snapshot.scheduled_utc} UTC
              ({rule.line_sources.api}); {rule.snapshot.scope}. Hand-typed {rule.books.manual.join(' / ')} lines for{' '}
              {rule.markets.manual.map((m) => (MARKET_LABEL[m] ?? m).toLowerCase()).join(', ')} are reported separately.
            </dd>
          </div>
          <div className="rounded-lg bg-white/5 p-3">
            <dt className="text-xs uppercase tracking-wide text-text-secondary">Eligibility</dt>
            <dd className="mt-1 text-text-primary">
              At least {rule.eligibility.min_prior_games_season} earlier game this season, a last-10 minutes mean of at least{' '}
              {rule.eligibility.min_minutes_mean_last10}, inputs at most {rule.eligibility.max_input_staleness_days} days old.
              <span className="block text-xs text-text-secondary">{rule.eligibility.why}.</span>
            </dd>
          </div>
          <div className="rounded-lg bg-white/5 p-3">
            <dt className="text-xs uppercase tracking-wide text-text-secondary">Entry when</dt>
            <dd className="mt-1 text-text-primary">
              The forecast must differ from the line by at least{' '}
              {thresholds.map(([m, v]) => `${v} ${(MARKET_LABEL[m] ?? m).toLowerCase()}`).join(' / ')}.
              A higher forecast counts as over and a lower one as under.
              The ledger risks {rule.stake.units} unit per entry and calculates winnings {rule.stake.profit_on_win}.
              <span className="block text-xs text-text-secondary">{rule.edge.why}.</span>
            </dd>
          </div>
          <div className="rounded-lg bg-white/5 p-3">
            <dt className="text-xs uppercase tracking-wide text-text-secondary">Settlement and reading</dt>
            <dd className="mt-1 text-text-primary">
              Matching the line is a push. A missing game stays pending, while a box score with no player row
              makes the entry void. Verdicts start at {rule.reading.too_early_below_settled_bets} settled entries and only when
              the 95% interval excludes the break-even rate implied by the prices.
              <span className="block text-xs text-text-secondary">{rule.reading.power_note}.</span>
            </dd>
          </div>
        </dl>
        <p className="mt-3 text-xs text-text-secondary">
          {rule.side_bias}. {rule.headline}. Full text: nba/ledger/rule.py and ADR-0030 in{' '}
          <a href={`${LINKS.github}/blob/main/docs/DECISIONS.md`} className="text-secondary hover:underline" target="_blank" rel="noopener noreferrer">
            docs/DECISIONS.md
          </a>
          .
        </p>
      </section>

      <section className="glass-card p-8">
        <h2 className="text-xl font-semibold text-text-primary">Coverage and open entries</h2>
        {cov ? (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
              {[
                ['Nights with forecasts', cov.game_nights],
                ['Nights captured', cov.nights_captured],
                ['Nights refused (budget)', cov.nights_refused],
                ['Games priced', cov.games_in_scope],
                ['Games out of scope (tipped before snapshot)', cov.games_out_of_scope],
                ['Credits charged', cov.credits_charged],
                ['Lines captured', cov.lines_total],
                ['Hand-entered lines', cov.lines_manual],
                ['Forecast too late for snapshot', cov.lines_prediction_after_line],
                ['Snapshot too late for tipoff', cov.lines_after_tipoff],
                ['Lines without a matched player', cov.lines_unmatched_player],
                ['Lines with a prediction', cov.lines_with_prediction],
                ['Ineligible under the rule', cov.lines_ineligible],
                ['Entries', cov.bets_total],
                ['Pending (no box score yet)', cov.bets_pending],
              ].map(([label, value]) => (
                <div key={String(label)} className="rounded-lg bg-white/5 p-3">
                  <div className="text-xs uppercase tracking-wide text-text-secondary">{label}</div>
                  <div className="mt-1 text-text-primary tabular-nums">{Number(value).toLocaleString()}</div>
                </div>
              ))}
            </div>
            <p className="mt-3 text-xs text-text-secondary">
              Forecasts and line captures run separately. Coverage counts include all sources.
              Late timestamps count toward ineligibility and can overlap.
              The source is {goldSourceNote('mart_ledger_coverage', manifest.data)}.
            </p>
          </>
        ) : (
          <p className="mt-2 text-text-secondary">
            {coverage.data !== null
              ? `No ${LEDGER_SEASON} coverage row in this export. Capture and settlement counts are unavailable. Source: ${goldSourceNote('mart_ledger_coverage', manifest.data)}.`
              : `The gold export is not published at ${coverage.url} (HTTP ${coverage.status}).`}
          </p>
        )}
      </section>

      <section className="glass-card p-8">
        <h2 className="text-xl font-semibold text-text-primary">Headline ledger (API lines, one book, points market)</h2>
        {mismatch ? (
          <p className="mt-2 text-warning">
            Results withheld because the API and manual entries do not reconcile with published coverage.
          </p>
        ) : headline.length > 0 ? (
          <>
            <LedgerTable rows={headline} />
            <p className="mt-3 text-xs text-text-secondary">
              Out of sample. {apiPending.toLocaleString()} API entries pending. Hit rate and ROI use wins and losses only.
              The ± values show approximate 95% margins in percentage points.
              Break-even is the mean implied probability of settled prices.
              The source is {goldSourceNote('mart_ledger', manifest.data)}.
            </p>
          </>
        ) : (
          <p className="mt-2 text-text-secondary">
            {ledger.data !== null
              ? `No ${LEDGER_SEASON} headline result in this export. Source: ${goldSourceNote('mart_ledger', manifest.data)}.`
              : `The gold export is not published at ${ledger.url} (HTTP ${ledger.status}).`}
          </p>
        )}
        {!mismatch && headline.length > 0 && !sidesMatch && (
          <p className="mt-3 text-warning">Side breakdown withheld because its counts differ from the headline.</p>
        )}
        {!mismatch && headline.length > 0 && sidesMatch && sides.length > 0 && (
          <>
            <h3 className="mt-6 text-sm font-semibold uppercase tracking-wide text-text-secondary">By side</h3>
            <div className="mt-2 overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-left text-xs uppercase tracking-wide text-text-secondary">
                    <th className="py-2 pr-4">Market</th>
                    <th className="py-2 pr-4">Side</th>
                    <th className="py-2 pr-4 text-right">Entries</th>
                    <th className="py-2 pr-4 text-right">Settled</th>
                    <th className="py-2 pr-4 text-right">Pending</th>
                    <th className="py-2 pr-4 text-right">Hit rate (95%)</th>
                    <th className="py-2 pr-4 text-right">Break-even</th>
                    <th className="py-2 pr-4 text-right">Units</th>
                  </tr>
                </thead>
                <tbody>
                  {sides.map((r) => (
                    <tr key={`${r.market}-${r.side}`} className="border-b border-white/5 text-text-primary">
                      <td className="py-2 pr-4">{MARKET_LABEL[r.market] ?? r.market}</td>
                      <td className="py-2 pr-4">{r.side}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{r.n_bets}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{r.n_settled}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{r.n_pending}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{pm(r.hit_rate, r.hit_rate_half_width_95)}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{pct(r.breakeven_hit_rate)}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{units(r.units_profit)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-xs text-text-secondary">
              Reported by side because the model is a conditional mean and lines sit near a median (ADR-0030). Source:{' '}
              {goldSourceNote('mart_ledger_by_side', manifest.data)}.
            </p>
          </>
        )}
      </section>

      {!mismatch && manual.length > 0 && (
        <section className="glass-card p-8">
          <h2 className="text-xl font-semibold text-text-primary">Hand-entered lines (never in the headline)</h2>
          <LedgerTable rows={manual} />
          <p className="mt-3 text-xs text-text-secondary">
            These lines follow the same rule and stay separate from API captures.
            The source is {goldSourceNote('mart_ledger', manifest.data)}.
          </p>
        </section>
      )}

      <section className="glass-card p-8">
        <h2 className="text-xl font-semibold text-text-primary">Limits of the ledger</h2>
        <p className="mt-2 text-sm text-text-secondary">
          This paper record evaluates individual lines. It cannot establish parlay performance or profitability.
          The model uses days since the previous game and a back-to-back indicator. It has no live injury,
          lineup or planned rest updates. Each eligible forecast must precede the snapshot, which must precede
          tipoff. Entries in the same game may be correlated, so the reported 95% intervals can be too narrow.
        </p>
      </section>
    </div>
  )
}
