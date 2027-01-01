import type { GoldLedgerBySide, GoldLedgerCoverage, GoldLedgerRow, Target } from './data'
import type { Result, ResultDay } from './slateLab'

/**
 * The warehouse also exports one combined "all" rollup per market. It is
 * neither an additional source nor evidence of any manual entries.
 */
export function ledgerSources(
  rows: GoldLedgerRow[], bySide: GoldLedgerBySide[], coverage: GoldLedgerCoverage | null,
) {
  const api = rows.filter(r => r.source_group === 'api' && r.is_headline)
  const manual = rows.filter(r => r.source_group === 'manual' && !r.is_headline)
  const sides = bySide.filter(r => r.source_group === 'api' && r.is_headline)
  const sources = [...api, ...manual]
  const total = (field: 'n_bets' | 'n_pending' | 'n_settled' | 'n_void') =>
    sources.reduce((n, row) => n + row[field], 0)

  // One stale cache entry can make the breakdown disagree with coverage.
  const consistent = !coverage || (
    total('n_bets') === coverage.bets_total && total('n_pending') === coverage.bets_pending &&
    total('n_settled') === coverage.bets_settled && total('n_void') === coverage.bets_void &&
    manual.reduce((n, row) => n + row.n_bets, 0) <= coverage.lines_manual
  )
  const apiPending = api.reduce((n, row) => n + row.n_pending, 0)
  const sidesMatch = sides.length === 0 || (['n_bets', 'n_pending', 'n_settled', 'n_won'] as const).every(field =>
    sides.reduce((n, row) => n + row[field], 0) === api.reduce((n, row) => n + row[field], 0))
  return { api, manual, sides, consistent, apiPending, sidesMatch }
}

type Cohort = 'all' | 'pregame' | 'restricted' | 'short'
export type ResultFilter = {
  date: string
  team: string
  player: string
  cohort: Cohort
  target: Target
}
export type ResultOrder = 'latest' | 'highest' | 'miss' | 'above' | 'below'

const searchKey = (name: string) => name.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().trim()

function included(row: Result, cohort: Cohort) {
  switch (cohort) {
    case 'pregame': return row.qualified
    case 'restricted': return row.restricted
    case 'short': return row.status === 'scored' && row.minutes !== null && row.minutes < 10
    default: return true
  }
}

export function resultSummary(days: ResultDay[], { date, team, player, cohort, target }: ResultFilter) {
  const query = searchKey(player)
  const rows: {
    row: Result; date: string; prediction: number; baseline: number | null; actual: number | null; delta: number | null
  }[] = []
  let scored = 0, missingGame = 0, absent = 0, paired = 0
  let modelError = 0, baselineError = 0, predictions = 0, actuals = 0
  for (const day of days) {
    if (date && day.date !== date) continue
    for (const row of day.rows) {
      if ((team && row.team !== team) || !included(row, cohort) ||
          (query && !searchKey(row.name).includes(query))) continue
      const prediction = row.pred[target]
      const baseline = row.baseline?.[target] ?? null
      const actual = row.status === 'scored' ? row.actual[target] : null
      const delta = actual === null ? null : actual - prediction
      rows.push({ row, date: day.date, prediction, baseline, actual, delta })
      if (row.status === 'missing_game') missingGame++
      if (row.status === 'no_player') absent++
      if (actual === null) continue
      scored++
      predictions += prediction
      actuals += actual
      // Both errors use exactly the same player-games. Missing baselines
      // still appear in the table but contribute to neither denominator.
      if (baseline === null) continue
      paired++
      modelError += Math.abs(delta)
      baselineError += Math.abs(actual - baseline)
    }
  }
  return {
    rows, scored, missingGame, absent, paired,
    meanPrediction: scored ? predictions / scored : null,
    meanActual: scored ? actuals / scored : null,
    modelMae: paired ? modelError / paired : null,
    baselineMae: paired ? baselineError / paired : null,
  }
}

export function resultTable(
  rows: ReturnType<typeof resultSummary>['rows'], status: Result['status'] | 'all', order: ResultOrder,
) {
  return rows.filter(r => status === 'all' || r.row.status === status).sort((a, b) => {
    if (order === 'latest') return b.date.localeCompare(a.date) || b.prediction - a.prediction
    if (order === 'highest') return b.prediction - a.prediction
    if (a.delta === null) return b.delta === null ? 0 : 1
    if (b.delta === null) return -1
    if (order === 'miss') return Math.abs(b.delta) - Math.abs(a.delta)
    return order === 'above' ? b.delta - a.delta : a.delta - b.delta
  })
}
