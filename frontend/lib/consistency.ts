import type { AllRowsBaseline, DecisionsLatest, GoldHoldoutMetric, LatestSlate, ReplayDay, RollingLine, Target } from './data'

const targets: Target[] = ['pts', 'reb', 'ast']

function validDay(day: string) {
  return /^\d{4}-\d{2}-\d{2}$/.test(day) && Number.isFinite(Date.parse(day)) &&
    new Date(day).toISOString().slice(0, 10) === day
}

/** The brief and its index may have been cached at different times. */
export function briefDates(index: string[], displayed?: string) {
  const dates = new Set(index.filter(validDay))
  if (displayed && validDay(displayed)) dates.add(displayed)
  return Array.from(dates).sort().reverse()
}

/** Both writers publish two-decimal predictions. The slate omits game_id, so
 * compare by player and matchup and reject ambiguous or repeated keys. */
export function sameForecasts(slate: LatestSlate, calls: DecisionsLatest) {
  if (!Array.isArray(slate.predictions) || !Array.isArray(calls.rows) ||
      slate.predictions.length !== slate.n_players || calls.rows.length !== slate.n_players ||
      slate.n_games !== calls.n_games || !Number.isSafeInteger(slate.n_games) || slate.n_games <= 0) return false
  const key = (row: LatestSlate['predictions'][number] | DecisionsLatest['rows'][number]) =>
    JSON.stringify([row.player_id, row.team, row.opponent, row.home])
  const remaining = new Map<string, LatestSlate['predictions'][number]>()
  for (const row of slate.predictions) {
    if (!Number.isSafeInteger(row?.player_id) || row.player_id <= 0 || !row.team || !row.opponent ||
        typeof row.home !== 'boolean' || remaining.has(key(row))) return false
    remaining.set(key(row), row)
  }
  const games = new Set<string>()
  for (const row of calls.rows) {
    if (!row?.game_id) return false
    const id = key(row)
    const forecast = remaining.get(id)
    if (!forecast || !targets.every(t => Number.isFinite(forecast[`pred_${t}`]) &&
        forecast[`pred_${t}`] === row.targets?.[t]?.prediction)) return false
    remaining.delete(id)
    games.add(row.game_id)
  }
  return remaining.size === 0 && games.size === slate.n_games
}

const count = (n: number) => Number.isSafeInteger(n) && n >= 0
const metric = (value: number | null, n: number) =>
  n === 0 ? value === null : Number.isFinite(value) && value! >= 0

/**
 * Match nba.predict.residuals.rolling_mae's (end - 30 days, end] calendar
 * window. A historical repair can change the denominator and the weighted
 * error without changing the latest date. Never show a contradictory rollup.
 */
export function reconcileRolling(lines: RollingLine[]) {
  if (!lines.length || !lines.every(row => validDay(row?.date))) return null
  const latest = lines.reduce((a, b) => a.date > b.date ? a : b)
  const cutoff = Date.parse(latest.date) - 30 * 86400000
  const dates = new Set<string>()
  const gaps: string[] = []
  let predicted = 0, scored = 0, missingGame = 0, absentPlayer = 0
  const errors = { pts: 0, reb: 0, ast: 0 }
  for (const row of lines) {
    if (Date.parse(row.date) <= cutoff) continue
    if (dates.has(row.date)) return null
    dates.add(row.date)
    if (![row.n_predicted, row.n_with_actuals, row.n_missing_actuals, row.n_restricted,
          row.n_missing_game_not_ingested, row.n_missing_player_did_not_play].every(count) ||
        row.n_with_actuals + row.n_missing_actuals !== row.n_predicted ||
        row.n_missing_game_not_ingested + row.n_missing_player_did_not_play !== row.n_missing_actuals ||
        row.n_restricted > row.n_with_actuals) return null
    predicted += row.n_predicted
    scored += row.n_with_actuals
    missingGame += row.n_missing_game_not_ingested
    absentPlayer += row.n_missing_player_did_not_play
    if (row.n_missing_game_not_ingested) gaps.push(row.date)
    for (const t of targets) {
      if (!metric(row.mae?.[t], row.n_with_actuals) || !metric(row.mae_restricted?.[t], row.n_restricted)) return null
      errors[t] += (row.mae[t] ?? 0) * row.n_with_actuals
    }
  }
  const rolling = latest.rolling_30d
  if (rolling?.days !== dates.size || rolling.n !== scored || !targets.every(t =>
    metric(rolling.mae?.[t], scored) && (!scored || Math.abs(errors[t] / scored - rolling.mae[t]!) <= 1e-9)
  )) return null
  return { latest, predicted, scored, missingGame, absentPlayer, gaps: gaps.sort() }
}

/** The committed all-rows report is the independent reference for both pages. */
export function matchesHoldout(rows: GoldHoldoutMetric[], reference: AllRowsBaseline) {
  return rows.length === targets.length && targets.every(t => {
    const row = rows.find(r => r.target === t)
    return row?.n === reference.n && metric(row.model_mae, row.n) && metric(row.baseline_last10_mae, row.n) &&
      Math.abs(row.model_mae - reference.model_mae[t]!) <= 1e-9 &&
      Math.abs(row.baseline_last10_mae - reference.baseline_last10_mae[t]!) <= 1e-9
  })
}

export function matchesReplayDays(days: ReplayDay[], reference: AllRowsBaseline) {
  if (!Array.isArray(days) || days.length !== reference.n_dates ||
      days[0]?.date !== reference.first_date || days.at(-1)?.date !== reference.last_date) return false
  let n = 0
  const model = { pts: 0, reb: 0, ast: 0 }
  const baseline = { pts: 0, reb: 0, ast: 0 }
  for (let i = 0; i < days.length; i++) {
    const day = days[i]
    if (!validDay(day?.date) || (i > 0 && day.date <= days[i - 1].date) || !count(day.n) || !day.n) return false
    n += day.n
    for (const t of targets) {
      if (!metric(day.model?.[t], day.n) || !metric(day.baseline_last10?.[t], day.n)) return false
      model[t] += day.model[t] * day.n
      baseline[t] += day.baseline_last10[t] * day.n
    }
  }
  return n === reference.n && targets.every(t =>
    Math.abs(model[t] / n - reference.model_mae[t]!) <= 1e-9 &&
    Math.abs(baseline[t] / n - reference.baseline_last10_mae[t]!) <= 1e-9)
}
