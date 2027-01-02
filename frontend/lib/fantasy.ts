import type { Candidate, Result, ResultDay, Stats } from './slateLab'

export const score = (stats: Stats, weights: Stats) =>
  stats.pts * weights.pts + stats.reb * weights.reb + stats.ast * weights.ast

export function readWeights(values: Record<keyof Stats, string>): Stats | null {
  const result = { pts: Number(values.pts), reb: Number(values.reb), ast: Number(values.ast) }
  if (Object.values(values).some(v => !v.trim()) ||
      Object.values(result).some(n => !Number.isFinite(n) || n < 0 || n > 100 || Number(n.toFixed(2)) !== n)) return null
  return result.pts + result.reb + result.ast > 0 ? result : null
}

// Ignore floating-point noise in weighted sums. A 1.2 + 2.4 total can differ from 3.6.
const compare = (a: number, b: number) => Math.abs(a - b) < 1e-8 ? 0 : Math.sign(a - b)
const close = (a: number, b: number) => Math.abs(a - b) <= 0.1 * Math.max(a, b) + 1e-8
const tally = () => ({ pairs: 0, model: 0, baseline: 0 })

/** Each same-date pair counts once. The two methods always face the identical opponents. */
export function rankHistory(days: ResultDay[], weights: Stats) {
  const all = tally()
  const nearby = tally()
  let qualified = 0, matched = 0, slates = 0
  for (const day of days) {
    const before = all.pairs
    const players = []
    for (const row of day.rows) {
      if (!row.qualified) continue
      qualified++
      if (row.status !== 'scored' || !row.actual || !row.baseline) continue
      matched++
      const actual = score(row.actual, weights)
      const model = score(row.pred, weights)
      const baseline = score(row.baseline, weights)
      for (const other of players) {
        const order = compare(actual, other.actual)
        if (!order || row.id === other.id) continue
        const m = (1 + order * compare(model, other.model)) / 2
        const b = (1 + order * compare(baseline, other.baseline)) / 2
        all.pairs++
        all.model += m
        all.baseline += b
        if (close(model, other.model)) {
          nearby.pairs++
          nearby.model += m
          nearby.baseline += b
        }
      }
      players.push({ id: row.id, actual, model, baseline })
    }
    if (all.pairs > before) slates++
  }
  return { all, nearby, qualified, matched, slates }
}

type Inputs = Pick<Candidate, 'id' | 'name' | 'date' | 'pred' | 'baseline' | 'avgMinutes' | 'errors' | 'availability'>

export type LineupStatus = 'unknown' | 'active' | 'limited' | 'out'

/** Descriptive quartiles of signed, within-game errors. Require two games per
 * quartile. A player's historical spread is not a prediction interval. */
export function errorRange(errors: Stats[], weights: Stats) {
  if (errors.length < 8) return null
  const values = errors.map(e => score(e, weights)).sort((a, b) => a - b)
  if (!values.every(Number.isFinite)) return null
  function quartile(p: number) {
    const position = (values.length - 1) * p
    const i = Math.floor(position)
    return values[i] + (values[i + 1] - values[i]) * (position - i)
  }
  return { low: quartile(0.25), high: quartile(0.75) }
}

export function profile<T extends Inputs>(
  player: T, weights: Stats, minutes: number | null, lineup: LineupStatus = 'unknown',
) {
  const model = score(player.pred, weights)
  const baseline = player.baseline ? score(player.baseline, weights) : null
  // Preserve the covariance between categories by summing within each game first.
  const mae = player.errors.length
    ? player.errors.reduce((sum, error) => sum + Math.abs(score(error, weights)), 0) / player.errors.length
    : null
  const scenario = lineup === 'out' ? 0 : minutes == null ? model :
    Number.isFinite(minutes) && minutes >= 0 && player.avgMinutes && player.avgMinutes > 0
      ? model * minutes / player.avgMinutes : null
  // Active is a user-supplied assumption for this scenario. Do not invent an
  // appearance probability for a player under a restriction or evaluation.
  const ifAbsentZero = lineup === 'out' || lineup === 'active' ? scenario :
    lineup === 'unknown' && scenario != null && player.availability != null
      ? scenario * player.availability : null
  return { player, model, baseline, mae, scenario, ifAbsentZero, lineup, minutes }
}

type Profile = ReturnType<typeof profile>

/** Conservative display rules only. rankHistory tests raw projections, not these filters. */
export function startCall(a: Profile, b: Profile, block: string | null) {
  if (block) return { lean: null, reason: block }
  if (a.player.id === b.player.id || a.player.date !== b.player.date) {
    return { lean: null, reason: 'Choose two different players on the same slate.' }
  }
  if (a.lineup === 'out' || b.lineup === 'out') {
    if (a.lineup === b.lineup) return { lean: null, reason: 'You marked both players out. Choose other players.' }
    const unavailable = a.lineup === 'out' ? a : b
    return { lean: null, reason: 'You marked ' + unavailable.player.name + ' out. Replace this player to compare two available options.' }
  }
  if (a.lineup === 'limited' || b.lineup === 'limited') {
    return { lean: null, reason: 'You flagged uncertain availability or a minutes limit. Test minutes below and confirm the role before choosing.' }
  }
  if (a.minutes === 0 || b.minutes === 0) {
    return { lean: null, reason: 'A zero-minute scenario leaves a slot empty. Choose positive minutes for both players to compare starts.' }
  }
  const [top, other] = a.model > b.model ? [a, b] : [b, a]
  if (top.baseline == null || other.baseline == null || compare(top.baseline, other.baseline) <= 0) {
    return { lean: null, reason: 'The model and last-10 average need to favor the same player.' }
  }
  if (top.scenario == null || other.scenario == null || compare(top.scenario, other.scenario) <= 0) {
    return { lean: null, reason: 'The minutes scenario does not support the original ranking.' }
  }
  if (top.ifAbsentZero == null || other.ifAbsentZero == null) {
    return { lean: null, reason: 'Too little history to assess availability.' }
  }
  if (compare(top.ifAbsentZero, other.ifAbsentZero) <= 0) {
    return { lean: null, reason: 'The lead disappears if a missed game costs the lineup slot.' }
  }
  if (top.mae == null || other.mae == null || Math.min(top.player.errors.length, other.player.errors.length) < 5) {
    return { lean: null, reason: 'Each player needs at least five prior scored forecasts to compare misses.' }
  }
  if (close(top.model, other.model) || close(top.scenario, other.scenario)) {
    return { lean: null, reason: 'The projections are within 10% in at least one scenario. Check the close calls below.' }
  }
  if (Math.min(top.model - other.model, top.scenario - other.scenario) <= Math.max(top.mae, other.mae)) {
    return { lean: null, reason: 'At least one player’s average miss is as large as the lead in a scenario.' }
  }
  return { id: top.player.id, lean: top.player.name, reason: 'The model, last-10 average and scenarios agree. Verify active status before locking your lineup.' }
}

/**
 * A cold-start, date-by-date recheck using only the public 30-day window. Mirror
 * nba.decisions.slate_lab.candidates/profile with the previous days in this window.
 * There is at most one forecast per player per date. Never learn from the day
 * being checked. Corrections in the current box scores can postdate the forecast.
 */
export function startHistory(days: ResultDay[], weights: Stats) {
  const prior = new Map<number, { known: number; errors: Stats[] }>()
  let pool = 0, appeared = 0, eligible = 0, calls = 0, missing = 0
  const both = { wins: 0, pairs: 0 }
  const zero = { wins: 0, pairs: 0 }
  for (const day of [...days].sort((a, b) => a.date.localeCompare(b.date)).slice(-30)) {
    const players: { row: Result; inputs: Profile; outcome: number | null }[] = []
    for (const row of day.rows) {
      if (!row.qualified || !row.preTip) continue
      const { known, errors } = prior.get(row.id) ?? { known: 0, errors: [] }
      const availability = pool >= 100 ? (errors.length + 5 * appeared / pool) / (known + 5) : null
      const inputs = profile({ ...row, date: day.date, errors, availability }, weights, null)
      const outcome = row.status === 'scored' && row.actual ? score(row.actual, weights) :
        row.status === 'no_player' ? 0 : null
      for (const other of players) {
        eligible++
        const call = startCall(inputs, other.inputs, null)
        if (call.id == null) continue
        calls++
        if (outcome == null || other.outcome == null) { missing++; continue }
        const order = compare(outcome, other.outcome)
        if (order === 0) continue
        const win = Number(call.id === (order > 0 ? row.id : other.row.id))
        zero.pairs++
        zero.wins += win
        if (row.status === 'scored' && other.row.status === 'scored') {
          both.pairs++
          both.wins += win
        }
      }
      players.push({ row, inputs, outcome })
    }
    for (const row of day.rows) {
      if (!row.preTip || row.status === 'missing_game') continue
      const record = prior.get(row.id) ?? { known: 0, errors: [] }
      record.known++
      if (row.qualified) pool++
      if (row.status === 'scored' && row.actual) {
        if (row.qualified) appeared++
        record.errors.push({
          pts: row.actual.pts - row.pred.pts,
          reb: row.actual.reb - row.pred.reb,
          ast: row.actual.ast - row.pred.ast,
        })
      }
      prior.set(row.id, record)
    }
  }
  return { eligible, calls, missing, both, zero }
}
