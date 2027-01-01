import type { Candidate, Result, ResultDay, Stats } from './slateLab'

export type Leg = {
  player: Candidate
  stat: keyof Stats
  line: number
  side: 'over' | 'under'
}

export function parseLine(text: string) {
  const value = Number(text)
  return /^(?:\d+\.?\d*|\.\d+)$/.test(text.trim()) && value > 0 && Number.isSafeInteger(value * 2)
    ? value : null
}

export function breakEven(text: string) {
  const price = Number(text)
  if (!/^[+-]?\d+$/.test(text.trim()) || !Number.isSafeInteger(price) || Math.abs(price) < 100) return null
  return price > 0 ? 100 / (price + 100) : -price / (100 - price)
}

/** Index is the rounded stat outcome. A push returns the stake, so the raw price
 * threshold applies to the non-push probability. Keep unsupported tails unpriced. */
export function singleLeg({ player, stat, line, side }: Leg) {
  const hist = player.hist?.[stat]
  if (!player.qualified || !hist?.length || !Number.isSafeInteger(line * 2) || line <= 0 ||
      !hist.every(n => Number.isSafeInteger(n) && n >= 0)) return null
  const count = hist.reduce((a, b) => a + b, 0)
  if (!Number.isSafeInteger(count) || count < 100) return null
  const push = hist[line] ?? 0
  const under = hist.slice(0, Math.ceil(line)).reduce((a, b) => a + b, 0)
  const over = count - under - push
  const wins = side === 'over' ? over : under
  const quantile = (p: number) => {
    let sum = 0
    return hist.findIndex(n => (sum += n) >= count * p)
  }
  return {
    count, push, wins, low: quantile(0.1), high: quantile(0.9),
    rate: Math.min(over, under) >= 5 ? wins / (count - push) : null,
  }
}

export type Draft = Pick<Leg, 'stat' | 'side'> & { player: Candidate | null; line: string; price: string }

/** Only ordinary clock expiry can switch a valid forecast into historical review.
 * Missing or contradictory pregame evidence always blocks the calculation. */
export function checkLeg(d: Draft, lock: string | null) {
  const review = lock === 'Game started' || lock === 'Stale forecast'
  const price = breakEven(d.price)
  const line = parseLine(d.line)
  const leg: Leg | null = d.player && line != null && (!lock || review)
    ? { player: d.player, line, side: d.side, stat: d.stat } : null
  const estimate = leg && singleLeg(leg)
  return { lock, review, leg, estimate, price }
}

const limits: Stats = { pts: 8, reb: 3, ast: 2 }

/** One historical game supplies at most one scenario. Assign each player a
 * distinct role using only pregame variables. A player's markets move together.
 * The small bitmask DP avoids a greedy assignment depending on input order. */
function match(groups: Leg[][], rows: Result[]) {
  if (new Set(rows.map(r => r.id)).size !== rows.length) return null
  const states = new Array<{ cost: number; roles: Result[] }>(1 << groups.length)
  states[0] = { cost: 0, roles: [] }
  for (const row of rows.sort((a, b) => a.id - b.id)) {
    const costs = groups.map(group => {
      const p = group[0].player
      if (p.home !== row.home || p.avgMinutes == null || row.avgMinutes == null) return Infinity
      const minutes = Math.abs(row.avgMinutes - p.avgMinutes) / 5
      const stats = group.map(({ stat }) => Math.abs(row.pred[stat] - p.pred[stat]) / limits[stat])
      if (minutes > 1 || Math.max(...stats) > 1) return Infinity
      return minutes + stats.reduce((a, b) => a + b, 0) / stats.length
    })
    // Descending masks prevent assigning one historical player twice.
    for (let mask = states.length - 2; mask >= 0; mask--) {
      const state = states[mask]
      if (!state) continue
      for (let i = 0; i < groups.length; i++) {
        const next = mask | (1 << i)
        const cost = state.cost + costs[i]
        if (mask === next || !Number.isFinite(cost) || cost >= (states[next]?.cost ?? Infinity)) continue
        const roles = state.roles.slice()
        roles[i] = row
        states[next] = { cost, roles }
      }
    }
  }
  return states.at(-1)?.roles
}

export function jointScenario(legs: Leg[], days: ResultDay[]) {
  if (legs.length < 2 || legs.length > 4) return { error: 'Choose two to four legs.' }
  const first = legs[0].player
  if (legs.some(({ player: p }) => p.game !== first.game || p.date !== first.date)) {
    return { error: 'Different games. Compare the individual legs separately. Joint scenarios require one game.' }
  }
  if (new Set(legs.map(l => l.player.id + '/' + l.stat)).size !== legs.length) {
    return { error: 'Use each player and stat only once, even if the side or line changes.' }
  }
  if (legs.some(({ player, line }) => !player.qualified || !Number.isSafeInteger(line * 2) || line <= 0)) {
    return { error: 'Each leg needs an eligible player and a valid line.' }
  }

  const ids = Array.from(new Set(legs.map(l => l.player.id))).sort((a, b) => a - b)
  const groups = ids.map(id => legs.filter(l => l.player.id === id))
  const marginal = legs.map(() => 0)
  let pushes = 0, wins = 0, resolved = 0
  const byDay = new Map<string, { wins: number; n: number }>()
  const seen = new Set<string>()
  for (const day of days) {
    if (day.date >= first.date) continue
    const games = new Map<string, Result[]>()
    for (const row of day.rows) {
      if (!row.qualified || row.status !== 'scored' || !row.actual) continue
      if (!games.has(row.game)) games.set(row.game, [])
      games.get(row.game)!.push(row)
    }
    for (const [game, rows] of Array.from(games)) {
      if (seen.has(game)) return { error: 'A historical game appears twice. Joint results withheld.' }
      seen.add(game)
      const roles = match(groups, rows)
      if (!roles) continue
      const margins = legs.map(({ player, stat, side, line }) => {
        const row = roles[ids.indexOf(player.id)]
        const outcome = Math.max(0, Math.round(player.pred[stat] + (row.actual![stat] - row.pred[stat])))
        return (side === 'over' ? 1 : -1) * (outcome - line)
      })
      if (!margins.every(Number.isFinite)) continue
      if (margins.includes(0)) { pushes++; continue }
      margins.forEach((margin, i) => { if (margin > 0) marginal[i]++ })
      const won = Number(margins.every(m => m > 0))
      wins += won
      resolved++
      const bucket = byDay.get(day.date) ?? { wins: 0, n: 0 }
      bucket.wins += won
      bucket.n++
      byDay.set(day.date, bucket)
    }
  }
  if (resolved < 30 || byDay.size < 5) {
    return { error: `Only ${resolved} matched games without pushes on ${byDay.size} dates. Need 30 games across at least five dates. Excluded ${pushes} with pushes.` }
  }
  const sensitivity = Array.from(byDay.values(), d => (wins - d.wins) / (resolved - d.n))
  return {
    error: null, resolved, pushes, wins, dates: byDay.size, rate: wins / resolved,
    independent: marginal.reduce((product, n) => product * (n / resolved), 1),
    low: Math.min(...sensitivity), high: Math.max(...sensitivity),
  }
}
