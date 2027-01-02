import type { LatestSlate, RollingLine } from './data'
import type { LabSnapshot, Stats, JointReport } from './slateLab'

const targets: (keyof Stats)[] = ['pts', 'reb', 'ast']

const count = (v: number) => Number.isSafeInteger(v) && v >= 0
const probability = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1

function verifiedReport(r: JointReport | NonNullable<LabSnapshot['joint']>['tickets'], days: number) {
  if (!r || !count(r.n) || !count(r.dates) || r.dates > Math.min(days, r.n) ||
      !!r.n !== !!r.dates || !r.counts || !Object.values(r.counts).every(count)) return false
  if ('games' in r && r.games !== r.n + Object.values(r.counts).reduce((a,b) => a+b, 0)) return false
  if (r.n < 30 || r.dates < 5) return r.metrics === null
  const m = r.metrics
  if (!m || !count(m.wins) || m.wins > r.n) return false
  if ('roi' in m) return Number.isFinite(m.units) && Number.isFinite(m.roi) &&
    Math.abs(m.units / r.n - m.roi) <= 0.005 / r.n + 0.000051
  return [m.forecast, m.independent, m.brier, m.reference].every(probability) &&
    m.observed === m.wins / r.n && Math.abs(m.brier - m.reference - m.delta) < 1e-10 &&
    (r.dates < 10 ? m.low === null && m.high === null :
      Number.isFinite(m.low) && Number.isFinite(m.high) && m.low <= m.high)
}

function verifiedEvidence(data: LabSnapshot) {
  const { joint, coverage: c, days } = data
  if (joint && (![joint.historical, joint.prospective, joint.tickets].every(r => verifiedReport(r, days.length)) ||
      joint.historical.games !== new Set(days.flatMap(d => d.rows.map(r => r[4]))).size ||
      joint.tickets.n > joint.prospective.n)) return false
  if (!c) return true
  return c.dates === days.length && [c.archived, c.captures].every(x => count(x) && x <= days.length) &&
    (c.captures === 0 ? c.latestAt === null && c.latestDate === null && c.afterScheduleMinutes === null :
      days.some(d => d.date === c.latestDate) && Number.isFinite(Date.parse(c.latestAt)) &&
      Math.trunc((Date.parse(c.latestAt) - Date.parse(c.latestDate + 'T20:00:00Z')) / 60000) === c.afterScheduleMinutes)
}

/** Fail closed across independently published caches, even for same-date reruns. */
export function alignedLab(data: LabSnapshot, latest: LatestSlate, lines: RollingLine[], model: string) {
  if (!latest || data?.version !== 'v1' || data.model !== model || latest.model_revision !== model ||
      data.dataset !== latest.dataset_revision || data.date !== latest.date ||
      data.players.length !== latest.n_players || !latest.n_players || !lines.length ||
      new Set(data.players.map(p => p.game)).size !== latest.n_games ||
      data.players.length !== latest.predictions.length || !data.days.length ||
      !/^[a-f0-9]{40}$/.test(data.source)) return false
  const slate = new Map(latest.predictions.map(r => [r.player_id, r]))
  if (slate.size !== latest.n_players || !verifiedEvidence(data)) return false
  for (const p of data.players) {
    const r = slate.get(p.id)
    if (!r || p.date !== data.date || p.team !== r.team || p.opponent !== r.opponent ||
        p.home !== r.home || p.name !== r.player_name || p.generated !== latest.generated_at ||
        !targets.every(t => Math.abs(r[`pred_${t}`] - p.pred[t]) <= .00500001) ||
        ![p.sample, p.appearances, p.short].every(v => Number.isSafeInteger(v) && v >= 0) ||
        !p.errors.every(e => targets.every(t => Number.isFinite(e[t]))) ||
        (p.availability !== null && (!Number.isFinite(p.availability) || p.availability < 0 || p.availability > 1)) ||
        ![p.avgMinutes,p.expectedMinutes,p.games,p.rest].every(v => v === null || (Number.isFinite(v) && v >= 0)) ||
        (p.qualified && (p.avgMinutes < 15 || p.games < 1 || p.rest == null || p.rest > 10 ||
          !p.tip || Date.parse(p.generated) >= Date.parse(p.tip))) ||
        p.appearances !== p.errors.length || p.appearances > p.sample ||
        p.short > p.appearances || p.qualified !== !!p.hist) return false
    slate.delete(p.id)
  }
  const latestDay = data.days.at(-1).date
  const byDate = new Map(lines.map(m => [m.date, m]))
  if (lines.some(m => m.date > latestDay) || byDate.get(latestDay)?.rolling_30d.days !== data.days.length) return false
  return data.days.every(({date,rows}, i) => {
    const m = byDate.get(date)
    if (!m || (i && data.days[i-1].date >= date) || Date.parse(latestDay) - Date.parse(date) >= 30*86400000 ||
        rows.length !== m.n_predicted || rows.filter(r => r[13]).length !== m.n_restricted ||
        rows.filter(r => r[11] === 'missing_game').length !== m.n_missing_game_not_ingested ||
        rows.filter(r => r[11] === 'no_player').length !== m.n_missing_player_did_not_play) return false
    const scored = rows.filter(r => r[11] === 'scored')
    return scored.length === m.n_with_actuals && targets.every((t, j) =>
      !scored.length || Math.abs(scored.reduce((s, r) => s + Math.abs(r[15][j] - r[17][j]), 0)
        / scored.length - m.mae[t]) < 1e-9)
  })
}
