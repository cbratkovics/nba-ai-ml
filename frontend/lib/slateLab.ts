export type Stats = { pts: number; reb: number; ast: number }
export type Forecast = {
  id: number; name: string; team: string; opponent: string; game: string; home: boolean
  pred: Stats; baseline: Stats | null; avgMinutes: number | null; games: number | null
  rest: number | null; qualified: boolean; tip: string | null
}
export type Result = Forecast & {
  preTip: boolean
  status: 'scored' | 'no_player' | 'missing_game'
  actual: Stats | null; minutes: number | null; restricted: boolean
}
export type ResultDay = { date: string; rows: Result[] }
export type Candidate = Forecast & {
  date: string; generated: string
  sample: number; appearances: number; short: number; expectedMinutes: number | null
  errors: Stats[]
  availability: number | null; hist: Record<keyof Stats, number[]> | null
}

/** Use the browser clock so a cached page cannot stay actionable after the scheduled tip. */
export function lockReason(player: Candidate, now: number): string | null {
  const generated = Date.parse(player.generated), tip = Date.parse(player.tip ?? '')
  if (!Number.isFinite(tip) || !Number.isFinite(generated) || generated >= tip) return 'Unverified pregame timing'
  if (!player.qualified) return 'Outside pregame filter'
  if (!Number.isFinite(now) || generated > now) return 'Check publication time'
  if (now >= tip) return 'Game started'
  if (now - generated > 36 * 3600000) return 'Stale forecast'
  return null
}

type Tuple = [number, number, number]
export type Packed = [
  number, string, string, string, string, boolean, number | null, number | null, number | null, boolean,
  string | null, Result['status'], number | null, boolean, boolean, Tuple, Tuple | null, Tuple | null,
]
export type Reliability = {
  n: number; brier: number | null; reference: number | null
  bins: {start: number; n: number; forecast: number; observed: number}[]
}
type Evaluation = {n: number; dates: number; counts: Record<string, number>}
export type JointReport = Evaluation & {
  games: number
  metrics: null | {
    wins: number; observed: number; forecast: number; independent: number
    brier: number; reference: number; delta: number; low: number | null; high: number | null
  }
}
export type LabSnapshot = {
  version: string; date: string; model: string; dataset: string; invocation: string; source: string
  calibrationRows: number; players: Candidate[]; days: {date: string; rows: Packed[]}[]
  checks: Record<keyof Stats, Reliability>
  roles: { n: number; mae: number | null; baseline: number | null; presence: Reliability }
  coverage?: {
    dates: number; archived: number; captures: number; latestDate: string | null
    latestAt: string | null; afterScheduleMinutes: number | null
  }
  joint?: {
    historical: JointReport; prospective: JointReport
    tickets: Evaluation & {metrics: {wins: number; units: number; roi: number} | null}
  }
  prospective: {n: number; dates?: number; counts: Record<string, number>; metrics: Reliability | null}
}

const stats = (v: Tuple | null) => v && { pts: v[0], reb: v[1], ast: v[2] }
const validStats = (v: Tuple) => v?.length === 3 && v.every(Number.isFinite)

export function unpack(days: LabSnapshot['days']): ResultDay[] {
  return days.map(({date, rows}) => {
    const ids = new Set<number>()
    return {date, rows: rows.map(row => {
      const [id,name,team,opponent,game,home,avgMinutes,games,rest,qualified,tip,status,minutes,
        restricted,preTip,pred,baseline,actual] = row
      if (row.length !== 18 || ids.has(id) || !Number.isSafeInteger(id) || !name || !game ||
          !['scored','missing_game','no_player'].includes(status) ||
          ![preTip,qualified,home,restricted].every(v => typeof v === 'boolean') ||
          !validStats(pred) || (baseline !== null && !validStats(baseline)) ||
          (status === 'scored' ? !validStats(actual) || !Number.isFinite(minutes) :
            actual !== null || minutes !== null || restricted) ||
          (qualified && (!preTip || !Number.isFinite(avgMinutes) || avgMinutes < 15 || games < 1 || !Number.isFinite(rest) || rest < 0 || rest > 10))) {
        throw Error('Inconsistent nightly results')
      }
      ids.add(id)
      return {id,name,team,opponent,game,home,avgMinutes,games,rest,qualified,tip,status,minutes,
        restricted,preTip,pred: stats(pred),baseline: stats(baseline),actual: stats(actual)}
    })}
  })
}
