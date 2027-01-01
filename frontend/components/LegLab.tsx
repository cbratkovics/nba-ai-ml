'use client'

import { useEffect, useMemo, useState } from 'react'
import { Plus, RotateCcw, X } from 'lucide-react'
import PlayerPicker from '@/components/PlayerPicker'
import { lockReason, type Candidate, type ResultDay } from '@/lib/slateLab'
import { checkLeg, jointScenario, parseLine, type Draft, type Leg } from '@/lib/legs'

const blank: Draft = { player: null, stat: 'pts', side: 'over', line: '', price: '' }
const pct = (x: number) => (x * 100).toFixed(1) + '%'
const control = 'mt-1 w-full rounded-lg border border-white/20 bg-background p-2 text-base text-text-primary'
const action = 'inline-flex items-center gap-2 rounded-lg border border-white/20 px-3 py-2 text-sm hover:bg-white/10'

function example(players: Candidate[], now?: number): Draft[] {
  // Select a typical scoring profile in the latest game. Never rank by modeled win rate.
  const pool = players.filter(p => p.qualified && p.hist && (now == null || !lockReason(p, now)))
    .sort((a, b) => (b.tip ?? '').localeCompare(a.tip ?? '') || Math.abs(a.pred.pts - 16) - Math.abs(b.pred.pts - 16))
  const first = pool[0]
  if (!first) return now == null ? [blank] : example(players)
  const next = pool.find(p => p.game === first.game && p.home !== first.home)
  return (next ? [first, next] : [first]).map((player, i) => ({
    player, stat: 'pts', line: String(Math.max(0, Math.floor(player.pred.pts)) + .5),
    side: i ? 'under' : 'over', price: '-110',
  }))
}

function Estimate({ check, days }: { check: ReturnType<typeof checkLeg>; days: ResultDay[] }) {
  const { leg, estimate: s, price } = check
  if (!leg) return null
  if (!s) return <p className="text-warning">Need at least 100 comparable replay outcomes.</p>
  const { player, stat, line, side } = leg
  const recent = days.filter(d => d.date < player.date).flatMap(d => d.rows)
    .filter(r => r.id === player.id && r.status === 'scored' && r.actual)
  const wins = recent.filter(r => side === 'over' ? r.actual![stat] > line : r.actual![stat] < line).length
  const pushes = recent.filter(r => r.actual![stat] === line).length
  const losses = s.count - s.wins - s.push
  return (
    <div className="space-y-3 tabular-nums">
      <div className="grid grid-cols-2 gap-3 rounded-lg bg-white/5 p-3">
        <div>
          <div className="text-xs text-text-secondary">Win if played, no push</div>
          <strong className="text-xl text-secondary">{s.rate == null ? 'Withheld' : pct(s.rate)}</strong>
        </div>
        <div>
          <div className="text-xs text-text-secondary">Raw break-even</div>
          <strong className="text-xl">{price == null ? 'N/A' : pct(price)}</strong>
        </div>
      </div>
      {s.rate == null ? <p className="text-warning">Too few examples on one side of this line. Need five each way.</p> : (
        <div>
          <div aria-hidden="true" className="mb-2 flex h-2 w-full overflow-hidden rounded-full">
            <span className="bg-secondary" style={{ width: pct(s.wins / s.count) }} />
            <span className="bg-warning" style={{ width: pct(s.push / s.count) }} />
            <span className="flex-1 bg-white/30" />
          </div>
          <div className="flex flex-wrap justify-between gap-2 text-xs">
            <span className="text-secondary">Win {pct(s.wins / s.count)}</span>
            <span className="text-warning">Push {pct(s.push / s.count)}</span>
            <span>Loss {pct(losses / s.count)}</span>
          </div>
        </div>
      )}
      <p className="text-text-secondary">
        Replay scenarios span {s.low} to {s.high} at the 10th and 90th percentiles ({s.count.toLocaleString('en-US')} samples).
        {recent.length > 0 && <> Across {recent.length} recent box scores for this player, the chosen side would
          have won {wins}, pushed {pushes} and lost {recent.length - wins - pushes} at this line.</>}
      </p>
    </div>
  )
}

function Joint({ checks, days }: { checks: ReturnType<typeof checkLeg>[]; days: ResultDay[] }) {
  if (checks.length < 2) return null
  const review = checks.every(c => c.review)
  const result = checks.every(c => c.leg && c.estimate?.rate != null && c.review === review)
    ? jointScenario(checks.map(c => c.leg!), days)
    : { error: 'Use valid legs with sufficient support from the same game. Keep review and pregame legs separate.' }
  return (
    <section className="glass-card space-y-3 p-4 sm:p-6" aria-live="polite">
      <h2 className="text-xl font-semibold">What if these legs move together?</h2>
      {result.error ? <p className="text-warning">{result.error}</p> : 'wins' in result && <>
        <p className="text-sm text-warning">{review && 'Review only · '}Experimental same-game simulation · Recent games only</p>
        <div className="grid gap-4 sm:grid-cols-3">
          <div><span className="text-sm text-text-secondary">All legs won</span>
            <p className="text-xl font-semibold text-secondary">{result.wins} of {result.resolved} games</p></div>
          {Math.min(result.wins, result.resolved - result.wins) < 5
            ? <p className="text-sm text-warning sm:col-span-2">
                Too few successes or failures to compare rates. Even zero observed successes cannot rule out an outcome.
              </p>
            : <>
              <div><span className="text-sm text-text-secondary">Paired vs. independent</span>
                <p className="text-xl font-semibold">{pct(result.rate)} vs. {pct(result.independent)}</p></div>
              <div><span className="text-sm text-text-secondary">Omitting one date at a time</span>
                <p className="text-xl font-semibold">{pct(result.low)} to {pct(result.high)}</p></div>
            </>}
        </div>
        <p className="text-sm text-text-secondary">
          Both comparisons use the same matched games across {result.dates} dates, excluding {result.pushes} with a push.
          The paired rate keeps errors together. The independent rate multiplies each leg’s win share in that sample.
          The range shows sensitivity to one date. Differences can reflect noise. These frequencies cannot establish a
          payout, true parlay odds or profitability.
        </p>
      </>}
    </section>
  )
}

export default function LegLab({ players, days }: { players: Candidate[]; days: ResultDay[] }) {
  const [now, setNow] = useState<number | null>(null)
  const [edits, setEdits] = useState<Draft[] | null>(null)
  const options = useMemo(() => [...players].sort((a, b) => a.name.localeCompare(b.name, 'en-US')), [players])
  useEffect(() => {
    const update = () => setNow(Date.now())
    update()
    const timer = window.setInterval(update, 10000)
    window.addEventListener('focus', update)
    return () => { window.clearInterval(timer); window.removeEventListener('focus', update) }
  }, [])
  const drafts = edits ?? example(players, now)
  const checks = drafts.map(d => checkLeg(d, !d.player ? 'Choose a player' :
    now == null ? 'Checking game time' : lockReason(d.player, now)))
  function change(index: number, patch: Partial<Draft>) {
    setEdits(drafts.map((row, i) => i === index ? { ...row, ...patch } : row))
  }
  return (
    <div className="space-y-5">
      <section className="glass-card space-y-4 p-4 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-xl font-semibold">{edits ? 'Your scenario' : 'Hypothetical example'}</h2>
          <button type="button" className={action} onClick={() => setEdits(null)}>
            <RotateCcw aria-hidden size={16} /> Reset example
          </button>
        </div>
        <p className="text-sm text-text-secondary">
          Edit up to four player lines. Example lines are rounded near the projection with invented prices.
          Inputs stay in this browser. No live prices, injury feed or bet placement.
          Each estimate assumes the player appears. Pushes drop out of the price comparison.
        </p>
        <div className="grid items-start gap-4 lg:grid-cols-2">
          {drafts.map(({ player, stat, line, side, price }, i) => {
            const c = checks[i]
            return (
              <fieldset key={i} className="min-w-0 space-y-3 rounded-xl border border-white/10 bg-black/20 p-3 text-sm sm:p-4">
                <legend className="sr-only">Leg {i + 1}</legend>
                <div className="flex items-start gap-2">
                  <div className="min-w-0 flex-1">
                    <PlayerPicker label={'Leg ' + (i + 1)} players={options} value={player}
                      onChange={p => change(i, { player: p, line: '', price: '' })} />
                  </div>
                  {drafts.length > 1 && <button type="button" aria-label={'Remove leg ' + (i + 1)}
                    className="rounded-lg p-3 hover:bg-white/10" onClick={() => setEdits(drafts.filter((_, j) => j !== i))}>
                    <X aria-hidden size={18} />
                  </button>}
                </div>
                {c.lock && <p className="text-warning" role="status">{c.lock}{c.review && ' · Review only'}</p>}
                <div className="grid grid-cols-2 gap-2 text-text-secondary sm:grid-cols-4">
                  <label>Stat<select className={control} value={stat}
                    onChange={e => change(i, { stat: e.target.value as Leg['stat'], line: '', price: '' })}>
                    <option value="pts">Points</option><option value="reb">Rebounds</option><option value="ast">Assists</option>
                  </select></label>
                  <label>Side<select className={control} value={side}
                    onChange={e => change(i, { side: e.target.value as Leg['side'], price: '' })}>
                    <option value="over">Over</option><option value="under">Under</option>
                  </select></label>
                  <label>Line<input className={control} inputMode="decimal" placeholder="12.5" value={line}
                    aria-invalid={!!line && parseLine(line) == null} onChange={e => change(i, { line: e.target.value, price: '' })} /></label>
                  <label>US price<input className={control} placeholder="Optional" value={price}
                    aria-invalid={!!price && c.price == null} onChange={e => change(i, { price: e.target.value })} /></label>
                </div>
                {parseLine(line) == null && <p className={line ? 'text-warning' : 'text-text-secondary'}>Enter a positive whole or half line.</p>}
                {price && c.price == null && <p className="text-warning">Use integer American odds of +100 or higher, or -100 or lower.</p>}
                {player && <p>
                  Forecast <strong>{player.pred[stat].toFixed(1)}</strong> · Last 10 <strong>{player.baseline?.[stat]?.toFixed(1) ?? 'N/A'}</strong>
                  <span className="block text-text-secondary">Box scores in {player.appearances} of {player.sample} prior forecasts.
                    {' '}{player.short} under 10 minutes.</span>
                </p>}
                <div aria-live="polite"><Estimate check={c} days={days} /></div>
              </fieldset>
            )
          })}
        </div>
        {drafts.length < 4 && <button type="button" className={action} onClick={() => setEdits([...drafts, blank])}>
          <Plus aria-hidden size={16} /> Add leg
        </button>}
      </section>
      <Joint checks={checks} days={days} />
      <details className="glass-card space-y-3 p-4 text-sm text-text-secondary sm:p-6">
        <summary className="cursor-pointer font-semibold text-text-primary">How the scenarios work</summary>
        <p>
          Each single leg adds 2025-26 replay errors to the forecast. The pool requires a prior appearance this season within 10 days. It groups players by last-10 average minutes
          (15 to under 25, 25 to under 32, or 32+) and predictions (bins of five points, two rebounds or two assists).
          Nearby prediction bins within the same group fill small pools. Outcomes round to whole numbers with a floor of zero.
          Break-even uses the single price as entered, including any bookmaker margin. It does not remove that margin.
        </p>
        <p>
          The separate joint test uses recent scored nights before this slate. Each game supplies at most one match.
          For each player it finds a distinct home or away counterpart within five average minutes and within
          eight projected points, three rebounds or two assists for the chosen stats. The closest overall assignment
          transfers actual minus forecast together for each player, rounded as above.
          The test requires 30 resolved games across at least five dates.
          Different rosters and limited samples make this a sensitivity check only.
        </p>
      </details>
    </div>
  )
}
