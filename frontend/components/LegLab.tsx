'use client'

import { useMemo, useState } from 'react'
import { Plus, RotateCcw, X } from 'lucide-react'
import { useSlateClock } from '@/lib/useSlateClock'
import PlayerPicker from '@/components/PlayerPicker'
import { lockReason, type Candidate, type ResultDay } from '@/lib/slateLab'
import { breakEven, checkLeg, checkTicket, editLeg, nearbyLines, parseLine, type Draft } from '@/lib/legs'

const blank: Draft = { player: null, stat: 'pts', side: 'over', line: '', price: '' }
const pct = (x: number) => (x * 100).toFixed(1) + '%'
const control = 'mt-1 w-full rounded-lg border border-white/20 bg-background p-2 text-base text-text-primary'
const action = 'inline-flex items-center gap-2 rounded-lg border border-white/20 px-3 py-2 text-sm hover:bg-white/10'
const invalidPrice = 'Use integer American odds of +100 or higher, or -100 or lower.'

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
  const { leg, estimate: s, price, normalized, review } = check
  if (!leg) return null
  if (!s) return <p className="text-warning">Need at least 100 comparable replay outcomes.</p>
  const { player, stat, line, side } = leg
  const recent = days.filter(d => d.date < player.date).flatMap(d => d.rows)
    .filter(r => r.id === player.id && r.status === 'scored' && r.actual)
  const wins = recent.filter(r => side === 'over' ? r.actual![stat] > line : r.actual![stat] < line).length
  const pushes = recent.filter(r => r.actual![stat] === line).length
  const losses = s.count - s.wins - s.push
  const nearby = nearbyLines(leg)
  return (
    <div className="space-y-3 tabular-nums">
      <div className="grid grid-cols-2 gap-3 rounded-lg bg-white/5 p-3">
        <div>
          <div className="text-xs text-text-secondary">Win if played, no push</div>
          <strong className="text-xl text-secondary">{s.rate == null ? 'Withheld' : pct(s.rate)}</strong>
        </div>
        {!review && <div>
          <div className="text-xs text-text-secondary">Raw break-even</div>
          <strong className="text-xl">{price == null ? 'N/A' : pct(price)}</strong>
        </div>}
        {normalized != null && <p className="col-span-2 border-t border-white/10 pt-2">
          No-vig benchmark for {side} <strong>{pct(normalized)}</strong>
          <span className="mt-1 block text-xs text-text-secondary">
            Both prices are normalized to 100%. The raw rate is still the threshold at your price.
          </span>
        </p>}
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
      {nearby.length > 0 && <p className="text-text-secondary">
        Moving the line by one unit gives{' '}
        {nearby.map(item => pct(item.rate) + ' at ' + item.line).join(' and ')}.
        {' '}Same replay sample, excluding pushes at each line.
      </p>}
      <p className="text-text-secondary">
        Replay scenarios span {s.low} to {s.high} at the 10th and 90th percentiles ({s.count.toLocaleString('en-US')} samples).
        {recent.length > 0 && <> Across {recent.length} recent box scores for this player, the chosen side would
          have won {wins}, pushed {pushes} and lost {recent.length - wins - pushes} at this line.</>}
      </p>
    </div>
  )
}

function TicketPrice({ rate, low, high }: { rate: number; low: number; high: number }) {
  const [text, setText] = useState('')
  const threshold = breakEven(text)
  return (
    <div className="space-y-2 rounded-lg border border-white/15 p-3 text-sm">
      <div className="grid gap-3 sm:grid-cols-3 sm:items-end">
        <label className="text-text-secondary">Offered ticket price
          <input className={control} placeholder="Optional, American odds" autoComplete="off" value={text}
            aria-invalid={!!text && threshold == null} onChange={e => setText(e.target.value)} />
        </label>
        {threshold != null && <>
          <div><span className="text-text-secondary">Ticket break-even</span>
            <p className="text-xl font-semibold">{pct(threshold)}</p></div>
          <div><span className="text-text-secondary">Paired scenario rate</span>
            <p className="text-xl font-semibold">{pct(rate)}</p></div>
        </>}
      </div>
      {text && threshold == null && <p className="text-warning">{invalidPrice}</p>}
      {threshold != null && low <= threshold && high >= threshold &&
        <p className="text-warning">Break-even falls inside the range from omitting one date at a time.</p>}
      <p className="text-text-secondary">
        Use the price offered for all legs together. This assumes every player appears and no leg is void.
        Any edit to a leg clears the ticket price. A simulated difference cannot establish an advantage.
      </p>
    </div>
  )
}

function Joint({ checks, days }: { checks: ReturnType<typeof checkLeg>[]; days: ResultDay[] }) {
  if (checks.length < 2) return null
  const { review, result, priceable } = checkTicket(checks, days)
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
        {priceable ? <TicketPrice rate={result.rate} low={result.low} high={result.high} /> :
          !review && checks.some(c => Number.isInteger(c.leg?.line)) && <p className="text-warning">
            Ticket pricing requires half lines. A push on a whole line can change which legs count and the price.
          </p>}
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
  const now = useSlateClock(players)
  const [edits, setEdits] = useState<Draft[] | null>(null)
  const [revision, setRevision] = useState(0)
  const options = useMemo(() => [...players].sort((a, b) => a.name.localeCompare(b.name, 'en-US')), [players])
  const drafts = edits ?? example(players, now)
  const checks = drafts.map(d => checkLeg(d, !d.player ? 'Choose a player' :
    now == null ? 'Checking game time' : lockReason(d.player, now)))
  function replace(rows: Draft[] | null) {
    setEdits(rows)
    setRevision(n => n + 1)
  }
  function change(index: number, patch: Partial<Draft>) {
    replace(drafts.map((row, i) => i === index ? editLeg(row, patch) : row))
  }
  return (
    <div className="space-y-5">
      <section className="glass-card space-y-4 p-4 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-xl font-semibold">{edits ? 'Your scenario' : 'Hypothetical example'}</h2>
          <button type="button" className={action} onClick={() => replace(null)}>
            <RotateCcw aria-hidden size={16} /> Reset example
          </button>
        </div>
        <p className="text-sm text-text-secondary">
          Edit up to four player lines. Example lines are rounded near the projection with invented prices.
          Inputs stay in this browser. No live prices, injury feed or bet placement.
          Each estimate assumes the player appears. Pushes drop out of the price comparison.
        </p>
        <div className="grid items-start gap-4 lg:grid-cols-2">
          {drafts.map(({ player, stat, line, side, price, opposite = '' }, i) => {
            const c = checks[i]
            return (
              <fieldset key={i} className="min-w-0 space-y-3 rounded-xl border border-white/10 bg-black/20 p-3 text-sm sm:p-4">
                <legend className="sr-only">Leg {i + 1}</legend>
                <div className="flex items-start gap-2">
                  <div className="min-w-0 flex-1">
                    <PlayerPicker label={'Leg ' + (i + 1)} players={options} value={player}
                      onChange={p => change(i, { player: p })} />
                  </div>
                  {drafts.length > 1 && <button type="button" aria-label={'Remove leg ' + (i + 1)}
                    className="rounded-lg p-3 hover:bg-white/10" onClick={() => replace(drafts.filter((_, j) => j !== i))}>
                    <X aria-hidden size={18} />
                  </button>}
                </div>
                {c.lock && <p className="text-warning" role="status">
                  {c.lock}{c.review && ' · Review only. Price comparisons are paused.'}
                </p>}
                <div className="grid grid-cols-2 gap-2 text-text-secondary sm:grid-cols-4">
                  <label>Stat<select className={control} value={stat}
                    onChange={e => change(i, { stat: e.target.value as Draft['stat'] })}>
                    <option value="pts">Points</option><option value="reb">Rebounds</option><option value="ast">Assists</option>
                  </select></label>
                  <label>Side<select className={control} value={side}
                    onChange={e => change(i, { side: e.target.value as Draft['side'] })}>
                    <option value="over">Over</option><option value="under">Under</option>
                  </select></label>
                  <label>Line<input className={control} inputMode="decimal" placeholder="12.5" value={line}
                    aria-invalid={!!line && parseLine(line) == null} onChange={e => change(i, { line: e.target.value })} /></label>
                  <label>US price<input className={control} placeholder="Optional" autoComplete="off" value={price}
                    aria-invalid={!!price && c.price == null} onChange={e => change(i, { price: e.target.value })} /></label>
                </div>
                {parseLine(line) == null && <p className={line ? 'text-warning' : 'text-text-secondary'}>Enter a positive whole or half line.</p>}
                {price && c.price == null && <p className="text-warning">{invalidPrice}</p>}
                {!c.lock && c.estimate?.rate != null && c.price != null && <>
                  <div className="grid grid-cols-2 items-end gap-2 text-text-secondary">
                    <label>Opposite price ({side === 'over' ? 'under' : 'over'})
                      <input className={control} placeholder="Optional" autoComplete="off" value={opposite}
                        aria-invalid={!!opposite && c.normalized == null}
                        onChange={e => change(i, { opposite: e.target.value })} />
                    </label>
                    <p className="pb-1 text-xs">Enter both prices for the same line, book and time to estimate the no-vig benchmark.</p>
                  </div>
                  {opposite && c.normalized == null && <p className="text-warning">{c.opposite == null ?
                    invalidPrice : 'The two implied rates add to less than 100%. Check the line and both prices.'}</p>}
                </>}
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
        {drafts.length < 4 && <button type="button" className={action} onClick={() => replace([...drafts, blank])}>
          <Plus aria-hidden size={16} /> Add leg
        </button>}
      </section>
      <Joint key={revision + ':' + drafts.map(d => d.player?.id).join(',')} checks={checks} days={days} />
      <details className="glass-card space-y-3 p-4 text-sm text-text-secondary sm:p-6">
        <summary className="cursor-pointer font-semibold text-text-primary">How the scenarios work</summary>
        <p>
          Each single leg adds 2025-26 replay errors to the forecast. The pool requires a prior appearance this season within 10 days. It groups players by last-10 average minutes
          (15 to under 25, 25 to under 32, or 32+) and predictions (bins of five points, two rebounds or two assists).
          Nearby prediction bins within the same group fill small pools. Outcomes round to whole numbers with a floor of zero.
          Raw break-even keeps the bookmaker margin. The no-vig benchmark divides the selected side’s
          implied probability by the sum of both sides’ implied probabilities. This assumes proportional margin.
          Neighboring lines show sensitivity only when both tails have at least five examples.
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
