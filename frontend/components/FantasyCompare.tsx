'use client'

import { useEffect, useMemo, useState } from 'react'
import { useSlateClock } from '@/lib/useSlateClock'
import PlayerPicker from '@/components/PlayerPicker'
import { lockReason, type Candidate, type ResultDay, type Stats } from '@/lib/slateLab'
import { errorRange, profile, rankHistory, readWeights, score, startCall, startHistory, type LineupStatus } from '@/lib/fantasy'

const sum = { pts: '1', reb: '1', ast: '1' }
const presets = {
  'P + R + A': sum, Points: { ...sum, reb: '0', ast: '0' },
  Rebounds: { ...sum, pts: '0', ast: '0' }, Assists: { ...sum, pts: '0', reb: '0' },
}
const keys = ['pts', 'reb', 'ast'] as const
const labels = { pts: 'Points', reb: 'Rebounds', ast: 'Assists' }
const fmt = (n: number | null) => n == null ? 'N/A' : n.toFixed(1)
const signed = (n: number) => {
  const rounded = Number(fmt(n))
  return (rounded > 0 ? '+' : '') + fmt(rounded)
}
const count = (n: number) => n.toLocaleString('en-US')
const pct = (n: number | null) => n == null ? 'N/A' : (n * 100).toFixed(1) + '%'

function History({ days, weights }: { days: ResultDay[]; weights: Stats }) {
  const { all, nearby, slates, qualified, matched } = useMemo(() => rankHistory(days, weights), [days, weights])
  const check = useMemo(() => startHistory(days, weights), [days, weights])
  return (
    <section className="glass-card space-y-3 p-4 sm:p-6">
      <h2 className="text-xl font-semibold">How often did the higher projection win?</h2>
      {all.pairs ? <>
        <p className="text-sm text-text-secondary">
          {days[0].date} to {days[days.length - 1].date} · {slates} slates.
          {' '}{count(matched)} of {count(qualified)} qualifying player-games had
          both a box score and a last-10 average. These rankings use your weights and the original forecasts.
          This first table covers all qualifying comparisons before the start filters.
        </p>
        <table className="w-full text-right text-sm tabular-nums">
          <thead className="text-text-secondary">
            <tr><th className="text-left">Matchup</th><th>Pairs</th><th>Model</th><th>Last 10</th></tr>
          </thead>
          <tbody>
            {[all, nearby].map((r, i) => (
              <tr key={i} className="border-t border-white/10">
                <th scope="row" className="py-3 text-left font-normal">{i ? 'Close calls' : 'All pairs'}</th>
                <td>{count(r.pairs)}</td>
                <td className="text-secondary">{r.pairs ? pct(r.model / r.pairs) : 'N/A'}</td>
                <td>{r.pairs ? pct(r.baseline / r.pairs) : 'N/A'}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-sm text-text-secondary">
          Close calls are within 10% of the higher model projection. Each pair on the same slate counts once.
          Actual ties drop out and prediction ties get half credit. Players appear in many pairs, so these
          comparisons overlap. They cannot measure lineup wins or the cost of missed games.
        </p>
      </> : <p className="text-text-secondary">No qualifying pairs with distinct outcomes for these weights.</p>}
      <h3 className="border-t border-white/10 pt-4 font-semibold">When the start rule picked a player</h3>
      <p className="text-sm text-text-secondary">
        Using earlier dates in this window, the default rule without your status or minutes changes
        produced {count(check.calls)} suggestions in {count(check.eligible)} pregame pairs
        {check.eligible > 0 && ' (' + pct(check.calls / check.eligible) + ')'}. The model and last-10 average
        must agree on these pairs, so this measures a shared choice.
      </p>
      {check.calls > 0 && <div className="grid gap-3 sm:grid-cols-2">
        {[check.both, check.zero].map(({ wins, pairs }, i) => (
          <div key={i} className="rounded-lg bg-white/5 p-3 text-sm">
            <p className="text-text-secondary">{i ? 'Missing player counts as zero' : 'Both had box scores'}</p>
            <p className="mt-1 font-semibold tabular-nums">{pairs ?
              pct(wins / pairs) + ' correct · ' + count(wins) + ' of ' + count(pairs) :
              'No resolved pairs'}</p>
          </div>
        ))}
      </div>}
      <p className="text-sm text-text-secondary">
        This retrospective check uses corrected box scores and your weights. Each date uses only earlier dates
        in this window, so history starts empty. The second scenario also includes missing player rows when
        the game was recorded. Both exclude tied outcomes and {count(check.missing)} suggestions missing
        a game result. Late corrections may have been unavailable at decision time.
      </p>
      <p className="text-xs leading-relaxed text-text-secondary">
        The pregame screen requires a forecast before tip, at least 15 minutes on average over the last ten
        appearances, a game this season and an appearance in the past ten days.
      </p>
    </section>
  )
}

type Selection = { index: number; minutes: number | null; lineup: LineupStatus }
const selectPlayer = (index: number): Selection => ({ index, minutes: null, lineup: 'unknown' })
type Props = { players: Candidate[]; days: ResultDay[] }

export default function FantasyCompare({ players, days }: Props) {
  const now = useSlateClock(players)
  const [inputs, setInputs] = useState(sum)
  const weights = useMemo(() => readWeights(inputs), [inputs])
  const sorted = useMemo(() => [...players].sort((a, b) =>
    score(b.pred, { pts: 1, reb: 1, ast: 1 }) - score(a.pred, { pts: 1, reb: 1, ast: 1 })), [players])
  const [selected, setSelected] = useState<Selection[]>([selectPlayer(0), selectPlayer(1)])
  useEffect(() => {
    const time = Date.now()
    const available = sorted.map((_, i) => i).filter(i => !lockReason(sorted[i], time))
    setSelected((available.length >= 2 ? available.slice(0, 2) : [0, 1]).map(selectPlayer))
  }, [sorted])

  if (players.length < 2) return <p>Two different players are needed to compare a slate.</p>
  const pair = selected.map((s, i) => sorted[s.index] ?? sorted[i])
  const profiles = weights && pair.map((player, i) => profile(player, weights, selected[i].minutes, selected[i].lineup))
  const blocks = pair.map(p => now === null ? 'Checking game times' : lockReason(p, now))
  const result = profiles && startCall(profiles[0], profiles[1], blocks[0] || blocks[1])
  const change = (slot: number, value: Selection) => setSelected(current => current.map((v, i) => i === slot ? value : v))
  const rows: [string, (p: ReturnType<typeof profile<Candidate>>) => string][] = [
    ['Original projection', p => fmt(p.model)],
    ['Last 10', p => fmt(p.baseline)],
    ['Pts / reb / ast', p => keys.map(k => fmt(p.player.pred[k])).join(' / ')],
    ['Avg. miss', p => fmt(p.mae) + ' (' + p.player.errors.length + ')'],
    ['Middle 50% of errors', p => {
      const range = errorRange(p.player.errors, weights)
      return range ? signed(range.low) + ' to ' + signed(range.high) : 'Need 8 games'
    }],
    ['Minutes if active', p => fmt(p.player.expectedMinutes)],
    ['Historical estimate of playing', p => pct(p.player.availability)],
    ['Box scores', p => p.player.appearances + ' of ' + p.player.sample],
    ['Under 10 min', p => p.player.short + ' of ' + p.player.appearances],
    ['Days since game', p => fmt(p.player.rest)],
  ]
  return (
    <div className="space-y-5">
      <section className="glass-card space-y-5 p-4 sm:p-6">
        <div>
          <h2 className="text-xl font-semibold">Who fits your lineup?</h2>
          <p className="mt-1 text-sm text-text-secondary">
            Pick two players and choose a category or your league’s weights. Only points, rebounds and assists count here.
          </p>
        </div>
        <div className="grid items-start gap-3 sm:grid-cols-2">
          {pair.map((player, i) => (
            <div key={i} className="min-w-0 space-y-2">
              <PlayerPicker label={i ? 'Player B' : 'Player A'} value={player}
                players={sorted.filter(p => p.id !== pair[1 - i].id)}
                onChange={p => change(i, selectPlayer(sorted.indexOf(p)))} />
              <label className="block text-sm text-text-secondary">
                Your status for {player.name}
                <select className="mt-1 w-full rounded-lg border border-white/15 bg-background p-2 text-base text-white"
                  value={selected[i].lineup} onChange={e => {
                    const lineup = e.target.value as LineupStatus
                    change(i, { ...selected[i], lineup, minutes: lineup === 'out' ? null : selected[i].minutes })
                  }}>
                  <option value="unknown">Unknown · use history</option>
                  <option value="active">Confirmed active</option>
                  <option value="limited">Limited or questionable</option>
                  <option value="out">Out</option>
                </select>
              </label>
            </div>
          ))}
        </div>
        <p className="text-sm text-text-secondary">
          Check the{' '}
          <a href="https://www.nba.com/players/injury-report" target="_blank" rel="noopener noreferrer" className="text-secondary underline">
            NBA injury report
          </a>{' '}
          for updates. Status is manual and stays in this tab. Changing a player resets that player’s
          status and minutes. Reload to clear both.
        </p>
        <fieldset>
          <legend className="sr-only">Scoring weights</legend>
          <div className="flex flex-wrap gap-2">
            {Object.entries(presets).map(([label, values]) => (
              <button type="button" key={label} aria-pressed={keys.every(k => weights?.[k] === +values[k])}
                className="rounded-lg border border-white/15 px-3 py-2 text-sm hover:bg-white/10 aria-pressed:border-secondary aria-pressed:bg-secondary/10 aria-pressed:text-secondary"
                onClick={() => setInputs(values)}>{label}</button>
            ))}
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2">
            {keys.map(k => (
              <label className="text-sm text-text-secondary" key={k}>
                {labels[k]} ×
                <input type="number" step="0.01" min={0} max={100} inputMode="decimal"
                  className="mt-1 block w-full rounded-lg border border-white/15 bg-background p-2 text-base text-white"
                  value={inputs[k]} onChange={e => setInputs({ ...inputs, [k]: e.target.value })} />
              </label>
            ))}
          </div>
          {!weights && <p className="mt-2 text-sm text-warning" role="alert">
            Enter weights from 0 to 100 with up to two decimals. At least one must be positive.
          </p>}
        </fieldset>
        {profiles && <>
          <div role="status" aria-atomic="true" className="rounded-lg border border-white/10 bg-white/5 p-4">
            <p className={result.lean ? 'font-semibold text-secondary' : 'font-semibold text-warning'}>
              {result.lean ? 'Consider starting ' + result.lean : 'No start suggestion'}
            </p>
            {blocks.some(Boolean) ? pair.map((p, i) => blocks[i] &&
              <p key={i} className="mt-1 text-sm">{p.name} · {blocks[i]}</p>) :
              <p className="mt-1 text-sm">{result.reason}</p>}
          </div>
          <table className="w-full table-fixed text-right text-sm tabular-nums">
            <thead><tr>
              <th className="w-[35%] text-left text-text-secondary">Metric</th>
              {pair.map(p => <th key={p.id} className="break-words pl-2">{p.name}</th>)}
            </tr></thead>
            <tbody>{rows.map(([label, value], i) => (
              <tr key={label} className="border-b border-white/5">
                <th scope="row" className="py-2 text-left font-normal text-text-secondary">{label}</th>
                {profiles.map(p => <td key={p.player.id} className={i ? 'break-words pl-2' : 'break-words pl-2 text-base font-semibold text-secondary sm:text-xl'}>
                  {value(p)}
                </td>)}
              </tr>
            ))}</tbody>
          </table>
          <p className="text-xs leading-relaxed text-text-secondary">
            The original forecast stays fixed when you change status or minutes. Average miss is the mean absolute error
            in your scoring units across each player’s prior scored forecasts (count in parentheses).
            The middle 50% shows past errors from the 25th to 75th percentile. Positive values mean the player
            beat the forecast. This range describes earlier games only. The chance of a box score uses up to 30
            prior forecasts with known game results and similar players’ records. Missing player rows can
            reflect data gaps. Check official injury news and your league’s lock time separately.
          </p>
          <div className="border-t border-white/10 pt-4">
            <h3 className="font-semibold">What if minutes change?</h3>
            <p className="mt-1 text-sm text-text-secondary">
              Start with each player’s last-10 minutes. Move a slider to scale the projection at a constant rate.
              Unknown status uses the historical appearance estimate for the second score, counting a missed game as zero.
              Active assumes the player appears. The second score is unavailable for a limited or questionable player.
            </p>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              {profiles.map(({ player: p, scenario, ifAbsentZero, lineup }, i) => (
                <div className="rounded-lg bg-white/5 p-3 text-sm" key={p.id}>
                  {lineup === 'out' ? (
                    <p>{p.name} · Marked out. This scenario counts zero minutes and a zero score for the lineup slot.</p>
                  ) : <>
                    <label>
                      <span className="flex flex-wrap justify-between gap-1">
                        {p.name} <strong>{fmt(selected[i].minutes ?? p.avgMinutes)} min</strong>
                      </span>
                      <input type="range" min={0} max={Math.max(48, Math.ceil(p.avgMinutes ?? 0), Math.ceil(p.expectedMinutes ?? 0))}
                        step={0.1} disabled={!p.avgMinutes} className="mt-2 h-6 w-full accent-secondary"
                        value={selected[i].minutes ?? p.avgMinutes ?? 0}
                        onChange={e => change(i, { ...selected[i], minutes: Number(e.target.value) })} />
                    </label>
                    <p className="tabular-nums">If active <b>{fmt(scenario)}</b> · Including status <b>{fmt(ifAbsentZero)}</b></p>
                  </>}
                </div>
              ))}
            </div>
            <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-sm text-secondary">
              <button type="button" className="underline disabled:text-text-secondary disabled:no-underline"
                disabled={selected.every(s => s.lineup === 'out') || pair.some((p, i) =>
                  selected[i].lineup !== 'out' && (!p.avgMinutes || p.expectedMinutes == null))}
                onClick={() => setSelected(selected.map((s, i) => s.lineup === 'out' ? s : { ...s, minutes: pair[i].expectedMinutes }))}>
                Try estimated minutes
              </button>
              <button type="button" className="underline"
                onClick={() => setSelected(selected.map(s => ({ ...s, minutes: null })))}>Reset minutes</button>
              <button type="button" className="underline"
                onClick={() => setSelected(selected.map(s => selectPlayer(s.index)))}>Clear status and minutes</button>
            </div>
          </div>
          <details className="text-sm text-text-secondary">
            <summary className="cursor-pointer text-secondary">How the comparison works</summary>
            <p className="mt-2">
              The start suggestion requires two eligible players before tip, agreement between the model,
              last ten and both scenarios, and five scored forecasts each. The original and minutes-adjusted
              gaps must exceed 10% of the leading score and both players’ average misses.
              These are conservative rules of thumb. The minute estimate blends prior observed minutes with
              five games at the last-10 average. Marking a player limited, questionable or out pauses
              suggestions, as does setting zero minutes. Status and minutes apply only to this comparison.
            </p>
          </details>
        </>}
      </section>
      {weights && <History days={days} weights={weights} />}
    </div>
  )
}
