'use client'

import { useEffect, useState } from 'react'
import JointEvidence from '@/components/JointEvidence'
import Link from 'next/link'
import dynamic from 'next/dynamic'
import { unpack, type LabSnapshot, type Reliability, type ResultDay } from '@/lib/slateLab'
import { LINKS, TARGET_LABEL, TARGETS } from '@/lib/data'

const Compare = dynamic(() => import('@/components/FantasyCompare'))
const Legs = dynamic(() => import('@/components/LegLab'))
const Results = dynamic(() => import('@/components/ResultsExplorer'))

function Bins({ stats }: { stats: Reliability }) {
  return (
    <table className="mt-3 w-full text-right text-xs tabular-nums sm:text-sm">
      <thead className="text-text-secondary">
        <tr><th className="text-left">Over estimate</th><th>Rows</th><th>Mean estimate</th><th>Actual over</th></tr>
      </thead>
      <tbody>{stats.bins.map(b => (
        <tr key={b.start} className="border-t border-white/10">
          <td className="py-2 text-left">{b.start} to {b.start+20}%</td>
          <td>{b.n}</td><td>{(100*b.forecast).toFixed(1)}%</td>
          <td className="text-secondary">{(100*b.observed).toFixed(1)}%</td>
        </tr>
      ))}</tbody>
    </table>
  )
}

function Calibration({ data }: { data: LabSnapshot }) {
  const live = data.prospective
  const c = data.coverage
  return (
    <section className="glass-card space-y-4 p-4 text-sm sm:p-6">
      <h2 className="text-xl font-semibold">Do the probabilities hold up?</h2>
      <p className="text-text-secondary">
        The single-leg estimates use {data.calibrationRows.toLocaleString('en-US')} qualifying appearances
        from the 2025-26 replay. We check them against nightly results from {data.days[0].date} through
        {' '}{data.days.at(-1).date}. A Brier score averages squared probability errors. Lower is better.
      </p>
      <h3 className="font-semibold">Forecasts published before the odds snapshot</h3>
      <p>
        {live.n} scored comparisons{live.dates != null && <> across {live.dates} dates</>}. {live.metrics ?
          'Model Brier ' + live.metrics.brier.toFixed(3) + ' vs ' + live.metrics.reference.toFixed(3) + ' for the market.' :
          'Waiting for 30 settled comparisons to display aggregate scores.'}
      </p>
      {c && <div className="space-y-1 rounded-lg bg-white/5 p-3 text-text-secondary">
        <p>Of {c.dates} evaluated dates, {c.archived} have archived forecasts for this test and {c.captures} have
          verified odds snapshots. These dates can differ.</p>
        {c.latestAt && c.afterScheduleMinutes != null && <p>
          Latest verified snapshot in this window · {c.latestDate} slate,
          {' '}{c.latestAt.slice(0,16).replace('T',' ')} UTC,
          {' '}{Math.abs(c.afterScheduleMinutes)} minutes {c.afterScheduleMinutes < 0 ? 'before' : 'after'} the 20:00 UTC schedule.
          Games already underway are excluded.
        </p>}
      </div>}
      {live.metrics && <Bins stats={live.metrics} />}
      <p className="text-text-secondary">
        This test pairs frozen forecasts with later DraftKings points snapshots taken before tipoff.
        It uses both sides of the price to remove the margin proportionally. It counts supported non-push outcomes
        with actuals, independently of the <Link href="/ledger" className="text-secondary underline">paper ledger</Link>.
        Your entries are excluded. Only groups of at least 10 appear in the breakdown.
      </p>
      {Object.keys(live.counts).length > 0 && <p className="text-xs text-text-secondary">
        Exclusions among archived capture dates · {live.counts.excluded ?? 0} ineligible or unmatched,
        {' '}{live.counts.sparse ?? 0} sparse, {live.counts.push ?? 0} pushes,
        {' '}{live.counts.no_player ?? 0} missing player, {live.counts.missing_game ?? 0} missing game.
      </p>}
      <h3 className="border-t border-white/10 pt-4 font-semibold">Retrospective check with hypothetical lines</h3>
      <p className="text-text-secondary">
        For each qualified appearance, take the whole part of the last-10 average and add 0.5.
        Compare the estimated chance of going over that line with what happened. A constant 50% forecast
        scores 0.250. Small groups can swing sharply. These checks cannot establish a betting advantage.
      </p>
      {TARGETS.map(t => {
        const stats = data.checks[t]
        return <details className="rounded-lg bg-white/5 p-3" key={t}>
          <summary className="cursor-pointer">
            {TARGET_LABEL[t]} · {stats.n.toLocaleString('en-US')} outcomes · Brier {stats.brier?.toFixed(3) ?? 'unavailable'}
          </summary>
          <Bins stats={stats} />
        </details>
      })}
    </section>
  )
}

type Mode = 'compare' | 'legs' | 'results'
export default function SlateAnalysis({ mode, through, scored, mae }: {
  mode: Mode; through?: string; scored?: number; mae?: number | null
}) {
  const [snapshot, setSnapshot] = useState<{data: LabSnapshot; days: ResultDay[]} | null>(null)
  const [failure, setFailure] = useState(false)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    setSnapshot(null)
    setFailure(false)
    const controller = new AbortController()
    const load = async () => {
      try {
        const res = await fetch('/api/slate', {signal: controller.signal})
        if (!res.ok) throw Error('Waiting for publication')
        const data: LabSnapshot = await res.json()
        const days = unpack(data.days)
        if (mode === 'results') {
          const rows = days.flatMap(d => d.rows).filter(r => r.actual)
          if (!through || through !== days.at(-1)?.date || rows.length !== scored ||
             (rows.length && Math.abs(rows.reduce((s,r) => s+Math.abs(r.pred.pts-r.actual.pts),0)/rows.length - mae) > 1e-9))
            throw Error('Scorecard changed')
        }
        if (!controller.signal.aborted) setSnapshot({data, days})
      } catch {
        if (!controller.signal.aborted) setFailure(true)
      }
    }
    load()
    return () => controller.abort()
  }, [mode,through,scored,mae,attempt])
  if (!snapshot) return <section id={mode === 'results' ? 'results' : undefined}
    className="glass-card scroll-mt-48 p-6 text-sm text-text-secondary" role="status">
    {failure ? <>
      The forecast and scorecard could not be verified together. This view is paused while the published files catch up.
      <button className="ml-3 text-secondary underline" onClick={() => { if (mode === 'results') window.location.reload(); else setAttempt(n => n+1) }}>Retry</button>
      <Link className="ml-3 text-secondary underline" href="/replay">Browse the replay</Link>
    </> : 'Loading archived forecasts and checking box scores…'}
  </section>
  const {data, days} = snapshot
  const roles = data.roles
  if (mode === 'results') return <Results days={days} />
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm text-text-secondary">
        <strong className="text-text-primary">{data.date} · {data.players.length} players</strong>
        <span>Forecast made {data.players[0].generated.slice(0,16).replace('T',' ')} UTC</span>
        <a href={LINKS.dataset + '/tree/' + data.source + '/gold'} className="text-secondary underline">Source snapshot</a>
        <Link href="/predictions#results" className="text-secondary underline">Predicted vs actual</Link>
      </div>
      {mode === 'compare' ? <>
        <Compare key={data.dataset} players={data.players} days={days} />
        {roles.n > 0 && <details className="glass-card space-y-3 p-5 text-sm">
          <summary className="cursor-pointer font-semibold">How reliable were the playing-time estimates?</summary>
          <p>On {roles.n.toLocaleString('en-US')} qualifying appearances, the minutes estimate missed by
            {' '}{roles.mae.toFixed(2)} minutes on average, versus {roles.baseline.toFixed(2)} for the last 10.</p>
          <p>Across {roles.presence.n.toLocaleString('en-US')} eligible forecasts with game data, the chance
            of a player box score had a Brier score of {roles.presence.brier.toFixed(3)}, versus
            {' '}{roles.presence.reference.toFixed(3)} for the group appearance rate. Lower is better.</p>
          <p className="text-text-secondary">The test starts with empty history, learns from earlier dates in the window
            and waits for 100 qualifying rows. It uses corrected records. An appearance does not guarantee a full game.</p>
        </details>}
      </> :
        <><Legs key={data.dataset} players={data.players} days={days} /><Calibration data={data} /><JointEvidence joint={data.joint} /></>}
      <p className="text-xs text-text-secondary">
        Model {data.model.slice(0,7)} · <a className="underline" href={LINKS.github + '/blob/main/docs/slate-analysis.md'}>Methods and limitations</a>
      </p>
    </div>
  )
}
