'use client'

import { useMemo, useState } from 'react'
import { TARGET_LABEL, TARGETS } from '@/lib/data'
import { resultSummary, resultTable, type ResultFilter, type ResultOrder } from '@/lib/results'
import type { Result, ResultDay } from '@/lib/slateLab'

const initial: ResultFilter = { date: '', team: '', player: '', cohort: 'all', target: 'pts' }
const pageSize = 12
const field = 'mt-1 block w-full min-w-0 rounded-lg border border-white/15 bg-card px-2 py-2.5 text-sm text-text-primary focus:ring-2 focus:ring-secondary'
const button = 'rounded-lg border border-white/15 px-3 py-2 text-sm text-secondary hover:bg-white/5 disabled:opacity-40'
const count = (n: number) => n.toLocaleString('en-US')
const statusLabel = { scored: 'Scored', no_player: 'No player row', missing_game: 'Game missing' }

function difference(delta: number | null) {
  if (delta === null) return '–'
  const rounded = Number(delta.toFixed(2))
  return (rounded > 0 ? '+' : '') + rounded.toFixed(2)
}

export default function ResultsExplorer({ days }: { days: ResultDay[] }) {
  const [filter, setFilter] = useState(initial)
  const [status, setStatus] = useState<Result['status'] | 'all'>('all')
  const [order, setOrder] = useState<ResultOrder>('latest')
  const [page, setPage] = useState(0)
  const teams = useMemo(() => Array.from(new Set(days.flatMap(d => d.rows.map(r => r.team)))).sort(), [days])
  const summary = useMemo(() => resultSummary(days, filter), [days, filter])
  const table = useMemo(() => resultTable(summary.rows, status, order), [summary, status, order])
  const first = page * pageSize
  const target = TARGET_LABEL[filter.target]
  function update(change: Partial<ResultFilter>) {
    setFilter(prev => ({ ...prev, ...change }))
    setPage(0)
    if (change.cohort) setStatus('all')
  }

  return (
    <section id="results" className="glass-card scroll-mt-48 p-4 sm:p-8" aria-labelledby="results-title">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="results-title" className="text-xl font-semibold">Predicted vs actual</h2>
        <button type="button" className="text-sm text-secondary underline"
          onClick={() => { update(initial); setOrder('latest') }}>
          Reset filters
        </button>
      </div>
      <p className="mt-2 text-sm text-text-secondary">
        Archived nightly forecasts and box scores for {days.length} slates in the 30 days ending {days.at(-1)?.date}.
        Search a player across nights or choose a single slate.
      </p>

      <div className="mt-5 grid grid-cols-2 gap-3 text-sm text-text-secondary sm:grid-cols-3 lg:grid-cols-6">
        <label className="col-span-2">Player
          <input type="search" className={field} value={filter.player} placeholder="Search by name"
            onChange={e => update({ player: e.target.value })} />
        </label>
        <label>Team
          <select className={field} value={filter.team} onChange={e => update({ team: e.target.value })}>
            <option value="">All teams</option>
            {teams.map(team => <option key={team}>{team}</option>)}
          </select>
        </label>
        <label>Game date
          <select className={field} value={filter.date} onChange={e => update({ date: e.target.value })}>
            <option value="">All dates</option>
            {[...days].reverse().map(d => <option key={d.date}>{d.date}</option>)}
          </select>
        </label>
        <label className="col-span-2">Sample
          <select className={field} value={filter.cohort}
            onChange={e => update({ cohort: e.target.value as ResultFilter['cohort'] })}>
            <option value="all">All forecasts</option>
            <option value="pregame">Pregame filter</option>
            <option value="restricted">10+ minutes, both baselines</option>
            <option value="short">Under 10 minutes</option>
          </select>
        </label>
      </div>
      <p className="mt-2 text-xs text-text-secondary">
        {filter.cohort === 'pregame'
          ? 'Before a known tipoff, with a prior game this season, at least 15 minutes per game over the last 10 and an appearance within 10 days.'
          : filter.cohort === 'all'
            ? 'The pregame filter uses only information available before tipoff. Both minutes filters use final box scores.'
            : 'Hindsight only. Actual minutes were unknown when these forecasts were made.'}
      </p>
      <div role="group" aria-label="Statistic" className="mt-5 grid grid-cols-3 gap-1 rounded-lg bg-black/25 p-1 text-sm">
        {TARGETS.map(t => (
          <button key={t} type="button" aria-pressed={filter.target === t} onClick={() => update({ target: t })}
            className={`rounded-md py-2 ${filter.target === t ? 'bg-secondary/15 font-semibold text-secondary' : 'hover:bg-white/5'}`}>
            {TARGET_LABEL[t]}
          </button>
        ))}
      </div>

      <div aria-live="polite" aria-atomic="true">
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <div className="rounded-lg bg-white/5 p-4">
            <h3 className="text-sm text-text-secondary">Forecasts with box scores</h3>
            <p className="mt-1 text-2xl font-semibold tabular-nums">{count(summary.scored)} of {count(summary.rows.length)}</p>
            <p className="mt-1 text-xs text-text-secondary">
              {count(summary.absent)} with no player row · {count(summary.missingGame)} missing game data
            </p>
            {summary.scored > 0 && (
              <p className="mt-2 text-sm tabular-nums">
                Average {target.toLowerCase()} on scored rows · {summary.meanPrediction.toFixed(2)} predicted
                {' / '}{summary.meanActual.toFixed(2)} actual
              </p>
            )}
          </div>
          <div className="rounded-lg bg-white/5 p-4">
            <h3 className="text-sm text-text-secondary">{target} · Mean absolute error</h3>
            {summary.paired ? (
              <>
                <dl className="mt-1 flex flex-wrap gap-x-5">
                  {([['Model', summary.modelMae], ['Last 10', summary.baselineMae]] as const).map(([label, value]) => (
                    <div key={label} className="flex flex-col-reverse">
                      <dt className="text-xs text-text-secondary">{label}</dt>
                      <dd className="text-2xl font-semibold tabular-nums">{value.toFixed(3)}</dd>
                    </div>
                  ))}
                </dl>
                <p className="mt-2 text-xs text-text-secondary">
                  Lower is better. Both use the same {count(summary.paired)} scored player-games with a last-10 average.
                </p>
              </>
            ) : <p className="mt-2 text-sm">No rows with both an actual and a last-10 average.</p>}
          </div>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 text-sm text-text-secondary sm:max-w-lg">
        <label>Table rows
          <select className={field} value={status} onChange={e => { setStatus(e.target.value as typeof status); setPage(0) }}>
            <option value="all">All results</option>
            {Object.entries(statusLabel).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </label>
        <label>Sort by
          <select className={field} value={order} onChange={e => { setOrder(e.target.value as ResultOrder); setPage(0) }}>
            <option value="latest">Newest first</option>
            <option value="highest">Highest forecast</option>
            <option value="miss">Largest miss</option>
            <option value="above">Most above forecast</option>
            <option value="below">Most below forecast</option>
          </select>
        </label>
      </div>
      <p className="mt-2 text-xs text-text-secondary">
        The gap is actual minus predicted, rounded after subtraction. Missing results never count as zero.
      </p>
      {table.length ? (
        <>
          <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label={target + ' results'}>
            <table className="w-full table-fixed text-right text-sm tabular-nums sm:table-auto">
              <caption className="sr-only">{target} by player and game</caption>
              <thead className="border-b border-white/10 text-xs text-text-secondary">
                <tr>
                  <th scope="col" className="w-[44%] py-2 text-left sm:w-auto">Player</th>
                  <th scope="col">Predicted</th>
                  <th scope="col">Actual</th>
                  {['Gap', 'Last 10', 'Minutes'].map(label => (
                    <th scope="col" key={label} className="hidden whitespace-nowrap py-2 pl-3 sm:table-cell">{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.slice(first, first + pageSize).map(({ row, date, prediction, actual, delta, baseline }) => (
                  <tr key={date + '-' + row.game + '-' + row.id} className="border-b border-white/5 hover:bg-white/5">
                    <th scope="row" className="break-words py-2 text-left font-medium">
                      {row.name}
                      <span className="block text-xs font-normal text-text-secondary">
                        {date} · {row.team} {row.home ? 'vs' : '@'} {row.opponent}
                        {row.minutes !== null && <span className="block sm:hidden">{row.minutes.toFixed(1)} min</span>}
                      </span>
                    </th>
                    <td>
                      {prediction.toFixed(2)}
                      <span className="block text-xs text-text-secondary sm:hidden">
                        Last 10<br />{baseline?.toFixed(2) ?? '–'}
                      </span>
                    </td>
                    {actual === null ? (
                      <>
                        <td className="pl-1 text-xs text-warning">{statusLabel[row.status]}</td>
                        <td className="hidden sm:table-cell">–</td>
                      </>
                    ) : (
                      <>
                        <td>
                          <span className="font-semibold text-secondary">{actual}</span>
                          <span className="block text-xs text-text-secondary sm:hidden">
                            Gap<br />{difference(delta)}
                          </span>
                        </td>
                        <td className="hidden pl-3 sm:table-cell">{difference(delta)}</td>
                      </>
                    )}
                    <td className="hidden pl-3 sm:table-cell">{baseline?.toFixed(2) ?? '–'}</td>
                    <td className="hidden pl-3 sm:table-cell">{row.minutes?.toFixed(1) ?? '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <span role="status" className="text-sm tabular-nums text-text-secondary">
              {count(first + 1)}–{count(Math.min(first + pageSize, table.length))} of {count(table.length)}
            </span>
            <div className="flex gap-2">
              <button type="button" className={button} disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
              <button type="button" className={button} disabled={first + pageSize >= table.length} onClick={() => setPage(page + 1)}>Next</button>
            </div>
          </div>
        </>
      ) : <p role="status" className="mt-4 text-sm">No matching rows. Change the table status or reset the filters.</p>}
    </section>
  )
}
