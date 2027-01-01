import { reconcileRolling } from '@/lib/consistency'
import { ProductAge } from '@/components/PublicationStatus'
import SlateAnalysis from '@/components/SlateAnalysis'
import SlateTable from '@/components/SlateTable'
import Link from 'next/link'
import {
  POPULATION,
  REPLAY_SEASON,
  TARGETS,
  TARGET_LABEL,
  getLatestSlate,
  getReplayDaily,
  getRollingMetrics,
  modelIdentity,
} from '@/lib/data'

export const revalidate = 300

export default async function PredictionsPage() {
  const [latest, rolling, daily] = await Promise.all([
    getLatestSlate(),
    getRollingMetrics(),
    getReplayDaily(),
  ])
  const slate = latest.data
  const coverage = reconcileRolling(rolling.data ?? [])
  const lastLine = coverage?.latest

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap gap-4 text-sm text-secondary">
        <a href="#results" className="underline">Predicted vs actual</a>
        <Link href="/compare" className="underline">Compare fantasy players</Link>
        <Link href="/legs" className="underline">Evaluate parlay legs</Link>
      </div>
      <section className="glass-card p-4 sm:p-8">
        <h1 className="text-2xl font-bold text-text-primary">Latest published slate</h1>
        {slate && <ProductAge day={slate.date} generated={slate.generated_at} />}
        {slate ? (
          <>
            <p className="mt-2 text-sm text-text-secondary">
              {slate.date}: {slate.n_games} games, {slate.n_players} players. Generated{' '}
              {slate.generated_at.slice(0, 16).replace('T', ' ')} UTC with model{' '}
              {modelIdentity(slate.model_revision)} on dataset {slate.dataset_revision.slice(0, 7)}.
              Predictions are the model&apos;s expected points, rebounds, and assists for players who
              appeared in their team&apos;s last ten games.
            </p>
            <details className="mt-5">
              <summary className="cursor-pointer font-semibold text-secondary">View all {slate.n_players} player projections</summary>
              <div className="mt-4"><SlateTable rows={slate.predictions} /></div>
            </details>
          </>
        ) : (
          <div className="mt-4 space-y-2 text-text-secondary">
            <p className="text-text-primary">No published slate is available.</p>
            <p>
              The prediction file is unavailable. This does not tell us whether games are scheduled.
              The last replayed date was{' '}
              {daily.data?.last_date ?? 'not published'}
              {daily.data ? ` (${daily.data.season} replay)` : ''}.
            </p>
            <p>
              <Link href="/replay" className="text-secondary hover:underline">
                Browse the {REPLAY_SEASON} replay by date
              </Link>
            </p>
            <p className="text-xs">
              Checked {latest.url} (HTTP {latest.status}).
            </p>
          </div>
        )}
      </section>

      <SlateAnalysis mode="results" through={lastLine?.date} scored={coverage?.scored} mae={lastLine?.rolling_30d.mae.pts} />
      <section className="glass-card p-4 sm:p-8">
        <h2 className="text-xl font-semibold text-text-primary">Recent accuracy</h2>
        {coverage && lastLine ? (
          <>
            <p className="mt-2 text-sm text-text-secondary">
              Latest evaluated date {lastLine.date}: {lastLine.n_with_actuals} of{' '}
              {lastLine.n_predicted} slated players had a box score ({lastLine.n_missing_actuals}{' '}
              missing).
            </p>
            <p className="mt-2 text-sm text-text-secondary">
              Over the 30 days ending {lastLine.date}, {coverage.scored.toLocaleString()} of{' '}
              {coverage.predicted.toLocaleString()} forecasts had actuals across {lastLine.rolling_30d.days} evaluated dates.{' '}
              {coverage.absentPlayer.toLocaleString()} had no player row in an ingested game.
            </p>
            {coverage.missingGame > 0 && (
              <p className="mt-2 text-sm text-warning">
                {coverage.missingGame.toLocaleString()} forecasts still lack game data for {coverage.gaps.join(', ')}.
                These forecasts are excluded from MAE.
              </p>
            )}
            <p className="mt-2 text-sm text-text-secondary">
              Two populations are shown:{' '}
              {POPULATION.nightlyAll} and {POPULATION.nightlyRestricted}, the latter comparable with
              the headline holdout table.
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-left text-xs uppercase tracking-wide text-text-secondary">
                    <th className="py-2 pr-4">Target</th>
                    <th className="py-2 pr-4 text-right">MAE on {lastLine.date}, all rows</th>
                    <th className="py-2 pr-4 text-right">MAE on {lastLine.date}, restricted sample ({lastLine.n_restricted})</th>
                    <th className="py-2 pr-4 text-right">Rolling 30-day MAE, all rows</th>
                  </tr>
                </thead>
                <tbody>
                  {TARGETS.map((t) => (
                    <tr key={t} className="border-b border-white/5 text-text-primary">
                      <td className="py-2 pr-4">{TARGET_LABEL[t]}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">
                        {lastLine.mae[t] === null ? '–' : lastLine.mae[t]!.toFixed(3)}
                      </td>
                      <td className="py-2 pr-4 text-right tabular-nums">
                        {lastLine.mae_restricted[t] === null ? '–' : lastLine.mae_restricted[t]!.toFixed(3)}
                      </td>
                      <td className="py-2 pr-4 text-right tabular-nums">
                        {lastLine.rolling_30d.mae[t] === null ? '–' : lastLine.rolling_30d.mae[t]!.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : rolling.data?.length ? (
          <p className="mt-2 text-warning">
            Accuracy withheld because the published daily counts or errors do not reconcile with the rolling window.
          </p>
        ) : (
          <p className="mt-2 text-text-secondary">
            No published rolling accuracy data is available.
            Checked {rolling.url} (HTTP {rolling.status}).
          </p>
        )}
      </section>
    </div>
  )
}
