import { sameForecasts } from '@/lib/consistency'
import { getLatestBrief, getLatestDecisions, getLatestSlate, LINKS, type GoldExportManifestRow } from '@/lib/data'
import { ageLabel, aligned, gameLabel } from '@/lib/freshness'

const history = LINKS.github + '/actions/workflows/nightly.yml'

async function scheduledRun() {
  try {
    const response = await fetch(
      'https://api.github.com/repos/cbratkovics/nba-ai-ml/actions/workflows/nightly.yml/runs?branch=main&event=schedule&per_page=1',
      { next: { revalidate: 3600 }, signal: AbortSignal.timeout(4500) },
    )
    if (!response.ok) return null
    const run = (await response.json()).workflow_runs?.[0]
    if (!Number.isSafeInteger(run?.id) || typeof run.created_at !== 'string') return null
    return { id: run.id, date: run.created_at, outcome: String(run.conclusion || run.status || 'unknown') }
  } catch {
    return null
  }
}

export function ProductAge({ generated, day }: { generated?: string; day?: string }) {
  const now = Date.now()
  return <p className="mt-2 text-sm font-semibold text-warning">
    {day && gameLabel(day, now) + ' · '}{ageLabel(generated, 48, now)}
  </p>
}

export default async function PublicationStatus({ manifest }: { manifest: GoldExportManifestRow[] | null }) {
  const [run, slate, calls, brief] = await Promise.all([
    scheduledRun(), getLatestSlate().catch(() => null), getLatestDecisions().catch(() => null),
    getLatestBrief().catch(() => null),
  ])
  const now = Date.now()
  const exportTime = manifest?.find(row => row.model === 'mart_holdout_metrics')?.exported_at_utc
  const products = [
    ['Predictions', '/predictions', slate, slate?.data?.predictions?.length],
    ['Decisions', '/decisions', calls, calls?.data?.rows?.length],
    ['Analyst brief', '/brief', brief, undefined],
  ] as const
  return (
    <section id="publication" className="glass-card p-6" aria-labelledby="publication-heading">
      <h2 id="publication-heading" className="text-xl font-semibold text-text-primary">Publication status</h2>
      <p className="mt-2 text-sm text-text-secondary">
        Latest scheduled nightly run: <a className="text-secondary underline" href={run ? LINKS.github + '/actions/runs/' + run.id : history}>
          {run ? run.outcome + ' · ' + run.date.slice(0, 10) + ' UTC' : 'Status unavailable. View history'}
        </a>
        {run && ' · ' + ageLabel(run.date, 48, now)}
      </p>
      <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {products.map(([name, path, file, count]) => {
          const data = file?.data
          const empty = data && 'n_players' in data && (!count || count !== data.n_players)
          return <div key={path} className="rounded-lg bg-white/5 p-3 text-sm">
            <a href={path} className="text-secondary underline">{name}</a>
            <p className="mt-1 text-text-primary">{!file ? 'Check failed' : !data ? 'File unavailable' : empty ? 'Incomplete file' : data.date}</p>
            {data && <p className="text-text-secondary">{'n_players' in data ? gameLabel(data.date, now) : data.status}
              <br />{ageLabel(data.generated_at, 48, now)}</p>}
          </div>
        })}
        <div className="rounded-lg bg-white/5 p-3 text-sm">
          <a href={LINKS.dataset + '/tree/main/gold'} className="text-secondary underline">Evaluation export</a>
          <p className="mt-1 text-text-primary">{exportTime?.slice(0, 10) || 'Manifest unavailable'}</p>
          <p className="text-text-secondary">{ageLabel(exportTime, 8 * 24, now)}</p>
        </div>
      </div>
      {slate?.data && calls?.data && (!aligned(slate.data, calls.data) || !sameForecasts(slate.data, calls.data)) &&
        <p className="mt-3 text-warning">Prediction and decision files disagree. Avoid combining these releases.</p>}
      <p className="mt-3 text-xs text-text-secondary">
        Checked {new Date(now).toISOString().slice(0, 16).replace('T', ' ')} UTC. Files can be cached for an hour.
        Daily files use a 48-hour window, evaluation exports eight days. A game-free date can leave an earlier slate in place.
        Historical replay remains available independently.{' '}
        <a className="text-secondary underline" href={LINKS.github + '/blob/main/docs/PUBLICATION.md'}>Incident history and recovery</a>
      </p>
    </section>
  )
}
