import type { JointReport, LabSnapshot } from '@/lib/slateLab'

const pct = (rate: number) => (rate * 100).toFixed(1) + '%'
const reasons: Record<string, string> = {
  no_pair: 'no eligible pair', sparse: 'too few examples', missing_game: 'missing game',
  no_player: 'missing player', mismatch: 'forecast mismatch', late: 'timing failed',
  unpublished: 'no archived pair', unquoted: 'no price', invalid: 'invalid price or timing',
}

function Exclusions({ counts }: { counts: Record<string, number> }) {
  if (!Object.keys(counts).length) return null
  return <p className="text-xs text-text-secondary">
    Excluded · {Object.entries(counts).map(([k,n]) => n + ' ' + (reasons[k] ?? k)).join(', ')}
  </p>
}

function Check({ title, report }: { title: string; report: JointReport }) {
  const m = report.metrics
  return (
    <div className="space-y-2 rounded-xl bg-white/5 p-4">
      <h3 className="font-semibold">{title}</h3>
      <p>{report.n} of {report.games} games scored across {report.dates} contributing dates.</p>
      {!m ? <p className="text-text-secondary">Waiting for 30 scored pairs on at least five dates.</p> : <>
        <p>Both overs hit in {m.wins} games ({pct(m.observed)}). The paired estimate averaged{' '}
          {pct(m.forecast)}, compared with {pct(m.independent)} assuming independence.</p>
        <div className="grid grid-cols-2 gap-2 tabular-nums">
          <div>Paired Brier<strong className="block text-xl">{m.brier.toFixed(4)}</strong></div>
          <div>Independent Brier<strong className="block text-xl">{m.reference.toFixed(4)}</strong></div>
        </div>
        <p className="text-text-secondary">
          Lower is better. Paired minus independent was {m.delta.toFixed(4)}.{' '}
          {m.low == null || m.high == null ? 'Waiting for 10 dates to estimate uncertainty.' : <>
            The 95% range from resampling dates was {m.low.toFixed(4)} to {m.high.toFixed(4)}.{' '}
            {m.low <= 0 && m.high >= 0 ? 'There is no clear winner.' :
              m.high < 0 ? 'Pairing performed better in this sample.' : 'Independence performed better in this sample.'}
          </>}
        </p>
      </>}
      <Exclusions counts={report.counts} />
    </div>
  )
}

export default function JointEvidence({ joint }: { joint: LabSnapshot['joint'] }) {
  if (!joint) return null
  const { tickets } = joint
  return (
    <section className="glass-card space-y-4 p-4 text-sm sm:p-6">
      <h2 className="text-xl font-semibold">Does keeping the legs together help?</h2>
      <p className="text-text-secondary">
        We test one scenario per game. Take the highest projected eligible scorer on each team.
        Both must beat the whole part of their own last-10 points average plus 0.5.
        Both methods use the same earlier games. This check covers only these two points overs.
        It cannot validate other combinations or your entries.
      </p>
      <div className="grid gap-3 lg:grid-cols-2">
        <Check title="Historical replay using earlier dates" report={joint.historical} />
        <Check title="Published pairs verified before tipoff" report={joint.prospective} />
      </div>
      <h3 className="font-semibold">Paper returns at recorded ticket prices</h3>
      <p>
        {tickets.n} settled tickets over {tickets.dates} dates.{' '}
        {tickets.metrics ? tickets.metrics.wins + ' wins, ' + tickets.metrics.units.toFixed(2) +
          ' net units, ' + pct(tickets.metrics.roi) + ' return.' :
          'Returns withheld until 30 settled tickets across five dates.'}
      </p>
      <Exclusions counts={tickets.counts} />
      <p className="text-text-secondary">
        Each ticket requires a manually recorded DraftKings offer for the exact pair before tipoff.
        We count one paper unit when both players appear. Selection and settlement rules can change results.
        No combined price is inferred from singles. There is no established betting advantage.
      </p>
    </section>
  )
}
