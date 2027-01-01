'use client'

import SortableTable, { type Column } from '@/components/SortableTable'
import { TARGET_LABEL, type Call, type Target } from '@/lib/data'
import { comparison, type DecisionTableRow as Row } from '@/lib/decisionRows'

const CALL_TEXT: Record<Call, string> = { over: 'over', under: 'under', no_call: '–' }
const CALL_CLASS: Record<Call, string> = {
  over: 'text-success',
  under: 'text-warning',
  no_call: 'text-text-secondary',
}

function predictionColumn(t: Target): Column<Row> {
  return {
    key: `${t}_pred`,
    label: `${t[0].toUpperCase() + t.slice(1)} pred vs last-10`,
    numeric: true,
    render: r => comparison(r, t),
  }
}

function callColumn(t: Target): Column<Row> {
  return {
    key: `${t}_edge` as keyof Row & string,
    label: `${TARGET_LABEL[t]} call`,
    numeric: true,
    render: (r) => {
      const call = r[`${t}_call`] as Call
      const edge = r[`${t}_edge`] as number | null
      return (
        <span className={CALL_CLASS[call]} title={comparison(r, t)}>
          {CALL_TEXT[call]}
          {call !== 'no_call' && edge !== null ? ` (${edge > 0 ? '+' : ''}${edge.toFixed(1)})` : ''}
        </span>
      )
    },
  }
}

const COLUMNS: Column<Row>[] = [
  { key: 'player_name', label: 'Player' },
  { key: 'team', label: 'Team' },
  { key: 'home', label: 'Opponent', render: (r) => `${r.home ? 'vs' : '@'} ${r.opponent}` },
  predictionColumn('pts'),
  callColumn('pts'),
  predictionColumn('reb'),
  callColumn('reb'),
  predictionColumn('ast'),
  callColumn('ast'),
]

export default function DecisionsTable({ rows }: { rows: Row[] }) {
  return (
    <SortableTable
      columns={COLUMNS}
      rows={rows}
      initialSort={{ key: 'pts_edge', direction: 'desc' }}
      rowKey={(r) => r.key}
    />
  )
}
