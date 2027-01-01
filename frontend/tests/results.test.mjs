import test from 'node:test'
import assert from 'node:assert/strict'
import { ledgerSources, resultSummary, resultTable } from '../lib/results.ts'

const selected = { target: 'pts', cohort: 'all', date: '', team: '', player: '' }
const scored = {
  id: 1, name: 'Player Jokić', team: 'DEN', game: '1',
  pred: { pts: 8, ast: 4, reb: 1 }, actual: { pts: 0, ast: 6, reb: 3 },
  baseline: { pts: 10, ast: 3, reb: 3 }, minutes: 5, qualified: true, restricted: false, status: 'scored',
}
const absent = { ...scored, id: 2, name: 'Two', actual: null, minutes: null, status: 'no_player' }
const missing = { ...absent, id: 3, name: 'Three', game: '2', team: 'PHI', status: 'missing_game' }
const regular = {
  ...scored, game: '3', actual: { pts: 10, ast: 4, reb: 4 }, minutes: 10, qualified: false, restricted: true,
}
const days = [
  { date: '2026-12-23', rows: [scored, absent, missing] },
  { date: '2026-12-25', rows: [regular, { ...regular, id: 4, name: 'Four', baseline: null, restricted: false }] },
]
const summary = filters => resultSummary(days, { ...selected, ...filters })

test('only paired box scores count in both errors, zero is measured and missing games stay separate', () => {
  const { rows, paired, scored, missingGame, absent, modelMae, baselineMae } = summary()
  assert.equal(rows.length, 5)
  assert.deepEqual([paired, scored, missingGame, absent], [2, 3, 1, 1])
  assert.equal(summary().meanPrediction, 8)
  assert.equal(summary().meanActual, 20 / 3)
  assert.equal(summary({ team: 'PHI' }).meanActual, null)
  assert.equal(modelMae, 5)
  assert.equal(baselineMae, 5)
  assert.equal(rows[0].delta, -8)
  assert.equal(rows[1].delta, null)
  assert.equal(rows[2].actual, null)
  assert.equal(summary({ target: 'ast' }).modelMae, 1)
  assert.equal(summary({ target: 'reb' }).baselineMae, 0.5)
  assert.equal(summary({ team: 'PHI' }).modelMae, null)
  assert.equal(summary({ player: 'four' }).baselineMae, null)
})

test('pregame eligibility remains distinct from postgame minutes and search supports unaccented names', () => {
  assert.deepEqual(summary({ cohort: 'pregame' }).rows.map(r => r.row.id), [1, 2, 3])
  assert.equal(summary({ cohort: 'restricted' }).modelMae, 2)
  assert.equal(summary({ cohort: 'short' }).modelMae, 8)
  assert.equal(summary({ player: '  JoKic ' }).rows.length, 2)
  assert.equal(summary({ date: '2026-12-25', team: 'DEN', player: 'Jokić' }).rows.length, 1)
  assert.equal(summary({ date: '2026-12-24' }).rows.length, 0)
})

test('table-only filters and sorting preserve coverage, put missing values last and retain actual-minus-predicted signs', () => {
  const { rows } = summary()
  assert.equal(resultTable(rows, 'missing_game', 'latest')[0].row.id, 3)
  assert.equal(resultTable(rows, 'no_player', 'latest')[0].row.id, 2)
  assert.equal(resultTable(rows, 'scored', 'latest')[0].date, '2026-12-25')
  for (const [order, delta] of [['above', 2], ['below', -8], ['miss', -8]]) {
    const table = resultTable(rows, 'all', order)
    assert.equal(table[0].delta, delta)
    assert.equal(table.at(-1).delta, null)
  }
  assert.equal(rows[0].date, '2026-12-23')
  assert.equal(rows.length, 5)
})

const api = { source_group: 'api', is_headline: true, n_bets: 5, n_won: 2, n_pending: 1, n_settled: 3, n_void: 1 }
const all = { ...api, source_group: 'all', is_headline: false }
const coverage = { lines_manual: 0, bets_total: 5, bets_pending: 1, bets_settled: 3, bets_void: 1 }

test('the all-source aggregate never appears as hand-entered lines, even with no manual lines', () => {
  const result = ledgerSources([api, all], [api, all], coverage)
  assert.deepEqual(result.api, [api])
  assert.deepEqual(result.manual, [])
  assert.deepEqual(result.sides, [api])
  assert.ok(result.consistent && result.sidesMatch)
})

test('manual pending counts never inflate API pending, mismatched coverage or stale side counts trigger warnings', () => {
  const manual = { ...all, source_group: 'manual', n_bets: 1, n_settled: 0, n_won: 0, n_void: 0 }
  const rows = [api, manual, { ...all, n_bets: 6, n_pending: 2 }]
  const cov = { ...coverage, bets_total: 6, bets_pending: 2, lines_manual: 1 }
  const result = ledgerSources(rows, [{ ...api, n_won: 1 }], cov)
  assert.equal(result.apiPending, 1)
  assert.deepEqual(result.manual, [manual])
  assert.ok(result.consistent)
  assert.equal(result.sidesMatch, false)
  for (const field of Object.keys(cov)) {
    assert.equal(ledgerSources(rows, [], { ...cov, [field]: 0 }).consistent, false)
  }
})
