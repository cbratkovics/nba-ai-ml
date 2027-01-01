import test from 'node:test'
import assert from 'node:assert/strict'
import { ageLabel, aligned, gameLabel } from '../lib/freshness.ts'
import { compareCells } from '../lib/utils.ts'
import { comparison, decisionRows } from '../lib/decisionRows.ts'
import { briefDates, matchesHoldout, matchesReplayDays, reconcileRolling, sameForecasts } from '../lib/consistency.ts'

const now = Date.parse('2026-12-05T03:00:00Z')
test('age uses the publication clock, not a game date or the workflow result', () => {
  assert.match(ageLabel('2026-12-03T03:00:00Z', 48, now), /^Within/)
  assert.match(ageLabel('2026-12-03T02:59:59Z', 48, now), /^Stale/)
  assert.match(ageLabel('2026-11-29T03:00:00Z', 192, now), /^Within/)
  assert.match(ageLabel(undefined, 48, now), /unavailable/)
  for (const t of ['invalid', '2026-12-06T01:00:00Z']) assert.match(ageLabel(t, 48, now), /unknown/)
})
test('late games use the Eastern calendar', () => {
  assert.equal(gameLabel('2026-12-04', now), 'Today (ET)')
  assert.equal(gameLabel('2026-12-03', now), 'Historical slate')
  assert.equal(gameLabel('2026-12-05', now), 'Future slate')
  assert.equal(gameLabel('2026-02-30', now), 'Invalid game date')
})
test('the same file date alone cannot establish compatible products', () => {
  const p = { date: '2026-12-04', n_players: 42, model_revision: 'abc', dataset_revision: 'def' }
  assert.ok(aligned(p, p))
  for (const field of Object.keys(p)) assert.ok(!aligned(p, { ...p, [field]: 'other' }))
})

test('the brief date stays selectable when the index cache trails the displayed file', () => {
  const date = '2026-12-31'
  assert.deepEqual(briefDates(['2026-12-30', '2026-12-30', 'invalid'], date), [date, '2026-12-30'])
  assert.deepEqual(briefDates([date], date), [date])
})

const targets = value => ({ pts: value, reb: value, ast: value })
test('forecast compatibility checks every player, matchup, and target irrespective of row order', () => {
  const player = { player_id: 1, team: 'A', opponent: 'B', home: false }
  const prediction = { ...player, pred_pts: 8, pred_reb: 8, pred_ast: 8 }
  const decision = { ...player, game_id: 'A-B', targets: targets({ prediction: 8 }) }
  const slate = { n_games: 1, n_players: 2, predictions: [prediction, { ...prediction, player_id: 2 }] }
  const second = { ...decision, player_id: 2 }
  const calls = { n_games: 1, n_players: 2, rows: [second, decision] }
  assert.equal(sameForecasts(slate, calls), true)
  for (const change of [{ player_id: 2 }, { player_id: 3 }, { team: 'C' }, { home: true },
      { game_id: 'C-D' }, { targets: { ...decision.targets, ast: { prediction: 8.01 } } }]) {
    assert.equal(sameForecasts(slate, { ...calls, rows: [second, { ...decision, ...change }] }), false)
  }
  assert.equal(sameForecasts({ ...slate, predictions: [prediction, prediction] }, calls), false)
})

const line = {
  date: '2026-12-02', n_predicted: 4, n_with_actuals: 1, n_missing_actuals: 3,
  n_missing_game_not_ingested: 2, n_missing_player_did_not_play: 1,
  mae: targets(4), n_restricted: 0, mae_restricted: targets(null),
}
const latest = {
  ...line, date: '2026-12-31', n_with_actuals: 3, n_missing_actuals: 1, n_missing_game_not_ingested: 0,
  mae: targets(2), n_restricted: 1, mae_restricted: targets(2),
  rolling_30d: { days: 2, n: 4, mae: targets(2.5) },
}

test('the 30-day calendar window uses player-weighted MAE and separates missing games from absent players', () => {
  assert.deepEqual(reconcileRolling([latest, { ...line, date: '2026-12-01' }, line]), {
    latest, predicted: 8, scored: 4, missingGame: 2, absentPlayer: 2, gaps: ['2026-12-02'],
  })
  const zero = { ...line, n_with_actuals: 0, n_predicted: 3, mae: targets(null),
    rolling_30d: { days: 1, n: 0, mae: targets(null) } }
  assert.equal(reconcileRolling([zero]).scored, 0)
})

test('withhold inconsistent scoring summaries after a partial backfill', () => {
  assert.equal(reconcileRolling([]), null)
  assert.equal(reconcileRolling([latest]), null)
  assert.equal(reconcileRolling([latest, line, line]), null)
  for (const change of [{ n_missing_actuals: 2 }, { n_missing_game_not_ingested: 3 }, { n_restricted: 2 },
      { date: '2026-02-30' }, { mae: targets(null) }, { mae: targets(3) }, { mae: targets(NaN) }]) {
    assert.equal(reconcileRolling([latest, { ...line, ...change }]), null)
  }
  for (const change of [{ n: 5 }, { days: 3 }, { mae: { ...targets(2.5), reb: 2.51 } }]) {
    assert.equal(reconcileRolling([{ ...latest, rolling_30d: { ...latest.rolling_30d, ...change } }, line]), null)
  }
})

test('decision table keeps numeric values for sorting and only the selected population', () => {
  const populations = { min10: { call: 'under', band_50: [11, 14] }, all: { call: 'no_call' } }
  const input = [{ player_id: 123, game_id: 'G', targets: targets({
    prediction: 11.23, baseline_last10: 15, edge: -3.77, populations,
  }) }]
  const [row] = decisionRows(input, 'min10')
  assert.equal(row.key, '123-G')
  assert.equal(row.pts_pred, 11.23)
  assert.equal(row.ast_edge, -3.77)
  assert.equal(row.reb_call, 'under')
  assert.equal(decisionRows(input, 'all')[0].reb_call, 'no_call')
  assert.doesNotMatch(JSON.stringify(row), /no_call|band_50/)
})

test('missing baselines remain unknown and sort after measured values in both directions', () => {
  assert.equal(comparison({ pts_pred: 12.37, pts_base: null }, 'pts'), '12.4 vs n/a')
  const values = [9, null, 11, 0]
  assert.deepEqual([...values].sort((a, b) => compareCells(a, b, 'desc')), [11, 9, 0, null])
  assert.deepEqual([...values].sort((a, b) => compareCells(a, b, 'asc')), [0, 9, 11, null])
})

test('reject incomplete, duplicate, or inconsistent replay metrics before charting', () => {
  const reference = { n: 4, n_dates: 2, first_date: line.date, last_date: latest.date,
    model_mae: targets(2.5), baseline_last10_mae: targets(2) }
  const days = [line, latest].map(r => ({ date: r.date, n: r.n_with_actuals, model: r.mae, baseline_last10: targets(2) }))
  const rows = ['pts', 'reb', 'ast'].map(target => ({ target, n: 4, model_mae: 2.5, baseline_last10_mae: 2 }))
  assert.ok(matchesHoldout(rows, reference))
  assert.ok(matchesReplayDays(days, reference))
  assert.equal(matchesHoldout([...rows, rows[0]], reference), false)
  assert.equal(matchesHoldout([rows[0], rows[1], { ...rows[2], n: 3 }], reference), false)
  assert.equal(matchesReplayDays(days.slice(1), reference), false)
  for (const model of [{ pts: 4, ast: 4 }, targets(NaN), targets(5)]) {
    assert.equal(matchesReplayDays([{ ...days[0], model }, days[1]], reference), false)
  }
})
