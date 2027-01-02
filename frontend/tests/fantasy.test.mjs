import test from 'node:test'
import assert from 'node:assert/strict'
import { errorRange, profile, rankHistory, readWeights, score, startCall, startHistory } from '../lib/fantasy.ts'
import { lockReason } from '../lib/slateLab.ts'

const stats = (pts, reb = 0, ast = 0) => ({ pts, reb, ast })
const weights = stats(1, 1, 1)
const row = (id, pred, actual, baseline) => ({
  id, pred: stats(pred), actual: stats(actual), baseline: stats(baseline),
  status: 'scored', qualified: true, restricted: false,
})

test('weighted fantasy totals preserve zero-weight categories and reject unusable inputs', () => {
  const custom = readWeights(stats('1', '1.2', '1.5'))
  assert.equal(score(stats(12, 5, 8), custom), 30)
  assert.equal(score(stats(12, 5, 8), readWeights(stats('0', '0', '1'))), 8)
  for (const value of ['0', '', ' ', '0.001', '101', '-2', 'NaN', 'Infinity']) {
    assert.equal(readWeights(stats(value, '0', '0')), null)
  }
})

test('rank only matched pregame pairs within each date including short minutes and actual zeros', () => {
  const first = [row(1, 12, 0, 5), row(2, 14, 1, 4), row(3, 14, 2, 3)]
  const missing = [
    { ...row(4, 12, 0, 8), status: 'missing_game', actual: null },
    { ...row(5, 12, 0, 3), status: 'no_player', actual: null },
    { ...row(6, 12, 7, 8), baseline: null },
    { ...row(7, 12, 7, 8), qualified: false },
  ]
  const days = [
    { date: '2026-12-01', rows: [...first, ...missing] },
    { date: '2026-12-02', rows: [row(1, 9, 2, 0), row(2, 10, 1, 0)] },
    { date: '2026-12-03', rows: [row(1, 5, 2, 1), row(2, 9, 2, 4)] },
  ]
  assert.deepEqual(rankHistory(days, weights), {
    all: { pairs: 4, model: 2.5, baseline: 0.5 },
    nearby: { pairs: 2, model: 0.5, baseline: 0.5 },
    qualified: 10, matched: 7, slates: 2,
  })
  assert.equal(rankHistory([], weights).all.pairs, 0)
})

test('decimal weights do not turn equal actual totals into wins', () => {
  const rows = [
    { ...row(1, 4, 1, 0), actual: stats(1, 1) },
    { ...row(2, 2, 1, 2), actual: stats(0, 0, 1) },
  ]
  assert.equal(rankHistory([{ rows }], stats(0.1, 0.2, 0.3)).all.pairs, 0)
  assert.equal(rankHistory([{ rows }], stats(0, 0, 1)).all.pairs, 1)
})

const player = {
  ...row(1, 20, 0, 19), name: 'A', avgMinutes: 30, availability: 0.8, date: '2027-01-01',
  generated: '2027-01-01T15:00:00Z', tip: '2027-01-01T22:00:00Z',
  errors: [stats(2, -2), stats(4, -2), stats(-2), stats(3), stats(3)],
}
const make = (overrides = {}, minutes = null) => profile({ ...player, ...overrides }, weights, minutes)
const rival = make({ id: 2, name: 'B', pred: stats(10), baseline: stats(11) })

test('personal quartiles preserve signed, correlated category misses and require eight appearances', () => {
  const errors = [8, -7, -2, 1, 3, -5, 2, -1].map(x => stats(x, -x, 1))
  const original = structuredClone(errors)
  assert.deepEqual(errorRange(errors, weights), { low: 1, high: 1 })
  assert.deepEqual(errorRange(errors, stats(1)), { low: -2.75, high: 2.25 })
  assert.deepEqual(errorRange(errors, stats(0, 2)), { low: -4.5, high: 5.5 })
  assert.equal(errorRange(errors.slice(0, 7), weights), null)
  assert.equal(errorRange([...errors, stats(NaN)], weights), null)
  assert.deepEqual(errors, original)
})

test('manual status affects current scenarios without changing the original projection or availability', () => {
  const original = structuredClone(player)
  const active = profile(player, weights, 15, 'active')
  assert.equal(active.model, 20)
  assert.equal(active.scenario, 10)
  assert.equal(active.ifAbsentZero, 10)
  assert.equal(profile(player, weights, 15, 'unknown').ifAbsentZero, 8)
  assert.equal(profile(player, weights, 15, 'limited').ifAbsentZero, null)
  const out = profile(player, weights, 15, 'out')
  assert.equal(out.scenario, 0)
  assert.equal(out.ifAbsentZero, 0)
  assert.equal(out.model, 20)
  assert.deepEqual(player, original)
  assert.deepEqual(profile(player, weights, 15), profile(player, weights, 15, 'unknown'))
})

test('an absent or limited player pauses calls even when the other player has a strong lead', () => {
  const favorite = profile(player, weights, null, 'active')
  assert.equal(startCall(favorite, rival, null).id, player.id)
  for (const status of ['limited', 'out']) {
    const blocked = profile(rival.player, weights, null, status)
    assert.equal(startCall(favorite, blocked, null).lean, null)
    assert.equal(startCall(blocked, favorite, null).lean, null)
    assert.equal(startCall(profile(player, weights, null, status), rival, null).lean, null)
    assert.equal(startCall(profile(player, weights, null, status), blocked, null).lean, null)
  }
  for (const minutes of [0, -1, NaN, Infinity]) {
    assert.equal(startCall(favorite, profile(rival.player, weights, minutes, 'active'), null).lean, null)
  }
  assert.equal(startCall(favorite, rival, 'Game started').lean, null)
  assert.equal(startCall(profile(player, weights, 5, 'active'), rival, null).lean, null)
  assert.equal(startCall(profile({ ...player, errors: [] }, weights, null, 'active'), rival, null).lean, null)
})

test('sum signed within-game residuals before taking absolute error and keep scenarios separate', () => {
  const adjusted = make({}, 15)
  assert.equal(adjusted.mae, 2)
  assert.equal(adjusted.scenario, 10)
  assert.equal(adjusted.ifAbsentZero, 8)
  assert.equal(make({}, 0).scenario, 0)
  assert.equal(make({ avgMinutes: 0 }, 8).scenario, null)
  assert.equal(make({ availability: null }).ifAbsentZero, null)
  assert.equal(make({ errors: [] }).mae, null)
  assert.equal(make().model, 20)
})

test('start suggestions abstain on close, unsupported or conflicting projections and stale timing', () => {
  assert.equal(startCall(make(), rival, null).lean, 'A')
  assert.equal(startCall(rival, make(), null).lean, 'A')
  for (const alternative of [
    make({ id: 2 }), make({ date: '2027-01-02' }), make({ baseline: null }),
    make({ availability: null }), make({ availability: 0.25 }), make({}, 12),
    make({ baseline: stats(9) }), make({ pred: stats(11) }),
    make({ errors: player.errors.slice(0, 4) }), make({ errors: Array(5).fill(stats(11)) }),
  ]) assert.equal(startCall(alternative, rival, null).lean, null)

  const time = Date.parse(player.generated)
  assert.equal(lockReason(player, time), null)
  for (const block of [
    lockReason(player, Date.parse(player.tip)),
    lockReason({ ...player, qualified: false }, time),
    lockReason({ ...player, tip: null }, time),
    lockReason({ ...player, generated: '2026-12-30T01:00:00Z' }, time),
    lockReason(player, time - 1),
  ]) assert.equal(startCall(make(), rival, block).lean, null)
})

// Five qualifying dates, twenty forecasts each. No selection can have five
// earlier box scores until date six, when the availability pool also reaches 100.
function history() {
  return Array.from({ length: 6 }, (_, i) => ({
    date: '2026-12-0' + (i + 1),
    rows: Array.from({ length: i === 5 ? 2 : 20 }, (_, k) => ({
      ...row(k, k === 0 ? 20 : 8, k === 0 ? 21 : 9, k === 0 ? 19 : 10),
      name: 'P' + k, preTip: true,
    })),
  }))
}

test('walk-forward check applies actual start filters and never trains on the current date', () => {
  const days = history()
  const expected = { eligible: 951, calls: 1, missing: 0, both: { wins: 1, pairs: 1 }, zero: { wins: 1, pairs: 1 } }
  assert.deepEqual(startHistory([...days].reverse(), weights), expected)
  days[5].rows[1].actual = stats(89)
  const loss = { wins: 0, pairs: 1 }
  assert.deepEqual(startHistory(days, weights), { ...expected, both: loss, zero: loss })
  days[5].rows[0].baseline = stats(4)
  assert.equal(startHistory(days, weights).calls, 0)
  assert.equal(startHistory(days.slice(0, 5), weights).calls, 0)
})

test('walk-forward recheck treats only missing players as optional zeros and never counts ties', () => {
  const days = history()
  const [a, b] = days[5].rows
  a.status = 'no_player'
  a.actual = null
  assert.deepEqual(startHistory(days, weights), {
    eligible: 951, calls: 1, missing: 0,
    both: { wins: 0, pairs: 0 }, zero: { wins: 0, pairs: 1 },
  })
  b.actual = stats(0)
  assert.equal(startHistory(days, weights).zero.pairs, 0)
  b.actual = stats(20)
  a.status = 'missing_game'
  const result = startHistory(days, weights)
  assert.equal(result.missing, 1)
  assert.equal(result.zero.pairs, 0)
})

test('a missing game or late forecast cannot qualify a player or fill the 100-row pool', () => {
  const days = history()
  days[0].rows[5].preTip = false
  assert.equal(startHistory(days, weights).calls, 0)
  days[0].rows[5].preTip = true
  days[0].rows[5].status = 'missing_game'
  assert.equal(startHistory(days, weights).calls, 0)
  days[0].rows[5].status = 'no_player'
  days[0].rows[5].actual = null
  assert.equal(startHistory(days, weights).calls, 1)
  days[0].rows[0].status = 'no_player'
  days[0].rows[0].actual = null
  assert.equal(startHistory(days, weights).calls, 0)
})
