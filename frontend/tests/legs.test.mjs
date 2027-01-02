import test from 'node:test'
import assert from 'node:assert/strict'
import { lockReason } from '../lib/slateLab.ts'
import { breakEven, checkLeg, checkTicket, editLeg, jointScenario, nearbyLines, parseLine, singleLeg, twoWay } from '../lib/legs.ts'

const player = {
  id: 1, date: '2027-01-01', game: 'g1', qualified: true, home: true, avgMinutes: 30,
  pred: { pts: 16, reb: 6, ast: 3 }, hist: { ast: [10, 10, 20, 10, 50] },
}
const leg = { player, side: 'over', line: 3, stat: 'ast' }
const second = { ...leg, stat: 'pts', line: 15.5 }

test('strict positive half/whole lines and integer American prices', () => {
  for (const value of ['', '0', '1.25', '-50', '0x10', '1e1', 'Infinity', '2.5x']) assert.equal(parseLine(value), null)
  assert.equal(parseLine('.5'), .5)
  assert.equal(parseLine(' 22 '), 22)
  for (const value of ['', '0', '-99', '99', '+', '2.3', '1e3', 'NaN', '0x64']) assert.equal(breakEven(value), null)
  assert.equal(breakEven('-110'), 110 / 210)
  assert.equal(breakEven('+150'), .4)
  assert.equal(breakEven('100'), .5)
})

test('whole lines remove pushes from the denominator, half lines resolve every sample', () => {
  assert.deepEqual(singleLeg(leg), { count: 100, push: 10, wins: 50, low: 0, high: 4, rate: 50 / 90 })
  assert.equal(singleLeg({ ...leg, side: 'under' }).rate, 40 / 90)
  assert.equal(singleLeg({ ...leg, line: 2.5 }).rate, .6)
  assert.equal(singleLeg({ ...leg, line: 2.5, side: 'under' }).rate, .4)
})

test('reject malformed, unsupported or tiny pools and suppress extreme tails', () => {
  for (const ast of [null, [0, 99], [100, NaN], [-2, 102], [1.1, 200]]) {
    assert.equal(singleLeg({ ...leg, player: { ...player, hist: { ast } } }), null)
  }
  assert.equal(singleLeg({ ...leg, player: { ...player, qualified: false } }), null)
  assert.equal(singleLeg({ ...leg, line: 50 }).rate, null)
  assert.equal(singleLeg({ ...leg, player: { ...player, hist: { ast: [0, 0, 0, 100] } } }).rate, null)
})

const days = Array.from({ length: 6 }, (_, d) => ({
  date: '2026-12-0' + (d + 1),
  rows: Array.from({ length: 6 }, (_, i) => ({
    ...player, game: d + '/' + i, status: 'scored',
    actual: { pts: i < 3 ? 19 : 12, ast: i < 3 ? 4 : i === 5 ? 3 : 2, reb: 6 },
    // All actual-minute values are included even when outside the postgame population.
    restricted: false, minutes: 8,
  })),
}))

test('transfer a coherent player vector once per game with any push excluded', () => {
  const joint = jointScenario([leg, second], days)
  assert.deepEqual(joint, {
    error: null, resolved: 30, pushes: 6, wins: 18, rate: .6,
    dates: 6, independent: .36, low: .6, high: .6,
  })
  assert.deepEqual(jointScenario([second, leg], days), joint)
  assert.match(jointScenario([leg, second], days.slice(1)).error, /Only 25/)
  assert.match(jointScenario([leg, second], [...days, ...days]).error, /twice/)
  for (const change of [{ qualified: false }, { status: 'no_player' }, { avgMinutes: 20 }, { home: false },
    { pred: { ...player.pred, pts: 4 } }]) {
    const wrong = days.map(d => ({ ...d, rows: d.rows.map(r => ({ ...r, ...change })) }))
    assert.match(jointScenario([leg, second], wrong).error, /Only 0/)
  }
  assert.match(jointScenario([leg, second], days.map(d => ({ ...d, date: player.date }))).error, /Only 0/)
})

test('distinct teammates need separate roles, opponents keep their side, unsupported combinations fail closed', () => {
  const other = { ...second, player: { ...player, id: 2, avgMinutes: 34 } }
  const opp = { ...other, player: { ...other.player, home: false } }
  const withTeammate = days.map(d => ({
    ...d, rows: d.rows.flatMap(r => [r, { ...r, id: 5, avgMinutes: 34, actual: { ...r.actual, pts: 32 - r.actual.pts } }]),
  }))
  assert.match(jointScenario([leg, other], days).error, /Only 0/)
  assert.equal(jointScenario([leg, other], withTeammate).wins, 0)
  assert.match(jointScenario([leg, opp], withTeammate).error, /Only 0/)
  assert.match(jointScenario([leg, { ...leg, side: 'under' }], days).error, /only once/)
  assert.match(jointScenario([leg, { ...opp, player: { ...opp.player, game: 'g2' } }], days).error, /Different games/)
  assert.match(jointScenario([leg], days).error, /two to four/)
})


test('clock expiry moves a verified pregame forecast to review while timing and eligibility errors block it', () => {
  const p = { ...player, generated: '2027-01-01T09:30:00Z', tip: '2027-01-01T23:30:00Z' }
  const now = Date.parse(p.generated)
  const check = (row, at) => checkLeg({ ...leg, player: row, line: '3', price: '-110' }, lockReason(row, at))
  assert.equal(check(p, now).review, false)
  assert.equal(check(p, now).estimate.rate, 50 / 90)
  for (const late of [check(p, Date.parse(p.tip)), check({ ...p, generated: '2026-12-29T10:00:00Z' }, now)]) {
    assert.ok(late.review)
    assert.equal(late.estimate.rate, 50 / 90)
  }
  for (const bad of [check(p, now - 1), check({ ...p, generated: p.tip }, now), check({ ...p, tip: null }, now),
    check({ ...p, qualified: false }, Date.parse(p.tip))]) {
    assert.equal(bad.estimate, null)
    assert.equal(bad.review, false)
  }
})

test('four legs can share two opponent profiles, or four distinct players with the same result', () => {
  const cards = days.map(d => ({
    ...d, rows: d.rows.flatMap(r => [r, { ...r, id: 2 }, { ...r, id: 3, home: false }, { ...r, id: 4, home: false }]),
  }))
  const opp = { ...player, id: 3, home: false }
  const same = [leg, second, { ...leg, player: opp }, { ...second, player: opp }]
  const four = same.map((l,i) => ({ ...l, player: { ...l.player, id: i + 1 } }))
  assert.equal(jointScenario(same, cards).wins, 18)
  assert.deepEqual(jointScenario(four, cards), jointScenario(same, cards))
  assert.deepEqual(jointScenario(four.slice().reverse(), cards), jointScenario(four, cards))
  assert.match(jointScenario([...four, leg], cards).error, /two to four/)
})

test('two-way benchmark uses both implied prices and keeps raw break-even separate', () => {
  const market = { ...leg, line: '3', price: '-110', opposite: '-110' }
  const check = checkLeg(market, null)
  assert.equal(check.price, 110 / 210)
  assert.equal(check.normalized, .5)
  assert.equal(check.estimate.rate, 50 / 90)
  const first = breakEven('-125'), second = breakEven('+105')
  assert.equal(twoWay(first, second), first / (first + second))
  assert.equal(twoWay(second, first), second / (first + second))
  for (const bad of [null, NaN, 0, 1, .25]) assert.equal(twoWay(.5, bad), null)
  for (const change of [{ price: '' }, { opposite: 'bad' }, { opposite: '+200' }, { line: '7' }]) {
    assert.equal(checkLeg({ ...market, ...change }, null).normalized, null)
  }
  for (const reason of ['Game started', 'Stale forecast', 'Outside pregame filter']) {
    assert.equal(checkLeg(market, reason).normalized, null)
  }
})

test('editing a selection cannot reuse quotes from an old player, line or side', () => {
  const draft = { ...leg, line: '2.5', price: '+105', opposite: '-125' }
  for (const patch of [{ player: { ...player, id: 2 } }, { stat: 'pts' }, { side: 'under' }, { line: '3' }]) {
    const next = editLeg(draft, patch)
    assert.equal(next.price, '')
    assert.equal(next.opposite, '')
    assert.equal(next.line, patch.stat || patch.player ? '' : patch.line ?? draft.line)
  }
  assert.equal(editLeg(draft, { price: '-120' }).opposite, '')
  assert.equal(editLeg(draft, { opposite: '-140' }).price, '+105')
})

test('line sensitivity uses the correct denominator and suppresses unsupported thresholds', () => {
  assert.deepEqual(nearbyLines(leg), [{ line: 2, rate: 60 / 80 }])
  assert.deepEqual(nearbyLines({ ...leg, line: 2.5 }), [{ line: 1.5, rate: .8 }, { line: 3.5, rate: .5 }])
  assert.deepEqual(nearbyLines({ ...leg, line: .5, side: 'under' }), [{ line: 1.5, rate: .2 }])
  assert.deepEqual(nearbyLines({ ...leg, line: 4 }), [])
})

test('joint price comparison needs a supported, unlocked same-game ticket with no whole lines', () => {
  const hist = { ...player.hist, pts: [...Array(15).fill(0), 50, 50] }
  const p = { ...player, hist }
  const check = (stat, line, player = p, lock = null) => checkLeg({ ...leg, player, stat, line, price: '' }, lock)
  const a = check('pts', '15.5'), b = check('ast', '2.5')
  assert.equal(checkTicket([a, b], days).priceable, true)
  for (const group of [
    [a], [a, b, a, b, a], [a, a], [a, check('ast', '3')], [a, check('ast', '8.5')],
    [a, check('ast', '2.5', { ...p, game: 'another' })], [a, check('ast', '2.5', p, 'Game started')],
    [check('pts', '15.5', p, 'Game started'), check('ast', '2.5', p, 'Stale forecast')],
  ]) assert.equal(checkTicket(group, days).priceable, false)
  const onlyWins = days.map(d => ({ ...d, rows: d.rows.map(r => ({ ...r, actual: { pts: 30, ast: 5 } })) }))
  assert.equal(checkTicket([a, b], onlyWins).priceable, false)
  assert.equal(checkTicket([a, b], days.slice(0, 3)).priceable, false)
})
