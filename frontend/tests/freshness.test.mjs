import test from 'node:test'
import assert from 'node:assert/strict'
import { ageLabel, aligned, gameLabel } from '../lib/freshness.ts'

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
