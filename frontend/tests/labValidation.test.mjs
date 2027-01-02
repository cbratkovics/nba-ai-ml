import test from 'node:test'
import assert from 'node:assert/strict'
import { alignedLab } from '../lib/labValidation.ts'
import { unpack } from '../lib/slateLab.ts'

const generated = '2027-01-01T17:00:00Z'
const tip = '2027-01-01T23:00:00Z'
const id = 11, name = 'Example', date = '2027-01-01'
const team = 'BOS', opponent = 'ATL', home = true
const pred = {pts: 20.234, reb: 3, ast: 1}
const latest = {
  date, generated_at: generated, dataset_revision: 'd', model_revision: 'm', n_players: 1, n_games: 1,
  predictions: [{player_id:id, player_name:name, team, opponent, home, pred_pts:20.23, pred_reb:3, pred_ast:1}],
}
const player = {
  date, id, name, team, opponent, home, generated, tip, game: 'game', pred, avgMinutes: 25, rest: 3, games: 9,
  qualified: true, hist: {pts:[50,50], reb:[50,50], ast:[50,50]}, availability: .9, sample: 0,
  appearances: 0, short: 0, errors: [], expectedMinutes:25,
}
const row = [id,name,team,opponent,'old',home,25,9,3,true,'2026-12-31T22:00:00Z','scored',11,true,true,
  [20,5,3],[21,3,2],[18,3,0]]
const days = [{date:'2026-12-31',rows:[row]}]
const payload = {version:'v1',source:'f'.repeat(40),date,model:'m',dataset:'d',players:[player],days}
const line = {date:days[0].date,n_predicted:1,n_with_actuals:1,n_restricted:1,n_missing_game_not_ingested:0,
  n_missing_player_did_not_play:0,mae:{pts:2,reb:2,ast:3},rolling_30d:{days:1}}

test('latest publication must match every player, forecast, provenance and accuracy metric', () => {
  const ok = (data, record=line) => alignedLab(data,latest,[record],'m')
  assert.ok(ok(payload))
  for (const change of [{team:'ATL'},{id:7},{generated:tip},{pred:{...pred,pts:20.22}},
    {availability:1.5},{avgMinutes:NaN},{sample:-1},{errors:[{}],sample:1,appearances:1}]) {
    assert.equal(ok({...payload,players:[{...player,...change}]}),false)
  }
  assert.equal(ok({...payload,model:'other'}),false)
  assert.equal(ok({...payload,dataset:'other'}),false)
  for (const change of [{date},{n_predicted:2},{n_restricted:0},{mae:{...line.mae,ast:2}}]) {
    assert.equal(ok(payload,{...line,...change}),false)
  }
})

test('wire decoder keeps real zeroes and rejects malformed, duplicate or false pregame records', () => {
  const result = unpack(days)[0].rows[0]
  assert.equal(result.actual.ast,0)
  assert.equal(result.pred.pts,20)
  assert.equal(result.baseline.reb,3)
  assert.equal(result.restricted,true)
  for (const broken of [[row,row],[row.slice(1)],[row.with(11,'no_player')],[row.with(14,false)],
    [row.with(15,[1,2])],[row.with(17,[null,2,3])],[row.with(6,12)]]) {
    assert.throws(() => unpack([{date,rows:broken}]))
  }
})

test('paired reports reconcile all games, disclosure limits and capture timing across midnight', () => {
  const report = {n:0, dates:0, games:1, counts:{sparse:1}, metrics:null}
  const tickets = {n:0, dates:0, counts:{}, metrics:null}
  const joint = {historical:report, prospective:report, tickets}
  const coverage = {dates:1, archived:0, captures:1, latestDate:days[0].date,
    latestAt:'2027-01-01T01:00:22Z', afterScheduleMinutes:300}
  const ok = patch => alignedLab({...payload, joint, coverage, ...patch}, latest, [line], 'm')
  assert.ok(ok({}))
  for (const patch of [{counts:{}},{games:2},{metrics:{wins:0}},{dates:2},{n:-1}]) {
    assert.equal(ok({joint:{...joint,historical:{...report,...patch}}}),false)
  }
  assert.equal(ok({joint:{...joint,tickets:{...tickets,n:1,dates:1}}}),false)
  for (const patch of [{afterScheduleMinutes:0},{latestDate:date},{captures:0},{archived:2}]) {
    assert.equal(ok({coverage:{...coverage,...patch}}),false)
  }
})
