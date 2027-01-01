/**
 * Data sources include published files and committed historical summaries.
 *
 * Files are fetched server-side from the public Hugging Face repos (the `resolve`
 * endpoint redirects to a CDN and only allows browser CORS from huggingface.co) with
 * five-minute revalidation for the slate and scorecard, one hour otherwise. There is no API server. A 404 returns null. It cannot establish whether games were scheduled.
 */

import allRowsBaseline from './all_rows_baseline.json'
import ledgerRule from './ledger_rule.json'
import policySummary from './policy_summary.json'

export const DATASET_REPO = 'cbratkovics/nba-game-logs'
export const MODEL_REPO = 'cbratkovics/nba-stat-predictor'
/**
 * The published model has one identity, mirrored from nba/config.py (a test checks the
 * mirror): MODEL_COMMIT is the git commit of the training code (metrics.json git_sha),
 * MODEL_REVISION the Hugging Face commit holding the model files. Shown everywhere as
 * `commit 50a3b2e / HF fb427de`.
 */
export const MODEL_REVISION = 'fb427de136e1d6c4b591ae30cf30488f44935182'
export const MODEL_COMMIT = '50a3b2e33b443d1db19274cea27467072ebfb3f8'
export const REPLAY_SEASON = '2025-26'
/** The out-of-sample season of the paper ledger (nba/ledger/rule.py first_live_date). */
export const LEDGER_SEASON = '2026-27'
export const REVALIDATE_SECONDS = 3600

/** `commit <git> / HF <revision>`; a revision other than the pinned one is shown alone. */
export function modelIdentity(revision: string = MODEL_REVISION, commit: string | null = null): string {
  const git = commit ?? (revision === MODEL_REVISION ? MODEL_COMMIT : null)
  return git ? `commit ${git.slice(0, 7)} / HF ${revision.slice(0, 7)}` : `HF ${revision.slice(0, 7)}`
}

/**
 * The two populations a metric can be computed on. Every page that shows a metric names
 * the population next to it, because the answer to "does the model beat the last-10 mean"
 * differs between them (see AUDIT.md section 15, item 1).
 */
export const POPULATION = {
  headline: (minMinutes: number) =>
    `players with at least ${minMinutes} minutes and both baselines defined`,
  allRows: 'every replayed player-game with a box score and a last-10 baseline for every target (all rows)',
  nightlyAll: 'every slated player-game with a box score (all rows)',
  nightlyRestricted: 'restricted rows (at least 10 minutes, both baselines defined)',
}

/** A date relative to the replay cutoff cannot establish freshness or job provenance. */
export function briefMode(date: string, lastReplayDate: string | null | undefined): 'replay period' | 'after replay period' | 'period unknown' {
  if (!lastReplayDate) return 'period unknown'
  return date <= lastReplayDate ? 'replay period' : 'after replay period'
}

export const DATASET_BASE = `https://huggingface.co/datasets/${DATASET_REPO}/resolve/main`
export const MODEL_BASE = `https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}`

export const LINKS = {
  dataset: `https://huggingface.co/datasets/${DATASET_REPO}`,
  model: `https://huggingface.co/${MODEL_REPO}`,
  github: 'https://github.com/cbratkovics/nba-ai-ml',
  evidence: 'https://github.com/cbratkovics/nba-ai-ml/blob/main/README.md#run-evidence',
  reconciliation: 'https://github.com/cbratkovics/nba-ai-ml/blob/main/docs/reconciliation.md',
}

/** Paths read from the dataset repo. */
export const DATASET_PATHS = {
  latest: 'predictions/latest.json',
  rolling: 'predictions/rolling_metrics.json',
  replaySummary: `replay/${REPLAY_SEASON}/replay.json`,
  replayDaily: `replay/${REPLAY_SEASON}/daily_mae.json`,
  replaySample: (date: string) => `replay/${REPLAY_SEASON}/sample_${date}.json`,
  replaySlateIndex: `replay/${REPLAY_SEASON}/slates/index.json`,
  replaySlate: (date: string) => `replay/${REPLAY_SEASON}/slates/${date}.json`,
  briefIndex: 'brief/index.json',
  briefLatest: 'brief/latest.json',
  brief: (date: string) => `brief/${date}.json`,
  decisionsLatest: 'decisions/latest.json',
  /** gold/<mart>.json: the small gold marts the warehouse exports as JSON (ADR-0033). */
  gold: (mart: GoldMart) => `gold/${mart}.json`,
  goldManifest: 'gold/_export_manifest.json',
}
/** Path read from the model repo. */
export const MODEL_PATHS = { metrics: 'metrics.json' }

export type Target = 'pts' | 'reb' | 'ast'
export const TARGETS: Target[] = ['pts', 'reb', 'ast']
export const TARGET_LABEL: Record<Target, string> = {
  pts: 'Points',
  reb: 'Rebounds',
  ast: 'Assists',
}

// ---------- shapes of the published files ----------

export interface SlatePrediction {
  player_id: number
  player_name: string
  team: string
  opponent: string
  home: boolean
  pred_pts: number
  pred_reb: number
  pred_ast: number
}

export interface LatestSlate {
  date: string
  model_revision: string
  dataset_revision: string
  generated_at: string
  n_games: number
  n_players: number
  predictions: SlatePrediction[]
}

export interface RollingLine {
  date: string
  n_predicted: number
  n_with_actuals: number
  n_missing_actuals: number
  n_missing_game_not_ingested: number
  n_missing_player_did_not_play: number
  mae: Record<Target, number | null>
  mae_restricted: Record<Target, number | null>
  n_restricted: number
  rolling_30d: { days: number; n: number; mae: Record<Target, number | null> }
}

export interface MetricValues {
  mae: number
  rmse: number
  r2: number
  n: number
}

export interface MetricsReport {
  generated_at: string
  git_sha: string
  dataset: { repo: string; version: string }
  split: {
    train_seasons: string[]
    holdout_season: string
    train_dates: { start: string; end: string }
    holdout_dates: { start: string; end: string }
    n_train_rows: number
    n_holdout_rows: number
    min_minutes: number
  }
  features: string[]
  metrics: Record<Target, Record<'model' | 'baseline_last10' | 'baseline_season', MetricValues>>
}

export interface ReplaySummary {
  season: string
  generated_at: string
  model_revision: string
  dataset_revision: string
  reference: { model_mae: Record<Target, number>; n: number }
  n_dates: number
  n_predicted: number
  n_with_actuals: number
  n_missing_actuals: number
  n_restricted: number
  mae_restricted: Record<Target, number>
  mae_unrestricted: Record<Target, number>
  unpredicted_actual_rows: { all: number; minutes_ge_min: number }
  diff_vs_metrics_json: Record<Target, number>
  tolerance: number
  passed: boolean
}

export interface ReplayDay {
  date: string
  n: number
  model: Record<Target, number>
  baseline_last10: Record<Target, number>
}

/**
 * The all-rows season comparison, from the committed report
 * reports/replay_all_rows_<season>.json (a copy of the replay's daily MAE file), derived by
 * `python -m nba.models.evaluate all-rows` and checked against that report by a test. The
 * pages import this file; they never compute the headline all-rows numbers from a fetch.
 */
export interface AllRowsBaseline {
  season: string
  population: string
  source_file: string
  source_sha256: string
  n_dates: number
  first_date: string | null
  last_date: string | null
  n: number
  model_mae: Record<Target, number | null>
  baseline_last10_mae: Record<Target, number | null>
  baseline_wins: Target[]
}
export const ALL_ROWS_BASELINE = allRowsBaseline as AllRowsBaseline

// ---------- the decision policy (ADR-0001, ADR-0015) ----------

export type Population = 'min10' | 'all'
export const POPULATIONS: Population[] = ['min10', 'all']
export const POPULATION_LABEL: Record<Population, string> = {
  min10: 'Restricted sample',
  all: 'All rows',
}
export type Call = 'over' | 'under' | 'no_call'

export interface CoveragePoint {
  threshold: number
  coverage: number
  n_resolved: number
  hit_rate: number | null
  season_mean_same_rows_hit_rate: number | null
  season_mean_own_hit_rate: number | null
}

export interface PolicyTarget {
  n: number
  threshold: number
  n_called: number
  coverage: number
  n_resolved: number
  n_push: number
  n_hit: number
  hit_rate: number | null
  baselines: {
    coin_flip: { hit_rate: number; n: number; half_width_95: number | null }
    season_mean_sign: {
      n: number
      n_hit: number
      n_miss: number
      n_tie: number
      n_missing: number
      hit_rate: number | null
      same_rows: boolean
      abstentions_scored_as: number
      own_threshold_n_called: number
      own_threshold_hit_rate: number | null
    }
  }
  model_beats_both: boolean
  verdict: string
  bands: {
    quantiles: { q10: number; q25: number; q75: number; q90: number }
    coverage_50: number | null
    coverage_80: number | null
  }
  coverage_curve: CoveragePoint[]
}

/**
 * The policy evaluation the page imports, derived from the committed artifact
 * reports/policy_<season>.json by `python -m nba.decisions.evaluate` and checked against it
 * by a test. Thresholds and bands are in-sample on the replay season; the file says so.
 */
export interface PolicySummary {
  season: string
  generated_at: string
  git_sha: string
  model_revision: string
  model_commit: string
  in_sample: boolean
  in_sample_note: string
  min_coverage: number
  source_file: string
  source_sha256: string
  definitions: Record<string, string>
  populations: Record<
    Population,
    { description: string; n: number; targets: Record<Target, PolicyTarget>; model_beats_both_everywhere: boolean }
  >
}
export const POLICY_SUMMARY = policySummary as PolicySummary

export interface DecisionTarget {
  prediction: number
  baseline_last10: number | null
  edge: number | null
  populations: Record<Population, { call: Call; band_50: [number, number]; band_80: [number, number] }>
}

export interface DecisionRow {
  game_id: string
  player_id: number
  player_name: string
  team: string
  opponent: string
  home: boolean
  targets: Record<Target, DecisionTarget>
}

/** decisions/latest.json: the slate's calls under the committed policy (nba/decisions/decide.py). */
export interface DecisionsLatest {
  date: string
  model_revision: string
  dataset_revision: string
  generated_at: string
  policy: {
    season: string
    report: string
    git_sha: string
    in_sample: boolean
    populations: Record<
      Population,
      {
        description: string
        targets: Record<
          Target,
          {
            threshold: number
            hit_rate_in_sample: number | null
            coverage_in_sample: number
            model_beats_both: boolean
            verdict: string
            band_quantiles: { q10: number; q25: number; q75: number; q90: number }
          }
        >
      }
    >
  }
  n_games: number
  n_players: number
  n_calls: Record<Population, Record<Target, number>>
  rows: DecisionRow[]
}

export interface ReplayDaily {
  season: string
  population: string
  n_dates: number
  first_date: string | null
  last_date: string | null
  sample_date: string | null
  sample_file: string | null
  days: ReplayDay[]
}

export interface SampleRow {
  game_id: string
  player_id: number
  player_name: string
  team: string
  opponent: string
  home: boolean
  pred_pts: number
  pred_reb: number
  pred_ast: number
  actual_pts: number | null
  actual_reb: number | null
  actual_ast: number | null
  minutes: number | null
  has_actual: boolean
}

export interface ReplaySample {
  date: string
  model_revision: string
  dataset_revision: string
  n_games: number
  n_players: number
  n_with_actuals: number
  rows: SampleRow[]
}

/**
 * replay/<season>/slates/<date>.json: one replayed date (nba/predict/replay.py). Every
 * file says `kind: 'replay'`: a backtest scored against the stored game logs, never a
 * live slate. `did_not_play` marks a slated player whose game was ingested without a row
 * for them; the prediction is kept and the row has no actuals.
 */
export interface ReplaySlateRow extends SampleRow {
  did_not_play: boolean
}

export interface ReplaySlateGame {
  game_id: string
  home: string
  away: string
  n_players: number
  n_with_actuals: number
}

export interface ReplaySlate {
  kind: 'replay'
  season: string
  date: string
  model_revision: string
  dataset_revision: string
  n_games: number
  n_players: number
  n_with_actuals: number
  n_did_not_play: number
  /** That date's n and MAE per target for the model and the last-10 baseline (the daily_mae entry). */
  metrics: {
    population: string
    n: number
    model: Record<Target, number | null>
    baseline_last10: Record<Target, number | null>
  }
  games: ReplaySlateGame[]
  rows: ReplaySlateRow[]
}

/** replay/<season>/slates/index.json: the replayed dates with their game counts. */
export interface ReplaySlateIndex {
  kind: 'replay'
  season: string
  n_dates: number
  first_date: string | null
  latest: string | null
  dates: { date: string; n_games: number; n_players: number; n_with_actuals: number; file: string }[]
}

export interface BriefFinding {
  kind: string
  severity: 'info' | 'warning' | 'critical'
  evidence: { tool: string; args: Record<string, unknown>; values: unknown }
  text: string
  ungrounded_numbers?: number[]
}

export interface Brief {
  date: string
  run_date: string
  status: 'ok' | 'ungrounded' | 'agent_unavailable'
  summary: string
  findings: BriefFinding[]
  dropped_findings?: BriefFinding[]
  grounding?: { checked: number; dropped: number }
  tool_calls_made: number
  model_id: string
  latency_ms: number
  error?: string
  generated_at: string
}

export interface BriefIndex {
  dates: string[]
  latest: string | null
}

// ---------- the pre-registered paper-bet rule (ADR-0030) ----------

/**
 * The committed mirror of nba/ledger/rule.py RULE with its hash, rendered by
 * `python -m nba.ledger.rule --mirror` and checked by a test, so the ledger page states the
 * rule the warehouse applied without reading anything private.
 */
export interface LedgerRuleMirror {
  rule_hash: string
  rule: {
    version: string
    status: string
    registered_on: string
    first_live_date: string
    model: { revision: string; feature_version: string }
    markets: { api: string[]; manual: string[] }
    books: { api: string[]; manual: string[] }
    line_sources: { api: string; manual: string }
    snapshot: { scheduled_utc: string; scope: string }
    eligibility: {
      min_prior_games_season: number
      min_minutes_mean_last10: number
      max_input_staleness_days: number
      why: string
    }
    edge: { threshold_by_market: Record<string, number>; measured_against: string; why: string }
    stake: { units: number; risked: string; profit_on_win: string }
    settlement: Record<string, string>
    side_bias: string
    reading: { too_early_below_settled_bets: number; then: string; power_note: string }
    headline: string
    reporting: string
  }
}
export const LEDGER_RULE = ledgerRule as LedgerRuleMirror

// ---------- the gold marts the site reads (ADR-0033) ----------

/**
 * The warehouse's weekly full refresh (and any nightly that built it) exports these marts
 * to gold/<mart>.json in the dataset repo. A page reads the mart first and falls back to
 * the product file it read before when the mart is not published; either way it names the
 * source it rendered from. Marts are filtered to the pinned model and the replay season on
 * the page, never trusted to hold one row.
 */
export type GoldMart =
  | 'mart_holdout_metrics'
  | 'mart_daily_metrics'
  | 'mart_policy_metrics'
  | 'mart_policy_sweep'
  | 'mart_ledger'
  | 'mart_ledger_by_side'
  | 'mart_ledger_by_edge'
  | 'mart_ledger_coverage'

export type RunKind = 'replay' | 'nightly'

export interface GoldHoldoutMetric {
  season: string
  run_kind: RunKind
  model_revision: string
  feature_version: string
  dataset_revision: string
  population: Population
  target: Target
  n: number
  model_mae: number
  model_rmse: number
  baseline_last10_mae: number
  model_minus_baseline_mae: number
}

export interface GoldDailyMetric {
  season: string
  run_kind: RunKind
  model_revision: string
  feature_version: string
  game_date: string
  population: Population
  target: Target
  n: number
  model_mae: number
  baseline_last10_mae: number
}

export interface GoldPolicyMetric {
  season: string
  run_kind: RunKind
  model_revision: string
  population: Population
  target: Target
  threshold: number
  n: number
  n_called: number
  coverage: number
  n_resolved: number
  n_push: number
  n_hit: number
  hit_rate: number | null
  net_correct: number
  coin_flip_hit_rate: number
  coin_flip_half_width_95: number | null
  season_mean_same_rows_n: number
  season_mean_same_rows_n_hit: number
  season_mean_same_rows_n_miss: number
  season_mean_same_rows_n_tie: number
  season_mean_same_rows_n_missing: number
  season_mean_same_rows_hit_rate: number | null
  model_beats_both: boolean
  band_coverage_50: number | null
  band_coverage_80: number | null
}

export interface GoldPolicySweepPoint {
  season: string
  run_kind: RunKind
  model_revision: string
  population: Population
  target: Target
  threshold: number
  n: number
  n_called: number
  coverage: number
  n_resolved: number
  n_push: number
  n_hit: number
  hit_rate: number | null
  net_correct: number
  season_mean_same_rows_n: number
  season_mean_same_rows_n_hit: number
  season_mean_same_rows_n_miss: number
  season_mean_same_rows_n_tie: number
  season_mean_same_rows_n_missing: number
  season_mean_same_rows_hit_rate: number | null
  season_mean_own_n_called: number
  season_mean_own_hit_rate: number | null
}

/** mart_ledger: the paper ledger per (season, source_group, book, market); ADR-0030/0031. */
export interface GoldLedgerRow {
  season: string
  source_group: 'api' | 'manual' | string
  is_headline: boolean
  book: string
  market: string
  n_bets: number
  n_settled: number
  n_won: number
  n_lost: number
  n_push: number
  n_void: number
  n_pending: number
  nights_with_bets: number
  hit_rate: number | null
  hit_rate_half_width_95: number | null
  breakeven_hit_rate: number | null
  units_staked: number
  units_profit: number
  roi_units: number | null
  roi_half_width_95: number | null
  /** too early (under 100 settled) / beats break-even / below break-even / inconclusive (ADR-0030). */
  verdict: string
  evaluation: 'out_of_sample'
}

export interface GoldLedgerBySide {
  season: string
  source_group: string
  is_headline: boolean
  market: string
  side: 'over' | 'under' | string
  n_bets: number
  n_settled: number
  n_won: number
  n_pending: number
  hit_rate: number | null
  hit_rate_half_width_95: number | null
  breakeven_hit_rate: number | null
  units_staked: number
  units_profit: number
  roi_units: number | null
  roi_half_width_95: number | null
  evaluation: 'out_of_sample'
}

export interface GoldLedgerCoverage {
  season: string
  game_nights: number
  nights_captured: number
  nights_refused: number
  nights_no_games: number
  games_in_scope: number
  games_out_of_scope: number
  credits_charged: number
  lines_total: number
  lines_manual: number
  lines_unmatched_player: number
  lines_with_prediction: number
  lines_ineligible: number
  lines_prediction_after_line: number
  lines_after_tipoff: number
  bets_total: number
  bets_settled: number
  bets_pending: number
  bets_void: number
  nights_with_bets: number
  bets_per_captured_night: number | null
}

export interface GoldExportManifestRow {
  model: string
  row_count: number
  path: string
  json_path: string | null
  exported_at_utc: string
  target: string
  invocation_id: string
  code_commit: string
}

/** Which rows of a gold mart a page may use: the pinned model on the given season and run kind. */
export function pinnedRows<T extends { season: string; run_kind: RunKind; model_revision: string }>(
  rows: T[] | null,
  season: string,
  runKind: RunKind = 'replay',
): T[] {
  return (rows ?? []).filter((r) => r.season === season && r.run_kind === runKind && r.model_revision === MODEL_REVISION)
}

/** The gold daily rows of one population pivoted into the daily_mae.json day shape, in date order. */
export function dailyRowsToDays(rows: GoldDailyMetric[], population: Population): ReplayDay[] {
  const byDate = new Map<string, ReplayDay>()
  for (const r of rows) {
    if (r.population !== population) continue
    const day = byDate.get(r.game_date) ?? {
      date: r.game_date,
      n: r.n,
      model: { pts: NaN, reb: NaN, ast: NaN },
      baseline_last10: { pts: NaN, reb: NaN, ast: NaN },
    }
    // Never merge duplicate target rows or mix denominators in one point.
    if (day.n !== r.n || !TARGETS.includes(r.target) || !Number.isNaN(day.model[r.target]) ||
        !Number.isFinite(r.model_mae) || !Number.isFinite(r.baseline_last10_mae)) return []
    day.model[r.target] = r.model_mae
    day.baseline_last10[r.target] = r.baseline_last10_mae
    byDate.set(r.game_date, day)
  }
  return Array.from(byDate.values()).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0))
}

/** A short source line for a page: the gold file and when the warehouse exported it. */
export function goldSourceNote(mart: GoldMart, manifest: GoldExportManifestRow[] | null): string {
  const row = manifest?.find((m) => m.model === mart)
  const when = row ? `, exported ${row.exported_at_utc.slice(0, 10)} on target ${row.target}` : ''
  return `${DATASET_PATHS.gold(mart)} in the dataset repo (the warehouse's gold export${when})`
}

// ---------- fetching ----------

export interface Fetched<T> {
  data: T | null
  /** 200 when present, 404 when the file is not published yet. */
  status: number
  url: string
}

async function fetchText(url: string): Promise<{ text: string | null; status: number }> {
  const fast = [DATASET_PATHS.latest, DATASET_PATHS.rolling].some(path => url === DATASET_BASE + '/' + path)
  const res = await fetch(url, { next: { revalidate: fast ? 300 : REVALIDATE_SECONDS } })
  if (res.status === 404) return { text: null, status: 404 }
  if (!res.ok) throw new Error(`fetch ${url} failed with ${res.status}`)
  return { text: await res.text(), status: res.status }
}

export async function fetchJson<T>(url: string): Promise<Fetched<T>> {
  const { text, status } = await fetchText(url)
  return { data: text === null ? null : (JSON.parse(text) as T), status, url }
}

/** rolling_metrics.json is JSON Lines: one object per line. */
export async function fetchJsonLines<T>(url: string): Promise<Fetched<T[]>> {
  const { text, status } = await fetchText(url)
  if (text === null) return { data: null, status, url }
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T)
  return { data: lines, status, url }
}

export const getLatestSlate = () => fetchJson<LatestSlate>(`${DATASET_BASE}/${DATASET_PATHS.latest}`)
export const getRollingMetrics = () =>
  fetchJsonLines<RollingLine>(`${DATASET_BASE}/${DATASET_PATHS.rolling}`)
export const getReplaySummary = () =>
  fetchJson<ReplaySummary>(`${DATASET_BASE}/${DATASET_PATHS.replaySummary}`)
export const getReplayDaily = () => fetchJson<ReplayDaily>(`${DATASET_BASE}/${DATASET_PATHS.replayDaily}`)
export const getReplaySample = (date: string) =>
  fetchJson<ReplaySample>(`${DATASET_BASE}/${DATASET_PATHS.replaySample(date)}`)
export const getReplaySlateIndex = () =>
  fetchJson<ReplaySlateIndex>(`${DATASET_BASE}/${DATASET_PATHS.replaySlateIndex}`)
/** One date's replayed slate; the page fetches only the selected date, never the whole season. */
export const getReplaySlate = (date: string) =>
  fetchJson<ReplaySlate>(`${DATASET_BASE}/${DATASET_PATHS.replaySlate(date)}`)
export const getMetricsReport = () => fetchJson<MetricsReport>(`${MODEL_BASE}/${MODEL_PATHS.metrics}`)
export const getBriefIndex = () => fetchJson<BriefIndex>(`${DATASET_BASE}/${DATASET_PATHS.briefIndex}`)
export const getLatestBrief = () => fetchJson<Brief>(`${DATASET_BASE}/${DATASET_PATHS.briefLatest}`)
export const getBrief = (date: string) => fetchJson<Brief>(`${DATASET_BASE}/${DATASET_PATHS.brief(date)}`)
export const getLatestDecisions = () =>
  fetchJson<DecisionsLatest>(`${DATASET_BASE}/${DATASET_PATHS.decisionsLatest}`)
/** One exported gold mart as a JSON array; null (404) until the warehouse has pushed it. */
export const getGoldMart = <T,>(mart: GoldMart) => fetchJson<T[]>(`${DATASET_BASE}/${DATASET_PATHS.gold(mart)}`)
export const getGoldManifest = () =>
  fetchJson<GoldExportManifestRow[]>(`${DATASET_BASE}/${DATASET_PATHS.goldManifest}`)
