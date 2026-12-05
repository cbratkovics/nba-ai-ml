/** Product age and job outcome are independent. A replay never resets either clock. */
export function ageLabel(when: string | undefined, hours: number, now: number) {
  if (!when) return 'Timestamp unavailable'
  const elapsed = now - Date.parse(when)
  if (!Number.isFinite(elapsed) || elapsed < 0) return 'Timing unknown'
  const age = Math.floor(elapsed / 3600000)
  return (elapsed > hours * 3600000 ? 'Stale' : 'Within window') + ' · ' + age + 'h old'
}

export function gameLabel(day: string, now: number) {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit',
  }).formatToParts(now)
  const today = ['year', 'month', 'day'].map(key => parts.find(p => p.type === key)?.value).join('-')
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || !Number.isFinite(Date.parse(day)) ||
      new Date(day).toISOString().slice(0, 10) !== day) return 'Invalid game date'
  if (day < today) return 'Historical slate'
  return day === today ? 'Today (ET)' : 'Future slate'
}

type Product = { date: string; n_players: number; model_revision: string; dataset_revision: string }
export function aligned(a: Product, b: Product) {
  return a.date === b.date && a.n_players > 0 && a.n_players === b.n_players &&
    !!a.model_revision && a.model_revision === b.model_revision &&
    !!a.dataset_revision && a.dataset_revision === b.dataset_revision
}
