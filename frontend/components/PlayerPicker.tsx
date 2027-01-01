'use client'

import { useRef, useState } from 'react'
import { ChevronDown } from 'lucide-react'
import type { Candidate } from '@/lib/slateLab'

const clock = new Intl.DateTimeFormat('en-US', { hour: 'numeric', minute: '2-digit', timeZone: 'America/New_York' })
const search = (name: string) => name.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().trim()

export default function PlayerPicker({ label, players, value, onChange }: {
  label: string; players: Candidate[]; value: Candidate | null; onChange: (p: Candidate) => void
}) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const panel = useRef<HTMLDetailsElement>(null)
  const key = search(query)
  const matches = open ? players.filter(p => search(p.name + ' ' + p.team).includes(key)) : []
  const tip = Date.parse(value?.tip ?? '')
  function close() {
    panel.current.open = false
    panel.current.querySelector('summary').focus()
  }
  return (
    <details ref={panel} className="min-w-0 rounded-xl border border-white/15 bg-black/20"
      onToggle={e => { setOpen(e.currentTarget.open); setQuery('') }}
      onKeyDown={e => { if (e.key === 'Escape') close() }}>
      <summary className="flex cursor-pointer items-center justify-between gap-2 rounded-xl p-3">
        <span>
          <span className="block text-xs font-semibold uppercase tracking-wide text-secondary">{label}</span>
          <span className="font-semibold">{value?.name ?? 'Choose player'}</span>
          {value && <span className="block text-sm text-text-secondary">{value.team} {value.home ? 'vs' : '@'} {value.opponent}
            {' · '}{Number.isFinite(tip) ? clock.format(tip) + ' ET' : 'Tip unknown'}</span>}
        </span>
        <ChevronDown className="shrink-0 text-secondary" aria-hidden size={18} />
      </summary>
      {open && <div className="p-2 pt-0">
        <input autoFocus type="search" aria-label={label + ' name or team'} placeholder="Name or team"
          className="w-full rounded-md border border-white/15 bg-background p-2"
          value={query} onChange={e => setQuery(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && matches.length === 1) { onChange(matches[0]); close() } }} />
        <div className="mt-1 max-h-48 overflow-y-auto">
          {!matches.length && <p className="py-2 text-sm text-text-secondary">No other player matches.</p>}
          {matches.map(p => <button type="button" key={p.id} onClick={() => { onChange(p); close() }}
            className="block w-full rounded px-2 py-2 text-left text-sm hover:bg-white/10 focus:bg-white/10">
            {p.name} · {p.team}
          </button>)}
        </div>
      </div>}
    </details>
  )
}
