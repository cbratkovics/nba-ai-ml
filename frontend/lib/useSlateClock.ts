'use client'

import { useEffect, useState } from 'react'
import type { Candidate } from './slateLab'

/** Recheck at each eligibility boundary and on return from a suspended tab. */
export function useSlateClock(players: Candidate[]) {
  const [now, setNow] = useState<number | null>(null)
  useEffect(() => {
    const update = () => setNow(Date.now())
    const time = Date.now()
    setNow(time)
    const cutoffs = new Set(players.flatMap(p => [
      Date.parse(p.tip ?? ''), Date.parse(p.generated), Date.parse(p.generated) + 36 * 3600000 + 1,
    ]))
    const timers = Array.from(cutoffs).filter(t => t > time && t - time < 2 ** 31)
      .map(t => window.setTimeout(update, t - time + 1))
    window.addEventListener('focus', update)
    document.addEventListener('visibilitychange', update)
    return () => {
      timers.forEach(id => window.clearTimeout(id))
      window.removeEventListener('focus', update)
      document.removeEventListener('visibilitychange', update)
    }
  }, [players])
  return now
}
