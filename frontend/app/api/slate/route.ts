import { gzipSync } from 'node:zlib'
import { DATASET_BASE, DATASET_PATHS, MODEL_REVISION, type RollingLine } from '@/lib/data'
import { reconcileRolling } from '@/lib/consistency'
import { alignedLab } from '@/lib/labValidation'

export const dynamic = 'force-dynamic'

async function read(path: string) {
  const res = await fetch(DATASET_BASE + '/' + path, {cache: 'no-store', signal: AbortSignal.timeout(14000)})
  if (!res.ok) throw Error('Publication unavailable')
  return res.text()
}

// Keep thousands of player rows out of the page HTML and React hydration payload.
// This endpoint accepts no query, line, price or user identifiers.
export async function GET(request: Request) {
  try {
    const [raw, current, rolling] = await Promise.all([
      read('lab/v1/latest.json'), read(DATASET_PATHS.latest), read(DATASET_PATHS.rolling),
    ])
    const lines: RollingLine[] = rolling.trim().split(/\r?\n/).map(s => JSON.parse(s))
    if (reconcileRolling(lines) && alignedLab(JSON.parse(raw), JSON.parse(current), lines, MODEL_REVISION)) {
      const compress = /\bgzip\b/.test(request.headers.get('accept-encoding') ?? '')
      return new Response(compress ? new Uint8Array(gzipSync(raw)) : raw, {headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'public, max-age=60, s-maxage=300, must-revalidate',
        'Vary': 'Accept-Encoding',
        ...(compress ? { 'Content-Encoding': 'gzip' } : {}),
      }})
    }
  } catch {
    // An upstream cache can be between the forecast, scorecard and lab commits.
  }
  return new Response(null, {status: 503, headers: {'Cache-Control': 'no-store', 'Retry-After': '60'}})
}
