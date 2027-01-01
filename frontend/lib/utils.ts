/** Join class names, skipping falsy entries. */
export function cn(...inputs: Array<string | false | null | undefined>): string {
  return inputs.filter(Boolean).join(' ')
}

/** Missing box scores and undefined policy edges always sort after real values. */
export function compareCells(a: unknown, b: unknown, direction: 'asc' | 'desc') {
  if (a == null) return b == null ? 0 : 1
  if (b == null) return -1
  const sign = direction === 'asc' ? 1 : -1
  if (typeof a === 'number' && typeof b === 'number') return sign * (a - b)
  if (typeof a === 'boolean' && typeof b === 'boolean') return sign * (Number(a) - Number(b))
  return sign * String(a).localeCompare(String(b))
}
