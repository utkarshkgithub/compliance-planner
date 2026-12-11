/** The cost-cap field's text as a request value: null when empty (service default), 'invalid' when unusable. */
export function parseCostCap(text: string): number | null | 'invalid' {
  const trimmed = text.trim()
  if (trimmed === '') return null
  const value = Number(trimmed)
  return Number.isFinite(value) && value >= 0 ? value : 'invalid'
}
