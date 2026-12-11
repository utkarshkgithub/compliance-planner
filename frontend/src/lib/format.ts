import type { ApiError, HistoryItem, PlanResponse } from '@/lib/api'

/** "03_NSE_2025-05-05_Implementation-Standards.pdf" -> issuer, date and a readable title. */
export function describeDocument(filename: string): { issuer: string | null; title: string; date: string | null } {
  const stem = filename.replace(/\.[a-z0-9]+$/i, '').replace(/^\d+_/, '')
  const parts = stem.split('_')
  const issuer = parts.length > 1 && /^[A-Z]{2,6}$/.test(parts[0]) ? parts.shift()! : null
  const dateIndex = parts.findIndex((part) => /^\d{4}-\d{2}(-\d{2})?$/.test(part))
  const date = dateIndex >= 0 ? parts.splice(dateIndex, 1)[0] : null
  return { issuer, date, title: parts.join(' ').replace(/-/g, ' ') }
}

export function formatLatency(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`
}

export function formatCost(usd: number): string {
  if (usd === 0) return '$0'
  return usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(3)}`
}

export function formatTokens(count: number): string {
  return count < 1000 ? String(count) : `${(count / 1000).toFixed(1)}k`
}

const DAY_MS = 86_400_000

/** History in the sidebar's date buckets; `items` arrive newest first and stay in that order. */
export function groupByDate(items: HistoryItem[], now = new Date()): { label: string; items: HistoryItem[] }[] {
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const labels = ['Today', 'Yesterday', 'Previous 7 days', 'Older']
  const buckets: HistoryItem[][] = [[], [], [], []]
  for (const item of items) {
    const at = new Date(item.created_at).getTime()
    if (at >= startOfToday) buckets[0].push(item)
    else if (at >= startOfToday - DAY_MS) buckets[1].push(item)
    else if (at >= startOfToday - 7 * DAY_MS) buckets[2].push(item)
    else buckets[3].push(item)
  }
  return labels.map((label, i) => ({ label, items: buckets[i] })).filter((group) => group.items.length > 0)
}

/** What the person should read when a request fails: the service's own message, made plain. */
export function describeError(err: ApiError): string {
  switch (err.kind) {
    case 'unreachable':
      return 'The service could not be reached. Check that the API is running, then try again.'
    case 'rate_limited':
      return 'Every model is at its rate limit right now. Try again in a minute.'
    case 'budget_exceeded':
      return `The cost cap was too low for this request. ${err.message}`
    case 'upstream_timeout':
      return 'The model took too long to answer. Try again.'
    case 'invalid_request':
      return 'The scenario must be between 10 and 4,000 characters.'
    default:
      return err.message
  }
}

/** The answer as plain Markdown, for the Copy button. */
export function toMarkdown(scenario: string, response: PlanResponse): string {
  const cite = (citations: { document: string; page: number; quote: string }[]) =>
    citations.map((c) => `   - ${c.document}, p. ${c.page}: "${c.quote}"`).join('\n')
  const lines: string[] = [`# Scenario`, scenario, '']
  lines.push('## Plan')
  if (response.plan.length === 0) lines.push('None.')
  response.plan.forEach((item, i) => {
    lines.push(`${i + 1}. ${item.step}`, `   Why: ${item.why}`)
    if (item.citations.length) lines.push(cite(item.citations))
  })
  lines.push('', '## Not allowed')
  if (response.not_allowed.length === 0) lines.push('None.')
  response.not_allowed.forEach((item, i) => {
    lines.push(`${i + 1}. ${item.what}`, `   Allowed alternative: ${item.alternative}`)
    if (item.citations.length) lines.push(cite(item.citations))
  })
  lines.push('', '## Open questions')
  if (response.open_questions.length === 0) lines.push('None.')
  response.open_questions.forEach((item, i) => {
    lines.push(`${i + 1}. ${item.question}`, `   Why unclear: ${item.why_unclear}`)
  })
  return lines.join('\n')
}
