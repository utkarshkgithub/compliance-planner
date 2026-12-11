export interface Citation {
  document: string
  page: number
  quote: string
}

export interface PlanStep {
  step: string
  why: string
  citations: Citation[]
}

export interface NotAllowed {
  what: string
  alternative: string
  citations: Citation[]
}

export interface OpenQuestion {
  question: string
  why_unclear: string
}

export interface Usage {
  cost_usd: number
  input_tokens: number
  output_tokens: number
  latency_ms: number
  models: { step: string; model: string }[]
}

export interface PlanResponse {
  plan: PlanStep[]
  not_allowed: NotAllowed[]
  open_questions: OpenQuestion[]
  usage: Usage
}

export interface HistoryItem {
  id: string
  scenario: string
  created_at: string
}

export interface HistoryEntry extends HistoryItem {
  response: PlanResponse
  cached: boolean
}

/** An error the service reported, in its `{error: {type, message}}` shape. */
export class ApiError extends Error {
  readonly status: number
  readonly kind: string

  constructor(status: number, kind: string, message: string) {
    super(message)
    this.status = status
    this.kind = kind
  }
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let res: Response
  try {
    res = await fetch(path, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new ApiError(0, 'unreachable', 'The service could not be reached.')
  }
  if (res.ok) return res
  let kind = 'http_error'
  let message = `Request failed with status ${res.status}.`
  try {
    const body = await res.json()
    if (body?.error?.message) {
      kind = body.error.type ?? kind
      message = body.error.message
    }
  } catch {
    // not JSON: keep the generic message
  }
  throw new ApiError(res.status, kind, message)
}

const JSON_HEADERS = { 'Content-Type': 'application/json' }

export async function createPlan(
  scenario: string,
  maxCostUsd: number | null,
  signal: AbortSignal,
): Promise<{ response: PlanResponse; cached: boolean }> {
  const res = await request('/v1/plan', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(maxCostUsd === null ? { scenario } : { scenario, max_cost_usd: maxCostUsd }),
    signal,
  })
  return { response: await res.json(), cached: res.headers.get('X-Cache') === 'hit' }
}

export async function listHistory(): Promise<HistoryItem[]> {
  return (await request('/v1/history')).json()
}

export async function getHistory(id: string): Promise<HistoryEntry> {
  return (await request(`/v1/history/${encodeURIComponent(id)}`)).json()
}

export async function saveHistory(scenario: string, response: PlanResponse, cached: boolean): Promise<HistoryItem> {
  const res = await request('/v1/history', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ scenario, response, cached }),
  })
  return res.json()
}

export async function deleteHistory(id: string): Promise<void> {
  await request(`/v1/history/${encodeURIComponent(id)}`, { method: 'DELETE' })
}
