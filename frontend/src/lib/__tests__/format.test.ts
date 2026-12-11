import { describe, expect, it } from 'vitest'
import { ApiError, type PlanResponse } from '@/lib/api'
import { parseCostCap } from '@/lib/cost-cap'
import {
  describeDocument,
  describeError,
  formatCost,
  formatLatency,
  formatTokens,
  groupByDate,
  toMarkdown,
} from '@/lib/format'

describe('describeDocument', () => {
  it('splits number, issuer, date and title', () => {
    expect(describeDocument('03_NSE_2025-05-05_Implementation-Standards.pdf')).toEqual({
      issuer: 'NSE',
      date: '2025-05-05',
      title: 'Implementation Standards',
    })
  })

  it('handles a date in the middle and a month-only date', () => {
    expect(describeDocument('05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf')).toEqual({
      issuer: 'NSE',
      date: '2025-07-22',
      title: 'Annexure I Operational Modalities',
    })
    expect(describeDocument('16_SEBI_2026-06_Trading-Software-and-2FA.pdf').date).toBe('2026-06')
  })

  it('keeps a name with no date or issuer readable', () => {
    expect(describeDocument('13_SEBI_RA-Regulations_as-of-2025-11-25.pdf')).toEqual({
      issuer: 'SEBI',
      date: null,
      title: 'RA Regulations as of 2025 11 25',
    })
    expect(describeDocument('notes.docx')).toEqual({ issuer: null, date: null, title: 'notes' })
  })
})

describe('number formatting', () => {
  it('formats latency, cost and tokens', () => {
    expect(formatLatency(840)).toBe('840 ms')
    expect(formatLatency(20140)).toBe('20.1 s')
    expect(formatCost(0)).toBe('$0')
    expect(formatCost(0.0041)).toBe('$0.0041')
    expect(formatCost(0.0126)).toBe('$0.013')
    expect(formatTokens(904)).toBe('904')
    expect(formatTokens(6812)).toBe('6.8k')
  })
})

describe('groupByDate', () => {
  const now = new Date(2026, 11, 11, 15, 0)
  const at = (daysAgo: number, id: string) => ({
    id,
    scenario: id,
    created_at: new Date(2026, 11, 11 - daysAgo, 9, 0).toISOString(),
  })

  it('buckets by local day and drops empty buckets', () => {
    const groups = groupByDate([at(0, 'a'), at(1, 'b'), at(5, 'c'), at(30, 'd')], now)
    expect(groups.map((g) => [g.label, g.items.map((i) => i.id)])).toEqual([
      ['Today', ['a']],
      ['Yesterday', ['b']],
      ['Previous 7 days', ['c']],
      ['Older', ['d']],
    ])
    expect(groupByDate([at(1, 'b')], now).map((g) => g.label)).toEqual(['Yesterday'])
  })
})

describe('describeError', () => {
  it('gives plain wording for known kinds and passes other messages through', () => {
    expect(describeError(new ApiError(429, 'rate_limited', 'x'))).toMatch(/rate limit/)
    expect(describeError(new ApiError(402, 'budget_exceeded', 'cap $0.01 reached'))).toMatch(/cap \$0\.01 reached/)
    expect(describeError(new ApiError(502, 'upstream_error', 'provider said no'))).toBe('provider said no')
  })
})

describe('toMarkdown', () => {
  it('writes all three sections, with citations and "None." for empty ones', () => {
    const response: PlanResponse = {
      plan: [{ step: 'Do X', why: 'Because', citations: [{ document: 'a.pdf', page: 3, quote: 'q' }] }],
      not_allowed: [],
      open_questions: [{ question: 'Is Y allowed?', why_unclear: 'Not stated' }],
      usage: { cost_usd: 0, input_tokens: 0, output_tokens: 0, latency_ms: 0, models: [] },
    }
    const text = toMarkdown('My scenario', response)
    expect(text).toContain('1. Do X\n   Why: Because\n   - a.pdf, p. 3: "q"')
    expect(text).toContain('## Not allowed\nNone.')
    expect(text).toContain('1. Is Y allowed?\n   Why unclear: Not stated')
  })
})

describe('parseCostCap', () => {
  it('reads empty as the default, numbers as numbers, and rejects the rest', () => {
    expect(parseCostCap('  ')).toBeNull()
    expect(parseCostCap('0.05')).toBe(0.05)
    expect(parseCostCap('0')).toBe(0)
    expect(parseCostCap('-1')).toBe('invalid')
    expect(parseCostCap('abc')).toBe('invalid')
    expect(parseCostCap('Infinity')).toBe('invalid')
  })
})
