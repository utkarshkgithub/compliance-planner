import { Ban, ChevronRight, CircleHelp, ListChecks, type LucideIcon } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import type { Citation, PlanResponse } from '@/lib/api'
import { describeDocument, formatCost, formatLatency, formatTokens } from '@/lib/format'
import { cn } from '@/lib/utils'

export function PlanResult({ response, cached }: { response: PlanResponse; cached: boolean }) {
  const { plan, not_allowed: notAllowed, open_questions: openQuestions } = response
  return (
    <div className="flex flex-col gap-8">
      <Section count={plan.length} empty="No plan steps were returned." icon={ListChecks} title="Plan" tone="text-emerald-400">
        {plan.map((item, i) => (
          <Item index={i + 1} key={i} title={item.step}>
            <Detail label="Why">{item.why}</Detail>
            <Citations citations={item.citations} />
          </Item>
        ))}
      </Section>

      <Section
        count={notAllowed.length}
        empty="Nothing in this scenario was flagged as not allowed."
        icon={Ban}
        title="Not allowed"
        tone="text-red-400"
      >
        {notAllowed.map((item, i) => (
          <Item index={i + 1} key={i} title={item.what}>
            <Detail label="Allowed alternative">{item.alternative}</Detail>
            <Citations citations={item.citations} />
          </Item>
        ))}
      </Section>

      <Section
        count={openQuestions.length}
        empty="No open questions."
        icon={CircleHelp}
        title="Open questions"
        tone="text-amber-400"
      >
        {openQuestions.map((item, i) => (
          <Item index={i + 1} key={i} title={item.question}>
            <Detail label="Why unclear">{item.why_unclear}</Detail>
          </Item>
        ))}
      </Section>

      <UsageRow cached={cached} usage={response.usage} />
    </div>
  )
}

function Section({
  title,
  icon: Icon,
  tone,
  count,
  empty,
  children,
}: {
  title: string
  icon: LucideIcon
  tone: string
  count: number
  empty: string
  children: ReactNode
}) {
  return (
    <section className="flex flex-col gap-3">
      <h2 className="flex items-center gap-2 font-medium text-[13px] text-zinc-300">
        <Icon aria-hidden="true" className={cn('size-4', tone)} />
        {title}
        <span className="text-zinc-500 tabular-nums">{count}</span>
      </h2>
      {count === 0 ? (
        <p className="rounded-xl border border-white/[0.07] border-dashed px-4 py-3 text-[14px] text-zinc-500">{empty}</p>
      ) : (
        <ol className="flex flex-col divide-y divide-white/[0.07] rounded-xl border border-white/[0.07] bg-white/[0.025]">{children}</ol>
      )}
    </section>
  )
}

function Item({ index, title, children }: { index: number; title: string; children: ReactNode }) {
  return (
    <li className="flex gap-3 px-4 py-4">
      <span className="w-5 shrink-0 pt-px text-[13px] text-zinc-500 leading-6 tabular-nums">{index}.</span>
      <div className="flex min-w-0 flex-1 flex-col gap-2">
        <p className="text-pretty text-[15px] text-zinc-100 leading-6">{title}</p>
        {children}
      </div>
    </li>
  )
}

function Detail({ label, children }: { label: string; children: ReactNode }) {
  return (
    <p className="text-pretty text-[14px] text-zinc-400 leading-6">
      <span className="text-zinc-500">{label}: </span>
      {children}
    </p>
  )
}

function Citations({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null
  return (
    <ul className="mt-1 flex flex-col gap-1.5">
      {citations.map((citation, i) => (
        <CitationRow citation={citation} key={i} />
      ))}
    </ul>
  )
}

function CitationRow({ citation }: { citation: Citation }) {
  const [open, setOpen] = useState(false)
  const doc = describeDocument(citation.document)
  return (
    <li className="rounded-lg bg-white/[0.035] ring-1 ring-white/[0.06]">
      <button
        aria-expanded={open}
        className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] outline-hidden transition-colors duration-150 hover:bg-white/[0.04] focus-visible:ring-2 focus-visible:ring-white/30"
        onClick={() => setOpen((value) => !value)}
        title={citation.document}
        type="button"
      >
        <ChevronRight
          aria-hidden="true"
          className={cn('size-3.5 shrink-0 text-zinc-500 transition-transform duration-150', open && 'rotate-90')}
        />
        {doc.issuer ? (
          <span className="shrink-0 rounded bg-white/[0.08] px-1.5 py-px font-medium text-[11px] text-zinc-300 tracking-wide">
            {doc.issuer}
          </span>
        ) : null}
        <span className="min-w-0 flex-1 truncate text-zinc-300">{doc.title}</span>
        {doc.date ? <span className="hidden shrink-0 text-zinc-500 tabular-nums sm:inline">{doc.date}</span> : null}
        <span className="shrink-0 text-zinc-400 tabular-nums">p. {citation.page}</span>
      </button>
      {open ? (
        <blockquote className="mx-2.5 mb-2.5 border-white/15 border-l-2 pl-3 text-[13.5px] text-zinc-300 leading-6">
          {citation.quote}
        </blockquote>
      ) : null}
    </li>
  )
}

function UsageRow({ usage, cached }: { usage: PlanResponse['usage']; cached: boolean }) {
  const models = [...new Set(usage.models.map((use) => use.model))]
  return (
    <dl className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-white/[0.07] border-t pt-4 text-[12.5px] text-zinc-500">
      {cached ? <span className="rounded bg-white/[0.07] px-1.5 py-px text-zinc-300">Served from cache</span> : null}
      <Stat label="Time">{formatLatency(usage.latency_ms)}</Stat>
      <Stat label="Tokens">
        {formatTokens(usage.input_tokens)} in / {formatTokens(usage.output_tokens)} out
      </Stat>
      <Stat label="Cost">{formatCost(usage.cost_usd)}</Stat>
      {models.length > 0 ? (
        <Stat label={models.length === 1 ? 'Model' : 'Models'}>
          <span title={usage.models.map((use) => `${use.step}: ${use.model}`).join('\n')}>{models.join(', ')}</span>
        </Stat>
      ) : null}
    </dl>
  )
}

function Stat({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <dt>{label}</dt>
      <dd className="text-zinc-300 tabular-nums">{children}</dd>
    </div>
  )
}
