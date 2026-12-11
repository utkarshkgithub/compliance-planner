import { parseCostCap } from '@/lib/cost-cap'
import { cn } from '@/lib/utils'

/** The request's `max_cost_usd`. Empty means the service default. */
export function CostCapInput({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const invalid = parseCostCap(value) === 'invalid'
  return (
    <label
      className={cn(
        'flex h-8 items-center gap-2 rounded-lg px-2.5 text-[13px] text-zinc-400 ring-1 transition-shadow duration-150',
        invalid ? 'ring-red-400/50' : 'ring-white/[0.08] focus-within:ring-white/20',
      )}
      title="The most this answer may cost. Leave empty to use the service default."
    >
      Cost cap
      <span className="flex items-center">
        <span className="text-zinc-500">$</span>
        <input
          aria-invalid={invalid}
          aria-label="Cost cap in US dollars"
          className="w-14 bg-transparent pl-0.5 text-zinc-100 tabular-nums outline-hidden placeholder:text-zinc-500"
          inputMode="decimal"
          onChange={(event) => onChange(event.target.value)}
          placeholder="default"
          value={value}
        />
      </span>
    </label>
  )
}
