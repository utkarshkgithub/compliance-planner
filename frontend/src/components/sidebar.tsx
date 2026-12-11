import { Search, SquarePen, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import type { HistoryState } from '@/hooks/use-scenario-runs'
import type { HistoryItem } from '@/lib/api'
import { groupByDate } from '@/lib/format'
import { cn } from '@/lib/utils'

export function Sidebar({
  history,
  historyState,
  activeId,
  onNew,
  onSelect,
  onDelete,
  className,
}: {
  history: HistoryItem[]
  historyState: HistoryState
  activeId: string | null
  onNew: () => void
  onSelect: (id: string) => void
  onDelete: (id: string) => void
  className?: string
}) {
  const [query, setQuery] = useState('')
  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return groupByDate(needle ? history.filter((item) => item.scenario.toLowerCase().includes(needle)) : history)
  }, [history, query])

  return (
    <aside className={cn('flex h-full w-72 shrink-0 flex-col rounded-2xl border border-white/[0.07] bg-card', className)}>
      <div className="flex flex-col gap-3 p-4">
        <div className="flex h-8 items-center gap-2.5">
          <span className="flex size-6 items-center justify-center rounded-md bg-zinc-100">
            <svg aria-hidden="true" className="size-3.5" fill="none" viewBox="0 0 16 16">
              <path d="M3.5 8.5l3 3 6-7" stroke="#18181b" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" />
            </svg>
          </span>
          <span className="font-semibold text-[15px] text-zinc-100 tracking-[-0.01em]">Compliance Planner</span>
        </div>

        <Button className="justify-start gap-2 px-3" onClick={onNew} size="lg" variant="outline">
          <SquarePen aria-hidden="true" className="text-zinc-400" />
          New scenario
        </Button>

        <label className="flex h-9 items-center gap-2 rounded-lg bg-black/20 px-3 ring-1 ring-white/[0.06] transition-shadow duration-150 focus-within:ring-white/20">
          <Search aria-hidden="true" className="size-4 shrink-0 text-zinc-500" />
          <input
            aria-label="Search history"
            className="min-w-0 flex-1 bg-transparent text-[13.5px] text-zinc-100 outline-hidden placeholder:text-zinc-500"
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search history"
            type="search"
            value={query}
          />
        </label>
      </div>

      <nav aria-label="History" className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {historyState === 'loading' ? <Note>Loading history…</Note> : null}
        {historyState === 'unavailable' ? <Note>History could not be loaded.</Note> : null}
        {historyState === 'ready' && history.length === 0 ? (
          <Note>Scenarios you run are saved here.</Note>
        ) : null}
        {historyState === 'ready' && history.length > 0 && groups.length === 0 ? (
          <Note>No scenario matches “{query.trim()}”.</Note>
        ) : null}

        {groups.map((group) => (
          <div className="mb-3" key={group.label}>
            <h3 className="px-2 pt-2 pb-1.5 font-medium text-[12px] text-zinc-500">{group.label}</h3>
            <ul className="flex flex-col gap-px">
              {group.items.map((item) => (
                <li className="group/row relative" key={item.id}>
                  <button
                    aria-current={item.id === activeId ? 'true' : undefined}
                    className={cn(
                      'block h-8 w-full truncate rounded-lg pr-8 pl-2 text-left text-[13.5px] outline-hidden transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-white/30',
                      item.id === activeId
                        ? 'bg-white/[0.08] text-zinc-100'
                        : 'text-zinc-400 hover:bg-white/[0.05] hover:text-zinc-100',
                    )}
                    onClick={() => onSelect(item.id)}
                    title={item.scenario}
                    type="button"
                  >
                    {item.scenario}
                  </button>
                  <Button
                    aria-label="Delete from history"
                    className="absolute top-1 right-1 text-zinc-500 opacity-0 hover:text-red-300 focus-visible:opacity-100 group-hover/row:opacity-100"
                    onClick={() => onDelete(item.id)}
                    size="icon-xs"
                    variant="ghost"
                  >
                    <Trash2 />
                  </Button>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>

    </aside>
  )
}

function Note({ children }: { children: React.ReactNode }) {
  return <p className="px-2 py-2 text-[13px] text-zinc-500 leading-5">{children}</p>
}
