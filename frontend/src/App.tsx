import { PanelLeft } from 'lucide-react'
import { useRef, useState } from 'react'
import { CostCapInput } from '@/components/cost-cap-input'
import { EmptyIntro } from '@/components/empty-intro'
import { ExampleList } from '@/components/example-list'
import AIChat, { type ChatMessage } from '@/components/kokonutui/ai-chat'
import { PlanResult } from '@/components/plan-result'
import { Sidebar } from '@/components/sidebar'
import { Button } from '@/components/ui/button'
import { useScenarioRuns, type View } from '@/hooks/use-scenario-runs'
import { parseCostCap } from '@/lib/cost-cap'
import { toMarkdown } from '@/lib/format'

// The service's own limits on `scenario` (PlanRequest).
const MIN_SCENARIO = 10
const MAX_SCENARIO = 4000

const isWide = () => window.matchMedia('(min-width: 768px)').matches

function toMessages(view: View | null): ChatMessage[] {
  if (!view) return []
  const messages: ChatMessage[] = [{ id: `${view.key}-scenario`, role: 'user', text: view.scenario }]
  if (view.response) messages.push({ id: `${view.key}-answer`, role: 'assistant', text: '' })
  return messages
}

export default function App() {
  const { view, history, historyState, run, stop, startNew, open, remove } = useScenarioRuns()
  const [draft, setDraft] = useState('')
  const [costCap, setCostCap] = useState('')
  const [sidebarOpen, setSidebarOpen] = useState(isWide)
  const input = useRef<HTMLTextAreaElement>(null)

  const send = (scenario: string) => {
    const cap = parseCostCap(costCap)
    if (cap === 'invalid') return
    setDraft('')
    run(scenario, cap)
  }

  // On a narrow screen the sidebar covers the page, so picking something closes it.
  const closeOnNarrow = () => {
    if (!isWide()) setSidebarOpen(false)
  }

  return (
    <div className="flex h-full gap-3 p-3">
      {sidebarOpen ? (
        <>
          <button
            aria-label="Close sidebar"
            className="fixed inset-0 z-10 bg-black/50 md:hidden"
            onClick={() => setSidebarOpen(false)}
            type="button"
          />
          <Sidebar
            activeId={view?.historyId ?? null}
            className="max-md:fixed max-md:inset-y-3 max-md:left-3 max-md:z-20 max-md:h-auto max-md:shadow-[0_24px_48px_-12px_rgb(0_0_0/0.8)]"
            history={history}
            historyState={historyState}
            onDelete={remove}
            onNew={() => {
              startNew()
              setDraft('')
              closeOnNarrow()
            }}
            onSelect={(id) => {
              open(id)
              closeOnNarrow()
            }}
          />
        </>
      ) : null}

      <main className="relative flex min-w-0 flex-1 flex-col rounded-2xl border border-white/[0.07] bg-card">
        <header className="flex h-14 shrink-0 items-center gap-3 px-4">
          <Button
            aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            aria-pressed={sidebarOpen}
            className="text-zinc-400"
            onClick={() => setSidebarOpen((value) => !value)}
            size="icon"
            variant="ghost"
          >
            <PanelLeft />
          </Button>
          <p className="truncate text-[13px] text-zinc-500">SEBI and NSE algorithmic-trading rules · 16 documents</p>
        </header>

        <div className="min-h-0 flex-1">
          <AIChat
            composerTools={<CostCapInput onChange={setCostCap} value={costCap} />}
            copyText={() => (view?.response ? toMarkdown(view.scenario, view.response) : '')}
            draft={draft}
            emptyFooter={
              <ExampleList
                onPick={(scenario) => {
                  setDraft(scenario)
                  input.current?.focus()
                }}
              />
            }
            emptyState={<EmptyIntro />}
            errorMessage={view?.error ?? undefined}
            inputRef={input}
            maxLength={MAX_SCENARIO}
            messages={toMessages(view)}
            minLength={MIN_SCENARIO}
            onDraftChange={setDraft}
            // A failed run can be retried; a saved answer that failed to load cannot be re-run from here.
            onRetry={view && view.historyId === null ? () => send(view.scenario) : undefined}
            onSend={send}
            onStop={() => {
              const scenario = stop()
              if (scenario !== null) setDraft(scenario)
            }}
            pendingLabel={view?.historyId ? 'Loading' : 'Checking the documents'}
            placeholder={view ? 'Check another scenario' : 'Describe the scenario to check'}
            renderReply={() =>
              view?.response ? (
                <div className="flex flex-col gap-4">
                  <PlanResult cached={view.cached} response={view.response} />
                  {view.notSaved ? (
                    <p className="text-[13px] text-amber-300/90">This answer could not be saved to history.</p>
                  ) : null}
                </div>
              ) : null
            }
            status={view?.status ?? 'ready'}
          />
        </div>
      </main>
    </div>
  )
}
