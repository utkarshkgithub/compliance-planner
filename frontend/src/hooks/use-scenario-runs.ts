import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChatStatus } from '@/components/kokonutui/ai-chat'
import {
  ApiError,
  createPlan,
  deleteHistory,
  getHistory,
  type HistoryItem,
  listHistory,
  type PlanResponse,
  saveHistory,
} from '@/lib/api'
import { describeError } from '@/lib/format'

/** The scenario on screen: being answered, answered, failed, or opened from history. */
export interface View {
  key: string
  scenario: string
  status: ChatStatus
  /** Set once the answer is saved, or when the view was opened from history. */
  historyId: string | null
  response: PlanResponse | null
  cached: boolean
  error: string | null
  /** The answer arrived but saving it to history failed. */
  notSaved: boolean
}

export type HistoryState = 'loading' | 'ready' | 'unavailable'

const BLANK = { historyId: null, response: null, cached: false, error: null, notSaved: false }

let nextKey = 0

/**
 * Everything the page does with the service: run a scenario, stop it, and list, open and delete
 * saved answers. One request runs at a time; starting anything else cancels it.
 */
export function useScenarioRuns() {
  const [view, setView] = useState<View | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [historyState, setHistoryState] = useState<HistoryState>('loading')
  const running = useRef<{ key: string; controller: AbortController } | null>(null)

  useEffect(() => {
    listHistory().then(
      (items) => {
        setHistory(items)
        setHistoryState('ready')
      },
      () => setHistoryState('unavailable'),
    )
  }, [])

  // A late result must not overwrite a view the person has since left.
  const patch = useCallback(
    (key: string, changes: Partial<View>) =>
      setView((current) => (current?.key === key ? { ...current, ...changes } : current)),
    [],
  )

  const cancel = useCallback(() => {
    running.current?.controller.abort()
    running.current = null
  }, [])

  const run = useCallback(
    async (scenario: string, maxCostUsd: number | null) => {
      cancel()
      const key = `run-${nextKey++}`
      const controller = new AbortController()
      running.current = { key, controller }
      setView({ ...BLANK, key, scenario, status: 'submitted' })

      try {
        const { response, cached } = await createPlan(scenario, maxCostUsd, controller.signal)
        patch(key, { status: 'ready', response, cached })
        try {
          const saved = await saveHistory(scenario, response, cached)
          setHistory((items) => [saved, ...items])
          setHistoryState('ready')
          patch(key, { historyId: saved.id })
        } catch {
          patch(key, { notSaved: true })
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        const message = err instanceof ApiError ? describeError(err) : 'Something went wrong. Try again.'
        patch(key, { status: 'error', error: message })
      } finally {
        if (running.current?.key === key) running.current = null
      }
    },
    [cancel, patch],
  )

  /** Cancels the pending run and returns its scenario, so the caller can put it back in the composer. */
  const stop = useCallback((): string | null => {
    if (!view || running.current?.key !== view.key) return null
    cancel()
    setView(null)
    return view.scenario
  }, [view, cancel])

  const startNew = useCallback(() => {
    cancel()
    setView(null)
  }, [cancel])

  const open = useCallback(
    async (id: string) => {
      if (view?.historyId === id) return
      cancel()
      const key = `saved-${id}`
      const scenario = history.find((entry) => entry.id === id)?.scenario ?? ''
      setView({ ...BLANK, key, scenario, status: 'submitted', historyId: id })
      try {
        const entry = await getHistory(id)
        patch(key, { scenario: entry.scenario, status: 'ready', response: entry.response, cached: entry.cached })
      } catch (err) {
        const message = err instanceof ApiError ? describeError(err) : 'This answer could not be loaded.'
        patch(key, { status: 'error', error: message })
      }
    },
    [view, history, cancel, patch],
  )

  const remove = useCallback(
    async (id: string) => {
      try {
        await deleteHistory(id)
      } catch (err) {
        // Already gone on the server is fine; anything else leaves the row in place.
        if (!(err instanceof ApiError && err.status === 404)) return
      }
      setHistory((items) => items.filter((item) => item.id !== id))
      setView((current) => (current?.historyId === id ? null : current))
    },
    [],
  )

  return { view, history, historyState, run, stop, startNew, open, remove }
}
