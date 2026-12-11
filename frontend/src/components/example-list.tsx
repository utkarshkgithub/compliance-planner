/** Taken from the evaluation set, so each one is a question the documents can answer. */
const EXAMPLES = [
  'A fintech app with no SEBI registration wants to place orders for its users through a broker’s API using one shared API key. Is this possible, and if not, what is the nearest compliant setup?',
  'A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?',
  'A research analyst wants to use AI tools to generate research recommendations for its clients. What are its obligations?',
]

export function ExampleList({ onPick }: { onPick: (scenario: string) => void }) {
  return (
    <div className="flex flex-col gap-2">
      <p className="px-1 font-medium text-[12px] text-zinc-500">Examples</p>
      <ul className="flex flex-col gap-1.5">
        {EXAMPLES.map((example) => (
          <li key={example}>
            <button
              className="w-full rounded-xl px-3 py-2.5 text-left text-[14px] text-zinc-400 leading-6 outline-hidden ring-1 ring-white/[0.07] transition-colors duration-150 hover:bg-white/[0.04] hover:text-zinc-100 focus-visible:ring-2 focus-visible:ring-white/30"
              onClick={() => onPick(example)}
              type="button"
            >
              {example}
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
