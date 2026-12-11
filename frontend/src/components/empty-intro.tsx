/** Shown above the composer before the first scenario. */
export function EmptyIntro() {
  return (
    <div className="flex flex-col gap-2 px-1">
      <h1 className="text-balance font-semibold text-[28px] text-zinc-100 leading-9 tracking-[-0.02em]">
        What scenario do you want to check?
      </h1>
      <p className="max-w-2xl text-pretty text-[15px] text-zinc-400 leading-6">
        Describe a business scenario. The answer lists what to do, what is not allowed and what the documents leave
        open, with every rule quoted from its source page.
      </p>
    </div>
  )
}
