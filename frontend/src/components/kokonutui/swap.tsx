import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

const face =
  "absolute inset-0 flex items-center justify-center transition-[opacity,filter] duration-200 ease-[cubic-bezier(0.23,1,0.32,1)]";

/** Two icons in one slot that crossfade, so the button reads as one control. */
export function Swap({
  on,
  off,
  active,
}: {
  on: ReactNode;
  off: ReactNode;
  active: boolean;
}) {
  return (
    <>
      <span
        aria-hidden="true"
        className={cn(face, active ? "opacity-0 blur-[2px]" : "opacity-100")}
      >
        {off}
      </span>
      <span
        aria-hidden="true"
        className={cn(face, active ? "opacity-100" : "opacity-0 blur-[2px]")}
      >
        {on}
      </span>
    </>
  );
}
