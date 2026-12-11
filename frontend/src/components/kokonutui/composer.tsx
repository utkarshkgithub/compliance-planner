import { ArrowUp } from "lucide-react";
import {
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
} from "react";
import { Swap } from "@/components/kokonutui/swap";
import { cn } from "@/lib/utils";

/** The message box: grows with its text, a tools row underneath, Send that turns into Stop. */
export function Composer({
  value,
  onChange,
  placeholder,
  responding,
  large,
  tools,
  minLength,
  maxLength,
  inputRef,
  onSend,
  onStop,
}: {
  inputRef?: RefObject<HTMLTextAreaElement | null>;
  value: string;
  onChange: (text: string) => void;
  placeholder: string;
  responding: boolean;
  large: boolean;
  tools?: ReactNode;
  minLength: number;
  maxLength?: number;
  onSend: (text: string) => void;
  onStop: () => void;
}) {
  const ownRef = useRef<HTMLTextAreaElement>(null);
  const ref = inputRef ?? ownRef;
  const length = value.trim().length;
  const tooLong = maxLength !== undefined && length > maxLength;
  const canSend = length >= minLength && !tooLong && !responding;
  const minHeight = large ? 72 : 24;

  // Grow with the text, up to about nine lines, then scroll.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) {
      return;
    }
    el.style.height = "0px";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, minHeight), 216)}px`;
  }, [value, minHeight, ref]);

  useEffect(() => {
    if (large) {
      ref.current?.focus();
    }
  }, [large, ref]);

  const submit = () => {
    if (canSend) {
      onSend(value.trim());
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      submit();
    }
  };

  let hint = "";
  if (tooLong) {
    hint = `${length.toLocaleString()} / ${maxLength?.toLocaleString()} characters`;
  } else if (length > 0 && length < minLength) {
    hint = `At least ${minLength} characters`;
  }

  return (
    <div
      className={cn(
        "flex flex-col gap-3 rounded-2xl bg-popover px-4 pt-3.5 pb-3 ring-1 ring-white/[0.08]",
        "shadow-[inset_0_1px_0_rgb(255_255_255/0.04),0_16px_40px_-20px_rgb(0_0_0/0.7)]",
        "transition-shadow duration-150 has-[textarea:focus-visible]:ring-white/20"
      )}
    >
      <textarea
        aria-label="Scenario"
        className="w-full resize-none bg-transparent text-[15px] text-zinc-100 leading-6 caret-zinc-100 outline-hidden placeholder:text-zinc-500"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder={placeholder}
        ref={ref}
        rows={1}
        value={value}
      />
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">{tools}</div>
        <div className="flex shrink-0 items-center gap-3">
          <span
            className={cn(
              "text-[12px] tabular-nums",
              tooLong ? "text-red-300" : "text-zinc-500"
            )}
          >
            {hint}
          </span>
          <button
            aria-label={responding ? "Stop" : "Send"}
            className={cn(
              "relative size-8 shrink-0 rounded-full outline-hidden",
              "focus-visible:ring-2 focus-visible:ring-white/50",
              "transition-[background-color,color] duration-150 ease-[cubic-bezier(0.23,1,0.32,1)]",
              responding || canSend
                ? "bg-zinc-100 text-zinc-900 hover:bg-white active:bg-zinc-300"
                : "bg-white/[0.08] text-white/30"
            )}
            disabled={!(responding || canSend)}
            onClick={responding ? onStop : submit}
            type="button"
          >
            <Swap
              active={responding}
              off={<ArrowUp className="size-4" strokeWidth={2.25} />}
              on={<span className="size-2.5 rounded-[2px] bg-current" />}
            />
          </button>
        </div>
      </div>
    </div>
  );
}
