/**
 * AI Chat, from Kokonut UI (https://kokonutui.com, MIT), installed with
 * `npx shadcn@latest add https://kokonutui.com/r/ai-chat.json` and adapted here:
 *
 * - the built-in demo conversation is removed; `messages` is required
 * - `renderReply` lets a reply be structured content instead of plain text
 * - the composer is controlled (`draft`), taller, has a tools row, and lives in composer.tsx
 * - `emptyState` / `emptyFooter` centre the composer before the first message
 * - colours are neutral grey; the rating buttons are removed (nothing stores them)
 */

import { ArrowDown, Check, Copy, RotateCcw } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import {
  type ReactNode,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { Composer } from "@/components/kokonutui/composer";
import { Swap } from "@/components/kokonutui/swap";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface ChatMessage {
  /** Stable across renders. */
  id: string;
  role: "user" | "assistant";
  /** The message's text. Used as the reply body unless `renderReply` returns content. */
  text: string;
}

export type ChatStatus = "ready" | "submitted" | "streaming" | "error";

export interface AIChatProps {
  /** The conversation, oldest first. */
  messages: ChatMessage[];
  /** Where the latest reply is. Defaults to "ready". */
  status?: ChatStatus;
  /** The composer's text, owned by the caller. */
  draft: string;
  onDraftChange: (text: string) => void;
  /** Called with the trimmed text when the person sends a message. */
  onSend: (text: string) => void;
  /** Called when Stop is pressed while a reply is pending. */
  onStop?: () => void;
  /** Called when Retry is pressed after an error. */
  onRetry?: () => void;
  /** Structured body for a reply; return null to fall back to its text. */
  renderReply?: (message: ChatMessage) => ReactNode;
  /** What Copy puts on the clipboard for a reply. Defaults to its text. */
  copyText?: (message: ChatMessage) => string;
  /** Shown above the composer while there are no messages. */
  emptyState?: ReactNode;
  /** Shown under the composer while there are no messages. */
  emptyFooter?: ReactNode;
  /** Controls in the composer's bottom row, left of Send. */
  composerTools?: ReactNode;
  /** Shown instead of "Something went wrong." when status is "error". */
  errorMessage?: string;
  /** The word beside the spinner while waiting. */
  pendingLabel?: string;
  /** The composer's textarea, e.g. to focus it after filling the draft. */
  inputRef?: RefObject<HTMLTextAreaElement | null>;
  /** Sending is blocked below this many characters. */
  minLength?: number;
  maxLength?: number;
  placeholder?: string;
  className?: string;
}

const EASE_OUT = [0.23, 1, 0.32, 1] as const;
const AT_BOTTOM = 8;
const PAD = 24;
const WORDS = /(\s+)/;

/** A message's turns: each starts with a person's message. */
function toTurns(messages: ChatMessage[]) {
  const turns: ChatMessage[][] = [];
  for (const message of messages) {
    const last = turns.at(-1);
    if (message.role === "user" || !last) {
      turns.push([message]);
    } else {
      last.push(message);
    }
  }
  return turns;
}

/**
 * Whether the bottom of the thread is in view, kept up to date as the
 * person scrolls and as the reply grows under them.
 */
function useAtBottom(
  viewport: RefObject<HTMLDivElement | null>,
  content: RefObject<HTMLDivElement | null>,
  active: boolean
) {
  const [atBottom, setAtBottom] = useState(true);
  const check = useCallback(() => {
    const el = viewport.current;
    if (el) {
      setAtBottom(
        el.scrollHeight - el.scrollTop - el.clientHeight <= AT_BOTTOM
      );
    }
  }, [viewport]);

  useEffect(() => {
    const el = content.current;
    if (!(active && el)) {
      return;
    }
    const observer = new ResizeObserver(check);
    observer.observe(el);
    return () => observer.disconnect();
  }, [content, check, active]);

  return { atBottom, check };
}

/** An element's height, kept current, so the newest turn can fill the space left. */
function useHeight(target: RefObject<HTMLDivElement | null>, active: boolean) {
  const [height, setHeight] = useState(0);
  useEffect(() => {
    const el = target.current;
    if (!(active && el)) {
      return;
    }
    const observer = new ResizeObserver(() => setHeight(el.offsetHeight));
    observer.observe(el);
    return () => observer.disconnect();
  }, [target, active]);
  return height;
}

const smooth = (): ScrollBehavior =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? "auto"
    : "smooth";

export default function AIChat({
  messages,
  status = "ready",
  draft,
  onDraftChange,
  onSend,
  onStop,
  onRetry,
  renderReply,
  copyText,
  emptyState,
  emptyFooter,
  composerTools,
  errorMessage = "Something went wrong.",
  pendingLabel = "Thinking",
  inputRef,
  minLength = 1,
  maxLength,
  placeholder = "Ask anything",
  className,
}: AIChatProps) {
  const responding = status === "submitted" || status === "streaming";
  const empty = messages.length === 0;

  const viewport = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const lastTurn = useRef<HTMLDivElement>(null);
  const { atBottom, check } = useAtBottom(viewport, content, !empty);
  const dock = useRef<HTMLDivElement>(null);
  const viewportHeight = useHeight(viewport, !empty);
  const dockHeight = useHeight(dock, !empty);

  // The newest turn is given the viewport's height and scrolled to the top,
  // so the reply arrives into space that is already there and nothing under
  // the person's eyes moves.
  const turns = toTurns(messages);
  const lastUser = turns.at(-1)?.[0];
  const [pinned, setPinned] = useState<string | null>(null);
  const [seen, setSeen] = useState<string | undefined>(undefined);
  if (lastUser && lastUser.id !== seen) {
    setSeen(lastUser.id);
    if (lastUser.role === "user") {
      setPinned(lastUser.id);
    }
  }

  useLayoutEffect(() => {
    const el = viewport.current;
    const turn = lastTurn.current;
    if (!(pinned && el && turn)) {
      return;
    }
    el.scrollTo({ top: turn.offsetTop - PAD, behavior: smooth() });
  }, [pinned]);

  const toBottom = () => {
    const el = viewport.current;
    el?.scrollTo({ top: el.scrollHeight, behavior: smooth() });
  };

  const lastReply = messages.at(-1);
  const streamingId =
    status === "streaming" && lastReply?.role === "assistant"
      ? lastReply.id
      : null;
  const waiting = status === "submitted" && lastReply?.role === "user";

  const composer = (
    <Composer
      inputRef={inputRef}
      large={empty}
      maxLength={maxLength}
      minLength={minLength}
      onChange={onDraftChange}
      onSend={onSend}
      onStop={() => onStop?.()}
      placeholder={placeholder}
      responding={responding}
      tools={composerTools}
      value={draft}
    />
  );

  return (
    <MotionConfig reducedMotion="user">
      <div
        className={cn(
          "relative flex h-full w-full flex-col overflow-hidden",
          className
        )}
        data-state={status}
      >
        {empty ? (
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
            <div className="mx-auto my-auto flex w-full max-w-3xl flex-col gap-8 px-6 py-10">
              {emptyState}
              {composer}
              {emptyFooter}
            </div>
          </div>
        ) : (
          // One scroller holds the thread and the composer, which sticks to its
          // bottom edge: the wheel scrolls the thread from anywhere below the header.
          <div
            className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain"
            onScroll={check}
            ref={viewport}
          >
                <div
                  className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-8 px-6 pt-6 pb-4"
                  ref={content}
                >
                  {turns.map((turn, i) => {
                    const isLast = i === turns.length - 1;
                    const fill =
                      isLast && pinned === turn[0].id && viewportHeight > 0;
                    return (
                      <div
                        className="flex flex-col gap-6"
                        key={turn[0].id}
                        ref={isLast ? lastTurn : undefined}
                        style={
                          fill
                            ? { minHeight: viewportHeight - dockHeight - PAD - 32 }
                            : undefined
                        }
                      >
                        {turn.map((message) =>
                          message.role === "user" ? (
                            <UserBubble
                              fresh={pinned === message.id}
                              key={message.id}
                              text={message.text}
                            />
                          ) : (
                            <Reply
                              body={renderReply?.(message) ?? null}
                              copyText={copyText}
                              key={message.id}
                              message={message}
                              streaming={message.id === streamingId}
                            />
                          )
                        )}
                        {isLast && waiting ? (
                          <Pending label={pendingLabel} />
                        ) : null}
                        {isLast && status === "error" ? (
                          <div
                            className="flex items-start justify-between gap-4 rounded-xl border border-red-400/20 bg-red-400/[0.06] px-4 py-3"
                            role="alert"
                          >
                            <p className="text-[14px] text-red-200 leading-6">
                              {errorMessage}
                            </p>
                            {onRetry ? (
                              <Button
                                onClick={onRetry}
                                size="sm"
                                variant="outline"
                              >
                                <RotateCcw />
                                Retry
                              </Button>
                            ) : null}
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>

            <div
              className="sticky bottom-0 mx-auto w-full max-w-3xl shrink-0 bg-[linear-gradient(to_top,var(--card)_calc(100%-24px),transparent)] px-6 pt-6 pb-5"
              ref={dock}
            >
              <JumpPill
                onClick={toBottom}
                show={!atBottom}
                streaming={streamingId !== null}
              />
              {composer}
            </div>
          </div>
        )}
        <p aria-live="polite" className="sr-only">
          {responding ? pendingLabel : ""}
        </p>
      </div>
    </MotionConfig>
  );
}

function UserBubble({ text, fresh }: { text: string; fresh: boolean }) {
  return (
    <motion.p
      animate={{ opacity: 1, transform: "translateY(0px)" }}
      className="max-w-[85%] self-end whitespace-pre-wrap text-pretty rounded-2xl rounded-br-md bg-white/[0.07] px-4 py-2.5 text-[15px] text-zinc-100 leading-6 ring-1 ring-white/[0.06]"
      initial={fresh ? { opacity: 0, transform: "translateY(8px)" } : false}
      transition={{ duration: 0.25, ease: EASE_OUT }}
    >
      {text}
    </motion.p>
  );
}

/**
 * Words that arrive while streaming fade in; the text that was already
 * there never re-renders its animation.
 */
function StreamedText({
  text,
  streaming,
}: {
  text: string;
  streaming: boolean;
}) {
  const [settled] = useState(() => (streaming ? 0 : text.length));
  const words = text.split(WORDS);
  const starts = words.reduce<number[]>(
    (acc, _word, i) => [...acc, i === 0 ? 0 : acc[i - 1] + words[i - 1].length],
    []
  );
  return (
    <>
      {words.map((word, i) => {
        const start = starts[i];
        if (start < settled) {
          return word;
        }
        return (
          <motion.span
            animate={{ opacity: 1, filter: "blur(0px)" }}
            initial={{ opacity: 0, filter: "blur(3px)" }}
            key={start}
            transition={{ duration: 0.35, ease: "easeOut" }}
          >
            {word}
          </motion.span>
        );
      })}
    </>
  );
}

function Reply({
  message,
  body,
  streaming,
  copyText,
}: {
  message: ChatMessage;
  body: ReactNode;
  streaming: boolean;
  copyText?: (message: ChatMessage) => string;
}) {
  return (
    <motion.div
      animate={{ opacity: 1 }}
      className="flex flex-col gap-3"
      initial={{ opacity: 0 }}
      transition={{ duration: 0.3, ease: EASE_OUT }}
    >
      {body ?? (
        <div className="text-pretty text-[15px] text-zinc-200 leading-7">
          <StreamedText streaming={streaming} text={message.text} />
        </div>
      )}
      {streaming ? null : (
        <CopyButton text={() => copyText?.(message) ?? message.text} />
      )}
    </motion.div>
  );
}

function CopyButton({ text }: { text: () => string }) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) {
      return;
    }
    const reset = setTimeout(() => setCopied(false), 1600);
    return () => clearTimeout(reset);
  }, [copied]);

  return (
    <button
      className="-ml-2 flex h-7 items-center gap-1.5 self-start rounded-md px-2 text-[13px] text-zinc-400 outline-hidden transition-colors duration-150 hover:bg-white/[0.06] hover:text-zinc-100 focus-visible:ring-2 focus-visible:ring-white/30"
      onClick={() => {
        navigator.clipboard?.writeText(text()).catch(() => undefined);
        setCopied(true);
      }}
      type="button"
    >
      <span className="relative size-3.5">
        <Swap
          active={copied}
          off={<Copy className="size-3.5" />}
          on={<Check className="size-3.5 text-zinc-100" strokeWidth={2.5} />}
        />
      </span>
      {copied ? "Copied" : "Copy answer"}
    </button>
  );
}

/** Before the reply: a ring that turns, the label, and the seconds so far. */
function Pending({ label }: { label: string }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(
      () => setSeconds(Math.floor((Date.now() - started) / 1000)),
      1000
    );
    return () => clearInterval(timer);
  }, []);

  return (
    <motion.div
      animate={{ opacity: 1 }}
      className="flex h-7 items-center gap-2.5"
      initial={{ opacity: 0 }}
      role="status"
      transition={{ duration: 0.2, delay: 0.15 }}
    >
      <motion.span
        animate={{ rotate: 360 }}
        aria-hidden="true"
        className="size-3.5 rounded-full border-[1.5px] border-white/15 border-t-zinc-200"
        transition={{
          duration: 0.9,
          ease: "linear",
          repeat: Number.POSITIVE_INFINITY,
        }}
      />
      <Shimmer>{label}</Shimmer>
      <span className="text-[13px] text-zinc-500 tabular-nums">{seconds}s</span>
    </motion.div>
  );
}

/** Sweeps a light across text while it runs; off for reduced motion. */
function Shimmer({ children }: { children: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }
    const sweep = el.animate(
      [{ backgroundPosition: "100% 0" }, { backgroundPosition: "0% 0" }],
      { duration: 1600, iterations: Number.POSITIVE_INFINITY, easing: "linear" }
    );
    return () => sweep.cancel();
  }, []);
  return (
    <span
      className="bg-[length:250%_100%] bg-[position:100%_0] bg-clip-text text-[14px] text-transparent [background-image:linear-gradient(90deg,#a1a1aa_38%,#fafafa_50%,#a1a1aa_62%)]"
      ref={ref}
    >
      {children}
    </span>
  );
}

/** Shown when the person is not at the bottom of the thread. */
function JumpPill({
  show,
  streaming,
  onClick,
}: {
  show: boolean;
  streaming: boolean;
  onClick: () => void;
}) {
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-full flex justify-center">
      <AnimatePresence>
        {show ? (
          <motion.button
            animate={{ opacity: 1, transform: "translateY(0px) scale(1)" }}
            aria-label={streaming ? "Jump to the new reply" : "Jump to latest"}
            className="pointer-events-auto flex size-8 items-center justify-center rounded-full bg-zinc-700 text-zinc-100 shadow-[0_6px_16px_-6px_rgb(0_0_0/0.6)] outline-hidden ring-1 ring-white/10 transition-colors duration-150 hover:bg-zinc-600 focus-visible:ring-2 focus-visible:ring-white/40"
            exit={{ opacity: 0, transform: "translateY(6px) scale(0.96)" }}
            initial={{ opacity: 0, transform: "translateY(6px) scale(0.96)" }}
            onClick={onClick}
            transition={{ duration: 0.2, ease: EASE_OUT }}
            type="button"
          >
            <ArrowDown className="size-4" />
          </motion.button>
        ) : null}
      </AnimatePresence>
    </div>
  );
}
