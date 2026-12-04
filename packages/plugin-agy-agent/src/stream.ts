import { APICallError } from "@ai-sdk/provider"
import type { LanguageModelV3FinishReason, LanguageModelV3StreamPart, LanguageModelV3Usage } from "@ai-sdk/provider"
import type * as schema from "@agentclientprotocol/sdk"
import type { Call } from "./tools"

const reasons: { [key in schema.StopReason]?: LanguageModelV3FinishReason["unified"] } = {
  end_turn: "stop",
  max_tokens: "length",
  max_turn_requests: "other",
  refusal: "content-filter",
}

// `used` carries the context occupancy over from the previous step of the same agy turn.
export function converter(used?: number) {
  let open: { kind: "text" | "reasoning"; id: string } | undefined
  let count = 0
  let size: number | undefined

  const close = (): LanguageModelV3StreamPart[] => {
    if (!open) return []
    const part: LanguageModelV3StreamPart = { type: `${open.kind}-end`, id: open.id }
    open = undefined
    return [part]
  }

  const chunk = (kind: "text" | "reasoning", block: schema.ContentBlock): LanguageModelV3StreamPart[] => {
    if (block.type !== "text" || !block.text) return []
    const parts = open?.kind === kind ? [] : close()
    if (!open) {
      open = { kind, id: String(count++) }
      parts.push({ type: `${kind}-start`, id: open.id })
    }
    parts.push({ type: `${kind}-delta`, id: open.id, delta: block.text })
    return parts
  }

  // agy's per-turn input counts sum every internal model call, so only the context occupancy is a step's input.
  // agy's inputTokens exclude cachedReadTokens. Cache counts are clamped to the total so multi-step turn sums
  // cannot inflate Kilo's overflow check.
  const usage = (output?: schema.Usage | null): LanguageModelV3Usage => {
    const read = output?.cachedReadTokens ?? undefined
    const write = output?.cachedWriteTokens ?? undefined
    const fallback = output == null ? undefined : output.inputTokens + (read ?? 0) + (write ?? 0)
    const total = used ?? fallback
    const cacheRead = read == null || total == null ? undefined : Math.min(Math.max(0, read), total)
    const cacheWrite =
      write == null || total == null
        ? undefined
        : Math.min(Math.max(0, write), Math.max(0, total - (cacheRead ?? 0)))
    const noCache =
      total == null || (cacheRead == null && cacheWrite == null)
        ? undefined
        : Math.max(0, total - (cacheRead ?? 0) - (cacheWrite ?? 0))
    return {
      inputTokens: { total, noCache, cacheRead, cacheWrite },
      outputTokens: {
        total: output?.outputTokens ?? undefined,
        text: output?.outputTokens == null ? undefined : Math.max(0, output.outputTokens - (output.thoughtTokens ?? 0)),
        reasoning: output?.thoughtTokens ?? undefined,
      },
    }
  }

  return {
    get size() {
      return size
    },
    get used() {
      return used
    },
    update(update: schema.SessionUpdate): LanguageModelV3StreamPart[] {
      if (update.sessionUpdate === "agent_thought_chunk") return chunk("reasoning", update.content)
      if (update.sessionUpdate === "agent_message_chunk") return chunk("text", update.content)
      if (update.sessionUpdate === "usage_update") {
        used = update.used
        size = update.size
      }
      return []
    },
    call(call: Call): LanguageModelV3StreamPart[] {
      return [
        ...close(),
        { type: "tool-call", toolCallId: call.id, toolName: call.name, input: JSON.stringify(call.input) },
        { type: "finish", finishReason: { unified: "tool-calls", raw: undefined }, usage: usage() },
      ]
    },
    // Output tokens are turn totals. Earlier steps of the turn report none, so their sum is not counted twice.
    done(response: schema.PromptResponse): LanguageModelV3StreamPart[] {
      // A cancelled turn only ends when Kilo aborted or a deadline handed off; neither is a finished step.
      if (response.stopReason === "cancelled") return close()
      return [
        ...close(),
        {
          type: "finish",
          finishReason: { unified: reasons[response.stopReason] ?? "other", raw: response.stopReason },
          usage: usage(response.usage),
        },
      ]
    },
  }
}

export const quota = /quota|resource_exhausted|429/i
const transient =
  /network|timeout|timed out|deadline exceeded|econn|unavailable|overloaded|at capacity|try again|socket|connection closed|connection terminated|internal server error|bad gateway|gateway timeout|rate[_ -]?limit|too many requests|resource_exhausted|\b(?:429|500|502|503|504|524)\b|wait for it to finish/i
const client = new Set([-32600, -32601, -32602])
// Errno names Kilo's SessionNetwork.disconnected recognizes on cause.code.
const errnos: [RegExp, string][] = [
  [/\beai_again\b|temporary failure in name resolution/i, "EAI_AGAIN"],
  [/\benotfound\b|no such host|server misbehaving/i, "ENOTFOUND"],
  [/\beconnrefused\b|connection refused/i, "ECONNREFUSED"],
  [/\benetunreach\b|network is unreachable/i, "ENETUNREACH"],
  [/\behostunreach\b|host is unreachable|no route to host/i, "EHOSTUNREACH"],
  [/\benetdown\b|network is down/i, "ENETDOWN"],
  [/\beconnreset\b|connection reset|broken pipe|\bepipe\b|socket hang up|unexpected eof|(?:^|:\s*)eof\b/i, "ECONNRESET"],
  [/\betimedout\b|i\/o timeout|connect timeout|connection timed out/i, "ETIMEDOUT"],
]

export const code = (error: unknown) =>
  error !== null && typeof error === "object" && "code" in error ? error.code : undefined

// Kilo only stops retrying on an API error marked non-retryable, whatever its text says.
// An explicit retryable overrides classification, e.g. after /usage confirmed the quota state.
export function failed(error: unknown, retryable?: boolean) {
  if (APICallError.isInstance(error)) return error
  const message = error instanceof Error ? error.message : String(error)
  const make = (text: string, isRetryable: boolean, cause: unknown = error) =>
    new APICallError({ message: text, url: "", requestBodyValues: {}, isRetryable, cause })
  const id = code(error)
  if (id === -32000) return make("Antigravity is not logged in. Run `agy` in a terminal and sign in.", false)
  if (retryable !== undefined) return make(message, retryable)
  if (typeof id === "number" && client.has(id)) return make(message, false)
  if (/quota/i.test(message)) return make(message, false)
  const text = typeof id === "string" ? `${id} ${message}` : message
  const errno = errnos.find((entry) => entry[0].test(text))?.[1]
  if (errno) return make(message, true, Object.assign(new Error(message, { cause: error }), { code: errno }))
  return make(message, transient.test(message))
}
