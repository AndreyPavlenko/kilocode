import { APICallError } from "@ai-sdk/provider"
import type {
  LanguageModelV3FunctionTool,
  LanguageModelV3Prompt,
  LanguageModelV3StreamPart,
  LanguageModelV3TextPart,
  LanguageModelV3ToolCallPart,
} from "@ai-sdk/provider"
import type * as schema from "@agentclientprotocol/sdk"
import { agent, remove, retire, type Agent } from "./acp"
import { learn } from "./catalog"
import { content } from "./message"
import { executable } from "./options"
import { code, converter, failed, quota } from "./stream"
import { decide, digest, drop, hashes, load, save, type Record } from "./sync"
import { bridge, fit, type Bridge, type Call } from "./tools"
import { exhausted, limits } from "./usage"

const IDLE_MS = 5 * 60_000
// agy aborts an MCP call 180 s after it arrives, so a parked call is handed off before that.
const DEADLINE_MS = 170_000
// A wedged agy must never hold a session lock for longer than this per cancel, wait or close.
const DETACH_MS = 5_000
// agy's own answers that prove a resumed conversation is unusable.
const MISSING = /not found|no such|missing|does not exist|unknown session|invalid session|corrupt/i

export interface Request {
  // Only primary calls have one. Utility calls run in a throwaway agy session.
  sessionID?: string
  directory: string
  executable?: string
  model: string
  effort?: string
  system: string
  prompt: LanguageModelV3Prompt
  tools: readonly LanguageModelV3FunctionTool[]
  emit: (part: LanguageModelV3StreamPart) => void
}

// An agy prompt that can span several Kilo steps, one per tool call.
interface Turn {
  prompt: Promise<schema.PromptResponse>
  step: number
  // Last context occupancy, carried into the next step's converter.
  used?: number
  deadline?: ReturnType<typeof setTimeout>
}

// An ACP session open in an agy process.
interface Live {
  id: string
  agent: Agent
  system: string
  tools: string
  bridge?: Bridge
  calls?: AsyncIterator<Call>
  next?: Promise<IteratorResult<Call>>
  sink?: (update: schema.SessionUpdate) => void
  turn?: Turn
}

interface Entry {
  id: string
  directory: string
  queue: Promise<unknown>
  active: boolean
  live?: Live
  record?: Record
  idle?: ReturnType<typeof setTimeout>
  uses: number
  // Forgotten or closed: queued runs must not recreate its record.
  gone: boolean
}

// The agy process an attempt used, so a login failure retires that one rather than a newer one.
interface Ref {
  agent?: Agent
}

type Reply = Array<LanguageModelV3TextPart | LanguageModelV3ToolCallPart>
type Step = { reply: Reply; seen: boolean } & (
  | { type: "call"; call: Call }
  | { type: "done"; response: schema.PromptResponse }
)

const entries = new Map<string, Entry>()
const never = new Promise<never>(() => undefined)
// Open or opening ACP sessions per agy process. A process stops when its count reaches zero.
const users = new WeakMap<Agent, number>()

function warn(message: string, error: unknown) {
  console.warn(`[agy-agent] ${message}:`, error instanceof Error ? error.message : error)
}

function locked<T>(entry: Entry, work: () => Promise<T>) {
  const run = entry.queue.then(work, work)
  entry.queue = run.catch(() => undefined)
  return run
}

// Resolves or rejects with the work, but rejects as soon as the signal aborts. The work itself keeps going.
function abortable<T>(work: Promise<T>, signal: AbortSignal) {
  if (signal.aborted) {
    work.catch(() => undefined)
    return Promise.reject(signal.reason)
  }
  const aborted = Promise.withResolvers<never>()
  const listener = () => aborted.reject(signal.reason)
  signal.addEventListener("abort", listener, { once: true })
  return Promise.race([work, aborted.promise]).finally(() => signal.removeEventListener("abort", listener))
}

// Read per call so tests can change it per case.
const grace = () => Number(process.env.KILO_AGY_DETACH_MS) || DETACH_MS

// True when the work settled within the time, false when it timed out. The work itself keeps going.
async function timed(work: Promise<unknown>, ms: number) {
  const done = Promise.withResolvers<boolean>()
  const timer = setTimeout(() => done.resolve(false), ms)
  timer.unref()
  work.then(
    () => done.resolve(true),
    () => done.resolve(true),
  )
  return done.promise.finally(() => clearTimeout(timer))
}

async function acquire(exe: string): Promise<Agent> {
  // Its last owner may have stopped it while this caller waited; a process that keeps exiting is broken.
  for (let attempt = 0; attempt < 3; attempt++) {
    const item = await agent(exe)
    if (item.closed) continue
    users.set(item, (users.get(item) ?? 0) + 1)
    return item
  }
  throw new Error(`Antigravity CLI (${exe}) exited immediately after startup`)
}

function release(item: Agent) {
  const count = (users.get(item) ?? 1) - 1
  users.set(item, count)
  if (count === 0) void item.stop().catch((err) => warn("stop failed", err))
}

async function open(request: Request, exe: string, tools: boolean, used: Ref, resume?: string) {
  const item = await acquire(exe)
  used.agent = item
  const live: Live = { id: "", agent: item, system: digest(request.system), tools: digest(request.tools) }
  try {
    const fitted = tools && request.tools.length > 0 ? fit(request.tools) : undefined
    live.bridge = fitted && (await bridge(fitted.tools))
    live.calls = live.bridge?.calls[Symbol.asyncIterator]()
    live.id = await item.open(
      {
        directory: request.directory,
        system: request.system + (fitted?.manual ?? ""),
        mcp: live.bridge && { url: live.bridge.url, headers: live.bridge.headers },
        resume,
      },
      {
        update: (update) => {
          live.bridge?.observe(update)
          live.sink?.(update)
        },
        permission: (call) => (live.bridge?.announce(call) ? "allow" : "deny"),
      },
    )
    return live
  } catch (error) {
    // Checked before release, which may stop the process itself.
    const exited = item.closed
    live.bridge?.close()
    release(item)
    // The process went away: the conversation is still on disk, so a retry resumes it.
    throw exited ? failed(error, true) : error
  }
}

// Ends the turn without closing the session. Kilo still runs any parked call; its result comes back as text.
// False when agy did not end the turn in time: the session is wedged and must be shut.
async function detach(live: Live | undefined) {
  const turn = live?.turn
  if (!live || !turn) return true
  clearTimeout(turn.deadline)
  const ms = grace()
  // Cancel before resolving: a result would let agy continue the turn it is about to lose.
  if (!live.agent.closed) await timed(live.agent.cancel(live.id).catch((err) => warn("cancel failed", err)), ms)
  const clean =
    live.agent.closed || (await timed(Promise.race([turn.prompt.catch(() => undefined), live.agent.ended]), ms))
  live.bridge?.expire()
  live.turn = undefined
  return clean
}

// Closes the session and drops the process. A wedged process is retired rather than awaited.
async function end(live: Live, clean: boolean) {
  live.bridge?.close()
  if (!live.agent.closed) {
    const closed = clean && (await timed(live.agent.close(live.id).catch((err) => warn("close failed", err)), grace()))
    if (!closed) retire(live.agent)
  }
  release(live.agent)
}

// Pass clean = false when a detach already timed out, so close is not awaited again.
async function shut(entry: Entry, clean = true) {
  const live = entry.live
  if (!live) return
  const settled = await detach(live)
  entry.live = undefined
  await end(live, settled && clean)
}

function arm(entry: Entry) {
  clearTimeout(entry.idle)
  const uses = entry.uses
  entry.idle = setTimeout(
    () =>
      void locked(entry, async () => {
        if (entry.uses !== uses) return
        await shut(entry)
        // run() bumps uses before queueing, so a run waiting on this lock keeps its entry.
        if (entry.uses === uses && entries.get(entry.id) === entry) entries.delete(entry.id)
      }).catch((err) => warn("idle close failed", err)),
    Number(process.env.KILO_AGY_IDLE_MS) || IDLE_MS,
  )
  entry.idle.unref()
}

// Read at park time so tests can change it per case.
function park(entry: Entry, turn: Turn, at: number) {
  const step = turn.step
  const limit = Number(process.env.KILO_AGY_DEADLINE_MS) || DEADLINE_MS
  turn.deadline = setTimeout(
    () =>
      void locked(entry, async () => {
        if (entry.live?.turn !== turn || turn.step !== step) return
        if (!(await detach(entry.live))) await shut(entry, false)
        arm(entry)
      }).catch((err) => warn("deadline handoff failed", err)),
    Math.max(0, at + limit - Date.now()),
  )
  turn.deadline.unref()
}

// Reads one Kilo step: up to the next Kilo tool call or the end of the agy turn.
async function read(live: Live, turn: Turn, request: Request, signal: AbortSignal): Promise<Step> {
  const convert = converter(turn.used)
  const reply: Reply = []
  let text = ""
  let seen = false
  const out = (parts: LanguageModelV3StreamPart[]) =>
    parts.forEach((part) => {
      if (part.type === "text-delta") text += part.delta
      if (part.type === "text-delta" || part.type === "reasoning-delta") seen = true
      request.emit(part)
    })
  turn.step++
  live.sink = (update) => out(convert.update(update))
  const done = turn.prompt.then((response) => ({ type: "done" as const, response }))
  try {
    while (true) {
      const next = live.calls ? (live.next ??= live.calls.next()) : never
      const outcome = await abortable(
        Promise.race([done, next.then((item) => (item.done ? never : { type: "call" as const, call: item.value }))]),
        signal,
      )
      if (outcome.type === "done") {
        out(convert.done(outcome.response))
        if (text) reply.push({ type: "text", text })
        return { ...outcome, reply, seen }
      }
      live.next = undefined
      // A call agy already gave up on was expired; its result can no longer be delivered.
      if (!live.bridge?.parked().includes(outcome.call.id)) continue
      out(convert.call(outcome.call))
      if (text) reply.push({ type: "text", text })
      reply.push({ type: "tool-call", toolCallId: outcome.call.id, toolName: outcome.call.name, input: outcome.call.input })
      return { ...outcome, reply, seen: true }
    }
  } finally {
    live.sink = undefined
    turn.used = convert.used
    if (convert.size) learn(request.model, convert.size)
  }
}

async function fail(error: unknown, live: Live, exe: string, model: string) {
  // The ACP stream closed: the process exited. The conversation is on disk, so a retry resumes it.
  if (live.agent.closed) return failed(error, true)
  const message = error instanceof Error ? error.message : String(error)
  if (!quota.test(message)) return error
  // Only a confirmed empty bucket stops Kilo's retries; a plain 429 with quota left is transient.
  return limits(true, exe).then(
    (usage) => {
      const extra = exhausted(usage, model)
      return extra ? failed(new Error(`${message}\n${extra}`), false) : failed(error, true)
    },
    (err) => {
      warn("could not read limits", err)
      return failed(error)
    },
  )
}

async function primary(entry: Entry, request: Request, exe: string, used: Ref, signal: AbortSignal) {
  if (signal.aborted) return
  entry.record ??= await load(entry.id)
  const live = entry.live
  const stale = !!live && (live.agent.closed || live.system !== digest(request.system) || live.tools !== digest(request.tools))
  const parked = live?.turn && !stale ? (live.bridge?.parked() ?? []) : []
  const first = decide(request.prompt, entry.record, parked)
  if (stale || first.type === "rebuild") await shut(entry)
  // Changed settings need a resumed session, which ends the parked turn: its results become text.
  const decision = stale && first.type === "results" ? decide(request.prompt, entry.record, []) : first
  if (decision.type === "rebuild" && entry.record) {
    const old = entry.record.conversation
    entry.record = undefined
    await remove(old).catch((err) => warn("could not remove conversation", err))
  }
  // New input while parked: agy must finish the old turn before it takes a new prompt.
  if (decision.type === "continue" && !(await detach(entry.live))) await shut(entry, false)

  // Validate before opening: a rejected attachment must not leave an empty conversation behind.
  const blocks = decision.type === "results" ? [] : content(decision.type === "continue" ? decision.tail : request.prompt)
  const resume = entry.record?.conversation
  if (!entry.live && resume) {
    entry.live = await open(request, exe, true, used, resume).catch(async (error) => {
      // Only agy's own answer proves the conversation is unusable; anything else is retried as is.
      if (APICallError.isInstance(error) || typeof code(error) !== "number" || code(error) === -32000) throw error
      const reason = failed(error)
      const lost =
        code(error) === -32602 || code(error) === -32002 || (MISSING.test(reason.message) && !reason.isRetryable)
      // A transient failure keeps the conversation, so a retry resumes it.
      if (!lost) throw reason
      warn("could not resume conversation, replaying history", error)
      entry.record = undefined
      await remove(resume).catch((err) => warn("could not remove conversation", err))
      return undefined
    })
  }
  const full = !entry.record && decision.type === "continue" ? content(request.prompt) : blocks
  entry.live ??= await open(request, exe, true, used)
  const current = entry.live
  used.agent = current.agent
  const record = (entry.record ??= { conversation: current.id, hashes: [], system: current.system, tools: current.tools })
  record.system = current.system
  record.tools = current.tools

  const held = decision.type === "results" ? current.turn : undefined
  if (held && decision.type === "results") {
    await Promise.resolve()
      .then(() => current.bridge?.resolve(decision.results))
      .catch(async (error) => {
        // agy still waits on the call; end its turn so the next prompt finds the session free.
        if (!(await detach(current))) await shut(entry, false)
        throw error
      })
    clearTimeout(held.deadline)
  }
  const turn =
    held ??
    (await (async () => {
      await current.agent.configure(current.id, request.model, request.effort)
      const prompt = current.agent.prompt(current.id, full)
      // A parked turn's failure is seen by the next step, or never if Kilo moves on.
      prompt.catch(() => undefined)
      return { prompt, step: 0 }
    })())
  current.turn = turn

  const sent = hashes(request.prompt)
  // Messages agy had before this step; an abort keeps the cut only while the same input is retried.
  const prev =
    record.aborted != null && sent.length === record.hashes.length
      ? Math.min(record.aborted, record.hashes.length)
      : record.hashes.length
  const persist = async (reply: Reply, seen: boolean, aborted?: number) => {
    // Kilo stores each step as one assistant message, so agy already has its hash.
    record.hashes = seen ? [...sent, ...hashes([{ role: "assistant", content: reply }])] : sent
    record.aborted = aborted
    await save(entry.id, record).catch((err) => warn("could not save session", err))
  }

  const step = await read(current, turn, request, signal).catch(async (error) => {
    if (signal.aborted) {
      // Kilo stopped the step. A wedged session is discarded; the record stays so the next step resumes it.
      if (!(await detach(current))) {
        // A wedged agy may have dropped the prompt before persisting; keep hashes at prev so any follow-up resends it.
        await shut(entry, false)
        record.hashes = record.hashes.slice(0, prev)
        record.aborted = undefined
        await save(entry.id, record).catch((err) => warn("could not save session", err))
        return undefined
      }
      await persist([], false, prev < sent.length ? prev : undefined)
      return undefined
    }
    const reason = await fail(error, current, exe, request.model)
    if (current.agent.closed || !(await detach(current))) await shut(entry, false)
    throw reason
  })
  if (!step) return
  if (step.type === "call") {
    await persist(step.reply, step.seen)
    park(entry, turn, step.call.at)
    return
  }
  current.turn = undefined
  // Kilo retries a failed step with the same input, so agy must not be recorded as having answered it.
  if (step.response.stopReason === "cancelled") throw failed(new Error("Antigravity cancelled the turn"), true)
  await persist(step.reply, step.seen)
}

async function utility(request: Request, exe: string, used: Ref, signal: AbortSignal) {
  if (signal.aborted) return
  const blocks = content(request.prompt)
  const live = await open(request, exe, false, used)
  // Cleared when a detach times out, so the finally skips awaiting a wedged close.
  let clean = true
  try {
    await live.agent.configure(live.id, request.model, request.effort)
    const prompt = live.agent.prompt(live.id, blocks)
    prompt.catch(() => undefined)
    const turn: Turn = { prompt, step: 0 }
    live.turn = turn
    const step = await read(live, turn, request, signal).catch(async (error) => {
      const reason = signal.aborted ? undefined : await fail(error, live, exe, request.model)
      clean = await detach(live)
      if (reason !== undefined) throw reason
      return undefined
    })
    if (step?.type === "done" && step.response.stopReason === "cancelled") {
      throw failed(new Error("Antigravity cancelled the turn"), true)
    }
  } finally {
    await end(live, clean)
    await remove(live.id).catch((err) => warn("could not remove conversation", err))
  }
}

// An expired login can recover in a new process, so -32000 retries once on a fresh one.
// Other sessions keep the old process until they release it.
async function retry(signal: AbortSignal, work: (used: Ref) => Promise<void>, leave?: () => Promise<void>) {
  const used: Ref = {}
  return work(used).catch(async (error) => {
    if (code(error) !== -32000 || signal.aborted) throw error
    retire(used.agent)
    await leave?.()
    return work({})
  })
}

export async function run(request: Request, signal: AbortSignal): Promise<void> {
  const exe = await executable(request.executable)
  const sessionID = request.sessionID
  if (!sessionID) return retry(signal, (used) => utility(request, exe, used, signal))
  const entry = entries.get(sessionID) ?? {
    id: sessionID,
    directory: request.directory,
    queue: Promise.resolve(),
    active: false,
    uses: 0,
    gone: false,
  }
  if (entry.gone) throw new Error("This Kilo session was deleted")
  entries.set(sessionID, entry)
  // Bumped before queueing so an idle close already queued sees this run and keeps the entry.
  entry.uses++
  return locked(entry, async () => {
    // forget() or close() may have run while this waited.
    if (entry.gone) throw new Error("This Kilo session was deleted")
    clearTimeout(entry.idle)
    entry.active = true
    try {
      await retry(signal, (used) => primary(entry, request, exe, used, signal), () => shut(entry))
    } finally {
      entry.active = false
      // A parked turn waits for Kilo; its deadline or idle() decides when it ends.
      if (!entry.live?.turn) arm(entry)
    }
  })
}

// Kilo stopped running the session, so parked calls will get their results only with the next input.
export function idle(sessionID: string) {
  const entry = entries.get(sessionID)
  const turn = entry?.live?.turn
  const step = turn?.step
  const uses = entry?.uses
  if (!entry || !turn || entry.active || entry.gone) return
  void locked(entry, async () => {
    // A queued run, forget() or close() may have replaced or ended this parked turn.
    if (entry.gone || entry.active || entry.uses !== uses || entry.live?.turn !== turn || turn.step !== step) return
    if (!(await detach(entry.live))) await shut(entry, false)
    arm(entry)
  }).catch((err) => warn("idle detach failed", err))
}

export async function forget(sessionID: string) {
  const entry = entries.get(sessionID)
  const work = async () => {
    if (entry) {
      entry.gone = true
      clearTimeout(entry.idle)
      await shut(entry)
      if (entries.get(sessionID) === entry) entries.delete(sessionID)
    }
    const record = entry?.record ?? (await load(sessionID))
    if (record) await remove(record.conversation).catch((err) => warn("could not remove conversation", err))
    await drop(sessionID)
  }
  await (entry ? locked(entry, work) : work()).catch((err) => warn("could not forget session", err))
}

export async function close(directory: string) {
  await Promise.all(
    [...entries].map(([id, entry]) => {
      if (entry.directory !== directory) return Promise.resolve()
      return locked(entry, async () => {
        entry.gone = true
        clearTimeout(entry.idle)
        await shut(entry)
        if (entries.get(id) === entry) entries.delete(id)
      }).catch((err) => warn("close failed", err))
    }),
  )
}
