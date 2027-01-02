import { request } from '@/shared/services/apiClient'

/** The most rows that one request returns. */
export const MOST_ROWS = 500

export type RunStatus = 'running' | 'finished' | 'failed' | 'stopped' | 'interrupted'
export type StepStatus = 'running' | 'finished' | 'failed' | 'skipped' | 'interrupted'

/** What a run was for. */
export interface RunSubject {
  id: string
  type: string
  ticker: string | null
  /** Only of an upload. */
  file_name: string | null
}

/** One chat message or one upload. */
export interface ActivityRun extends RunSubject {
  started_at: string
  /** So far, while it runs; null when a restart cut it off. */
  seconds: number | null
  person: string
  status: RunStatus
  /** Why it failed. */
  message: string | null
  warnings: number
  /** Agents that failed or had to be skipped. */
  missing_agents: number
  /** The agents at work right now. */
  working: string[]
  cost_usd: number
}

export interface ActivityStep {
  id: number
  agent: string
  status: StepStatus
  /** Why it was skipped or failed. */
  message: string | null
  warnings: number
  /** When it began, counted from the start of the run. */
  after_seconds: number
  seconds: number | null
}

export interface ActivityCall {
  id: string
  at: string
  agent: string | null
  model: string
  input_tokens: number | null
  output_tokens: number | null
  cost_usd: number | null
  seconds: number | null
  error: string | null
}

export interface LogLine {
  id: number
  at: string
  level: 'WARNING' | 'ERROR' | 'CRITICAL'
  logger: string
  message: string
  trace: string | null
  person: string | null
  agent: string | null
  /** Null for a line outside a chat or upload. */
  run: RunSubject | null
}

export interface RunDetail extends ActivityRun {
  /** Null for an upload, and once the person has deleted the chat. */
  question: string | null
  /** Null as long as there is none. */
  answer: string | null
  steps: ActivityStep[]
  calls: ActivityCall[]
  logs: LogLine[]
}

export type Shown = 'all' | 'running' | 'problems'

export interface RunList {
  total: number
  running: number
  runs: ActivityRun[]
}

export function getRuns(show: Shown, userId: number | null, limit: number): Promise<RunList> {
  const params = new URLSearchParams({ show, limit: String(limit) })
  if (userId !== null) params.set('user_id', String(userId))
  return request(`/admin/activity?${params}`)
}

export function getRun(id: string): Promise<RunDetail> {
  return request(`/admin/activity/${encodeURIComponent(id)}`)
}

export interface StepData {
  /** What the agent started from, in one line. */
  about: string
  /** The agents whose results it was given. */
  agents: string[]
  /** Null when it failed, or wrote the answer itself. */
  result: Record<string, unknown> | null
}

/** Null when it is not kept (any more). */
export function getStepData(stepId: number): Promise<StepData | null> {
  return request(`/admin/activity/steps/${stepId}`)
}

export interface CallTexts {
  prompt: string
  /** Null for a failed call. */
  reply: string | null
}

/** Null when they are not kept (any more). */
export function getCallTexts(callId: string): Promise<CallTexts | null> {
  return request(`/admin/activity/calls/${encodeURIComponent(callId)}`)
}

export interface LogFilter {
  level: 'all' | 'WARNING' | 'ERROR'
  /** The agent's id; empty for all. */
  agent: string
  userId: number | null
  /** Looked for in the message and the error trace. */
  text: string
}

export interface LogList {
  total: number
  logs: LogLine[]
  /** All agents there are, for the filter. */
  agents: { id: string; name: string }[]
}

export function getLogs({ level, agent, userId, text }: LogFilter, limit: number): Promise<LogList> {
  const params = new URLSearchParams({ limit: String(limit) })
  if (level !== 'all') params.set('level', level)
  if (agent) params.set('agent', agent)
  if (userId !== null) params.set('user_id', String(userId))
  if (text) params.set('text', text)
  return request(`/admin/logs?${params}`)
}

/** "Full 10-K report, KO" */
export const runName = ({ type, ticker, file_name }: RunSubject) => [type, ticker ?? file_name].filter(Boolean).join(', ')
