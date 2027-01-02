import { useCallback, type ReactNode } from 'react'
import { ArrowLeft } from 'lucide-react'
import { AdminTable } from './AdminTable'
import { getRun, runName, type ActivityCall, type ActivityStep, type LogLine, type RunDetail } from './activityService'
import { duration, exact, plural, when, whenExactly } from './format'
import { LogLevel, LogText } from './LogEntry'
import { StatusText } from './StatusText'
import { useLive } from './useLive'

const EVERY = 2000

/** An agent can still be at work after its run has ended, when the person closed the page. */
const mayChange = (run: RunDetail) => run.status === 'running' || run.steps.some((step) => step.status === 'running')

/** One run: its question, what each agent did, and what went wrong. */
export function RunPage({ id, onBack }: { id: string; onBack: () => void }) {
  const load = useCallback(() => getRun(id), [id])
  const { data: run, failed } = useLive(load, EVERY, mayChange)

  return (
    <div>
      <button type="button" onClick={onBack} className="flex items-center mb-4 text-sm text-dim cursor-pointer hover:text-fg">
        <ArrowLeft className="w-4 h-4 mr-1.5" />
        All runs
      </button>

      {failed && (
        <p role="alert" className="mb-5 text-sm rounded-xs px-3 py-2 border text-neg bg-neg-bg border-neg-dim">
          This run could not be loaded. Trying again every few seconds.
        </p>
      )}
      {!run && !failed && <p className="text-sm text-dim">Loading…</p>}

      {run && (
        <>
          <h2 className="text-xl font-semibold text-fg-strong break-words">{runName(run)}</h2>
          <div className="flex flex-wrap gap-x-5 gap-y-1 mt-1 mb-5 text-sm text-dim font-tabular">
            <StatusText run={run} />
            <span className="break-all">{run.person}</span>
            <span>{when(run.started_at)}</span>
            {run.seconds !== null && <span>{duration(run.seconds)}</span>}
            <span>{exact(run.cost_usd)}</span>
          </div>

          {run.message && (
            <p className="mb-5 text-sm rounded-xs px-3 py-2 border text-neg bg-neg-bg border-neg-dim [overflow-wrap:anywhere]">{run.message}</p>
          )}

          {run.file_name === null && (
            <Section title="Question">
              {run.question === null ? (
                <p className="text-sm text-dim">The chat was deleted, and its question with it.</p>
              ) : (
                <p className="text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{run.question}</p>
              )}
            </Section>
          )}
          <Section title="Agents">
            {run.steps.length === 0 ? <p className="text-sm text-dim">No agent has started.</p> : <Timeline run={run} />}
          </Section>
          {(run.logs.length > 0 || run.warnings > 0) && (
            <Section title="Warnings and errors">
              {run.logs.length === 0 ? (
                <p className="text-sm text-dim">Log lines are deleted after 30 days.</p>
              ) : (
                run.logs.map((line) => <Line key={line.id} line={line} />)
              )}
            </Section>
          )}
          <Section title={`AI calls (${run.calls.length})`}>
            {run.calls.length === 0 ? (
              <p className="text-sm text-dim">{run.status === 'running' ? 'No AI call yet.' : 'No AI call was made.'}</p>
            ) : (
              <Calls calls={run.calls} />
            )}
          </Section>
        </>
      )}
    </div>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section aria-label={title} className="min-w-0 mb-5 p-4 border border-line bg-panel">
      <h3 className="mb-3 text-sm font-semibold text-fg-strong">{title}</h3>
      {children}
    </section>
  )
}

/** One bar per agent on a shared time line, so that agents working side by side are seen as such. */
function Timeline({ run }: { run: RunDetail }) {
  const end = Math.max(run.seconds ?? 0, ...run.steps.map((step) => step.after_seconds + (step.seconds ?? 0)), 1)
  return (
    <ul className="space-y-2.5">
      {run.steps.map((step) => (
        <li key={step.id} className="grid grid-cols-[1fr_auto] sm:grid-cols-[160px_1fr_180px] items-center gap-x-4 gap-y-1 text-sm">
          <span className="text-fg-strong">{step.agent}</span>
          <span aria-hidden className="relative h-3.5 bg-surface max-sm:order-1 max-sm:col-span-2">
            {step.status !== 'skipped' && (
              <span
                className={`absolute inset-y-0 min-w-[3px] rounded-xs ${barColor(step)}`}
                style={{
                  left: `${(step.after_seconds / end) * 100}%`,
                  width: `${((step.seconds ?? end - step.after_seconds) / end) * 100}%`,
                }}
              />
            )}
          </span>
          <StepText step={step} />
          {step.message && (
            <span className="text-xs text-dim max-sm:order-2 col-span-2 sm:col-start-2 [overflow-wrap:anywhere]">{step.message}</span>
          )}
        </li>
      ))}
    </ul>
  )
}

function barColor({ status, warnings }: ActivityStep): string {
  if (status === 'failed' || status === 'interrupted') return 'bg-neg'
  if (status === 'running') return 'bg-acc animate-pulse motion-reduce:animate-none'
  return warnings > 0 ? 'bg-acc' : 'bg-faint'
}

function StepText({ step: { status, seconds, warnings } }: { step: ActivityStep }) {
  if (status === 'skipped') return <span className="text-dim">Skipped</span>
  if (status === 'interrupted') return <span className="text-neg">Cut off by a restart</span>
  const parts = [
    seconds === null ? null : duration(seconds),
    status === 'finished' ? null : status,
    warnings > 0 ? plural(warnings, 'warning') : null,
  ]
  const color = status === 'failed' ? 'text-neg' : status === 'running' || warnings > 0 ? 'text-acc' : 'text-dim'
  return <span className={`font-tabular ${color}`}>{parts.filter(Boolean).join(', ')}</span>
}

function Line({ line }: { line: LogLine }) {
  return (
    <div className="py-2.5 text-sm border-t border-line first-of-type:border-t-0 first-of-type:pt-0">
      <div className="flex flex-wrap gap-x-3">
        <span className="text-dim font-tabular">{whenExactly(line.at)}</span>
        <LogLevel level={line.level} />
        {line.agent && <span className="text-dim">{line.agent}</span>}
      </div>
      <LogText line={line} />
    </div>
  )
}

const count = (tokens: number | null) => tokens?.toLocaleString() ?? ''

function Calls({ calls }: { calls: ActivityCall[] }) {
  return (
    <AdminTable
      head={['Agent', 'Model', 'Time', 'Tokens in', 'Tokens out', 'Cost']}
      textColumns={2}
      rows={calls.map((call) => ({
        key: call.id,
        cells: [
          <div key="agent">
            {call.agent ?? 'Other'}
            {call.error && <div className="text-xs text-neg [overflow-wrap:anywhere]">{call.error}</div>}
          </div>,
          <span key="model" className="text-dim">{call.model}</span>,
          call.seconds === null ? '' : duration(call.seconds),
          count(call.input_tokens),
          count(call.output_tokens),
          call.cost_usd === null ? '' : exact(call.cost_usd),
        ],
      }))}
    />
  )
}
