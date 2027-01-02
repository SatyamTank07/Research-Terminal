import { useCallback, useState, type ReactNode } from 'react'
import { ArrowLeft } from 'lucide-react'
import { MarkdownRenderer } from '@/shared/components/MarkdownRenderer'
import { getRun, runName, type LogLine, type RunDetail } from './activityService'
import { AgentSteps } from './AgentSteps'
import { AiCalls } from './AiCalls'
import { duration, exact, when, whenExactly } from './format'
import { LogLevel, LogText } from './LogEntry'
import { StatusText } from './StatusText'
import { useLive } from './useLive'

const EVERY = 2000

/** An agent can still be at work after its run has ended, when the person closed the page. */
const mayChange = (run: RunDetail) => run.status === 'running' || run.steps.some((step) => step.status === 'running')

/** One run: its question and answer, what each agent did, and what went wrong. */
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
                <p className="text-sm text-dim">The chat was deleted, and its question and answer with it.</p>
              ) : (
                <p className="text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{run.question}</p>
              )}
            </Section>
          )}
          {run.question !== null && (
            <Section title="Answer">
              {run.answer === null ? <p className="text-sm text-dim">{NO_ANSWER[run.status]}</p> : <Answer text={run.answer} />}
            </Section>
          )}
          <Section title="Agents">
            {run.steps.length === 0 ? <p className="text-sm text-dim">No agent has started.</p> : <AgentSteps run={run} />}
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
              <AiCalls run={run} />
            )}
          </Section>
        </>
      )}
    </div>
  )
}

const NO_ANSWER: Record<RunDetail['status'], string> = {
  running: 'Not written yet.',
  finished: 'The answer is no longer there.',
  failed: 'No answer, the run failed.',
  stopped: 'No answer, the person closed the page first.',
  interrupted: 'No answer, a restart cut the run off.',
}

const SHORT_ANSWER = 700 // characters

/** A report is long, so it starts folded. */
function Answer({ text }: { text: string }) {
  const [isWhole, setIsWhole] = useState(text.length <= SHORT_ANSWER)
  return (
    <>
      <div className={isWhole ? '' : 'max-h-60 overflow-hidden [mask-image:linear-gradient(#000_60%,transparent)]'} inert={!isWhole}>
        <MarkdownRenderer content={text} />
      </div>
      {text.length > SHORT_ANSWER && (
        <button type="button" onClick={() => setIsWhole(!isWhole)} className="mt-2.5 text-sm text-acc cursor-pointer hover:underline">
          {isWhole ? 'Show less' : 'Show the whole answer'}
        </button>
      )}
    </>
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
