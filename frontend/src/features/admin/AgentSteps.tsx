import { useCallback, useState, type ReactNode } from 'react'
import { ChevronRight } from 'lucide-react'
import { getStepData, type ActivityStep, type RunDetail } from './activityService'
import { AgentResult } from './AgentResult'
import { duration, plural } from './format'
import { useLive } from './useLive'

/** One bar per agent on a shared time line, so that agents working side by side are seen as such. An agent opens to what it
 * received and passed on. */
export function AgentSteps({ run }: { run: RunDetail }) {
  const [openId, setOpenId] = useState<number | null>(null)
  const end = Math.max(run.seconds ?? 0, ...run.steps.map((step) => step.after_seconds + (step.seconds ?? 0)), 1)

  const openAgent = (agent: string) => {
    const step = run.steps.find((one) => one.agent === agent)
    if (!step) return
    setOpenId(step.id)
    document.getElementById(buttonId(step))?.focus()
  }

  return (
    <ul className="text-sm">
      {run.steps.map((step) => {
        const canOpen = run.file_name === null && step.status !== 'skipped'
        const isOpen = openId === step.id
        const row = <Row step={step} end={end} mark={canOpen && <Mark isOpen={isOpen} />} />
        return (
          <li key={step.id} className="border-t border-line first:border-t-0">
            {canOpen ? (
              <button
                type="button"
                id={buttonId(step)}
                aria-expanded={isOpen}
                onClick={() => setOpenId(isOpen ? null : step.id)}
                className={`${ROW} cursor-pointer hover:bg-raised`}
              >
                {row}
              </button>
            ) : (
              <div className={ROW}>{row}</div>
            )}
            {step.message && <p className="pb-2 pl-6 text-xs text-dim sm:pl-[202px] [overflow-wrap:anywhere]">{step.message}</p>}
            {isOpen && (
              // A new status loads it again: what an agent passes on is saved when it ends
              <StepData key={step.status} step={step} run={run} onOpenAgent={openAgent} />
            )}
          </li>
        )
      })}
    </ul>
  )
}

const ROW = 'grid w-full grid-cols-[14px_1fr_auto] sm:grid-cols-[14px_160px_1fr_180px] items-center gap-x-3 gap-y-1 py-2 text-left'

const buttonId = (step: ActivityStep) => `step-${step.id}`

export function Mark({ isOpen }: { isOpen: boolean }) {
  return (
    <ChevronRight aria-hidden className={`w-3.5 h-3.5 shrink-0 text-dim transition-transform motion-reduce:transition-none ${isOpen ? 'rotate-90' : ''}`} />
  )
}

function Row({ step, end, mark }: { step: ActivityStep; end: number; mark: ReactNode }) {
  return (
    <>
      <span>{mark}</span>
      <span className="text-fg-strong">{step.agent}</span>
      <span aria-hidden className="relative h-3.5 bg-surface max-sm:order-1 max-sm:col-span-2 max-sm:col-start-2">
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
    </>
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

interface StepDataProps {
  step: ActivityStep
  run: RunDetail
  onOpenAgent: (agent: string) => void
}

const never = () => false

function StepData({ step, run, onOpenAgent }: StepDataProps) {
  const load = useCallback(() => getStepData(step.id).then((data) => ({ data })), [step.id])
  const { data: loaded, failed } = useLive(load, 3000, never)

  if (!loaded) return <Inside>{failed ? <span className="text-neg">Could not be loaded. Trying again.</span> : 'Loading…'}</Inside>
  const { data } = loaded
  if (data === null) {
    if (run.question === null) return <Inside>The chat was deleted, and what this agent received and passed on with it.</Inside>
    return <Inside>{step.status === 'running' ? 'Shown as soon as the agent is done.' : 'Nothing was kept of this agent.'}</Inside>
  }

  const { result, about, agents } = data
  const isNamed = result !== null && about === `${result.ticker}, FY${result.fiscal_year}`
  return (
    <div className="pt-1 pb-5 space-y-3.5 sm:pl-[26px]">
      <div>
        <h4 className={HEADING}>Received</h4>
        <div className="flex flex-wrap gap-x-4 gap-y-1">
          <span>{about}</span>
          {agents.map((agent) => (
            <button key={agent} type="button" onClick={() => onOpenAgent(agent)} className="text-acc cursor-pointer hover:underline">
              {agent}
            </button>
          ))}
        </div>
      </div>
      <div>
        <h4 className={HEADING}>Passed on</h4>
        {result !== null ? (
          <AgentResult result={result} without={isNamed ? ['ticker', 'fiscal_year'] : []} />
        ) : (
          <p className="text-dim">{step.status === 'finished' ? 'The answer above' : 'Nothing'}</p>
        )}
      </div>
    </div>
  )
}

const HEADING = 'mb-1.5 text-xs font-semibold text-dim'

const Inside = ({ children }: { children: ReactNode }) => <p className="pb-4 text-dim sm:pl-[26px]">{children}</p>
