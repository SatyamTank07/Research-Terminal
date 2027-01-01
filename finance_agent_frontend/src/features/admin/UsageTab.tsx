import { useEffect, useState, type ReactNode } from 'react'
import { dollars } from '@/shared/lib/utils'
import { CostBars, CostColumns } from './charts'
import { getUsage, type Usage, type UsageFilter } from './usageService'
import type { ManagedUser } from './adminService'

const PERIODS = [7, 30, 90]

/** A report costs two or three cents, so an average needs a tenth of a cent. */
const average = (amount: number) => `$${amount.toFixed(3)}`
const runs = (count: number) => `${count} ${count === 1 ? 'run' : 'runs'}`
const dayLabel = (day: string) =>
  new Date(`${day}T00:00`).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })

/** What was spent, by whom and on what. */
export function UsageTab({ users }: { users: ManagedUser[] }) {
  const [filter, setFilter] = useState<UsageFilter>({ days: 30, userId: null })
  const [usage, setUsage] = useState<Usage | null>(null)
  const [loaded, setLoaded] = useState<UsageFilter | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let isCurrent = true
    getUsage(filter)
      .then((result) => {
        if (!isCurrent) return
        setUsage(result)
        setLoaded(filter)
        setFailed(false)
      })
      .catch(() => isCurrent && setFailed(true))
    return () => {
      isCurrent = false
    }
  }, [filter])

  const choosePerson = (userId: number | null) => setFilter((prev) => ({ ...prev, userId }))

  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 mb-5">
        <div role="group" aria-label="Period" className="flex border border-line-strong rounded-xs">
          {PERIODS.map((days) => (
            <button
              key={days}
              type="button"
              aria-pressed={filter.days === days}
              onClick={() => setFilter((prev) => ({ ...prev, days }))}
              className={`h-8 px-3 text-sm cursor-pointer border-r border-line-strong last:border-r-0 ${
                filter.days === days ? 'bg-raised text-fg-strong' : 'text-dim hover:text-fg'
              }`}
            >
              {days} days
            </button>
          ))}
        </div>
        <select
          aria-label="Person"
          value={filter.userId ?? ''}
          onChange={(e) => choosePerson(e.target.value ? Number(e.target.value) : null)}
          className="h-8 px-2 w-60 text-sm text-fg bg-raised border border-line-strong rounded-xs"
        >
          <option value="">Everyone</option>
          {users.map((user) => (
            <option key={user.id} value={user.id}>
              {user.email || user.username}
            </option>
          ))}
        </select>
      </div>

      {failed && (
        <p role="alert" className="mb-5 text-sm rounded-xs px-3 py-2 border text-neg bg-neg-bg border-neg-dim">
          The usage could not be loaded. Choose a period to try again.
        </p>
      )}

      {/* The last numbers stay on screen, dimmed, until the new ones are there */}
      {usage && loaded && (
        <div className={loaded === filter ? '' : 'opacity-50'} aria-busy={loaded !== filter}>
          <Totals totals={usage.totals} />
          {usage.calls_without_cost > 0 && (
            <p className="mb-5 text-sm text-acc">
              The AI gateway stated no cost for {usage.calls_without_cost} of the calls, so the real total is a little higher.
            </p>
          )}
          <Breakdowns usage={usage} userId={loaded.userId} onChoosePerson={choosePerson} />
        </div>
      )}
    </div>
  )
}

function Totals({ totals }: { totals: Usage['totals'] }) {
  const tiles = [
    ['Spent', dollars(totals.spent_usd)],
    ['Reports and questions', totals.chats.toLocaleString()],
    ['Average full report', totals.average_full_report_usd === null ? 'None yet' : average(totals.average_full_report_usd)],
    ['People active', String(totals.people)],
  ]
  return (
    <dl className="grid grid-cols-2 lg:grid-cols-4 gap-px mb-5 border border-line bg-line">
      {tiles.map(([label, value]) => (
        <div key={label} className="px-4 py-3.5 bg-canvas">
          <dt className="text-xs text-dim">{label}</dt>
          <dd className="mt-0.5 text-2xl font-semibold text-fg-strong">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

interface BreakdownsProps {
  usage: Usage
  userId: number | null
  onChoosePerson: (userId: number | null) => void
}

function Breakdowns({ usage, userId, onChoosePerson }: BreakdownsProps) {
  const spent = usage.totals.spent_usd
  const share = (cost: number) => `${spent > 0 ? Math.round((cost / spent) * 100) : 0}%`
  return (
    <>
      <Card title="Cost per day" isEmpty={usage.types.length === 0}>
        <CostColumns
          label="Cost per day"
          columns={usage.days.map(({ day, cost_usd, runs: count }) => ({
            key: day,
            label: dayLabel(day),
            cost: cost_usd,
            details: [runs(count)],
          }))}
        />
      </Card>
      <div className="grid lg:grid-cols-2 lg:gap-5">
        <Card title="Cost per person" hint="Click a person to see only their usage" isEmpty={usage.people.length === 0}>
          <CostBars
            hasLongNames
            bars={usage.people.map(({ user_id, name, cost_usd, runs: count }) => ({
              key: String(user_id),
              name,
              cost: cost_usd,
              details: [runs(count)],
              isMuted: userId !== null && userId !== user_id,
              onClick: user_id === null ? undefined : () => onChoosePerson(userId === user_id ? null : user_id),
            }))}
          />
        </Card>
        <Card title="Cost per report type" hint="Questions and uploads included" isEmpty={usage.types.length === 0}>
          <CostBars
            bars={usage.types.map(({ name, cost_usd, runs: count }) => ({
              key: name,
              name,
              cost: cost_usd,
              details: [runs(count), `${average(cost_usd / count)} on average`],
            }))}
          />
        </Card>
      </div>
      <Card title="Cost per agent" hint="Which part of the work the money goes to" isEmpty={usage.agents.length === 0}>
        <CostBars
          bars={usage.agents.map(({ name, cost_usd }) => ({
            key: name,
            name,
            cost: cost_usd,
            details: [`${share(cost_usd)} of the cost`],
          }))}
        />
      </Card>
    </>
  )
}

interface CardProps {
  title: string
  hint?: string
  isEmpty: boolean
  children: ReactNode
}

function Card({ title, hint, isEmpty, children }: CardProps) {
  return (
    <section aria-label={title} className="min-w-0 mb-5 p-4 border border-line bg-panel">
      <h3 className="text-sm font-semibold text-fg-strong">{title}</h3>
      {hint && !isEmpty && <p className="mt-0.5 text-xs text-dim">{hint}</p>}
      <div className="mt-3">{isEmpty ? <p className="text-sm text-dim">No usage in this period.</p> : children}</div>
    </section>
  )
}
