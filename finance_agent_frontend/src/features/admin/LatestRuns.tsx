import { useEffect, useState } from 'react'
import { Button } from '@/shared/ui/button'
import { UsageTable } from './UsageTable'
import { getRuns, type Run, type UsageFilter } from './usageService'

const PAGE = 20

/** A question costs a tenth of a cent, so a single run is shown with four decimals. */
const exact = (amount: number) => `$${amount.toFixed(4)}`
const when = (at: string) =>
  new Date(at).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

/** Who ran what, newest first. Never what was written in it. */
export function LatestRuns({ filter }: { filter: UsageFilter }) {
  const [limit, setLimit] = useState(PAGE)
  const [list, setList] = useState<{ total: number; runs: Run[] } | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let isCurrent = true
    getRuns(filter, limit)
      .then((loaded) => {
        if (!isCurrent) return
        setList(loaded)
        setFailed(false)
      })
      .catch(() => isCurrent && setFailed(true))
    return () => {
      isCurrent = false
    }
  }, [filter, limit])

  if (failed) return <p role="alert" className="text-sm text-neg">The latest runs could not be loaded.</p>
  if (!list) return <p className="text-sm text-dim">Loading…</p>
  return (
    <>
      <UsageTable
        head={['Time', 'Person', 'What', 'Company', 'Cost']}
        textColumns={4}
        rows={list.runs.map((run) => ({
          key: run.id,
          cells: [
            <span key="time" className="whitespace-nowrap text-dim font-tabular">{when(run.at)}</span>,
            run.person,
            <span key="what" className="whitespace-nowrap">{run.type}</span>,
            run.ticker,
            exact(run.cost_usd),
          ],
        }))}
      />
      <div className="mt-3 flex items-center gap-3 text-xs text-dim">
        <span>
          {list.runs.length.toLocaleString()} of {list.total.toLocaleString()}
        </span>
        {list.runs.length < list.total && (
          <Button variant="outline" size="sm" onClick={() => setLimit(list.runs.length + PAGE)}>
            Show more
          </Button>
        )}
      </div>
    </>
  )
}
