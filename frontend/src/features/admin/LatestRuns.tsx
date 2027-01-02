import { useEffect, useState } from 'react'
import { AdminTable } from './AdminTable'
import { ShowMore } from './filters'
import { exact, when } from './format'
import { getRuns, type Run, type UsageFilter } from './usageService'

const PAGE = 20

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
      <AdminTable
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
      <ShowMore shown={list.runs.length} total={list.total} onMore={() => setLimit(list.runs.length + PAGE)} />
    </>
  )
}
