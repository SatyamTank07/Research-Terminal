import { useCallback, useEffect, useState } from 'react'
import { Input } from '@/shared/ui/input'
import { AdminTable } from './AdminTable'
import { getLogs, MOST_ROWS, runName, type LogFilter } from './activityService'
import type { ManagedUser } from './adminService'
import { PersonSelect, Segments, SELECT, ShowMore } from './filters'
import { whenExactly } from './format'
import { LogLevel, LogText } from './LogEntry'
import { useLive } from './useLive'

const PAGE = 50
const EVERY = 10_000
const TYPING_PAUSE = 300

const NO_FILTER: LogFilter = { level: 'all', agent: '', userId: null, text: '' }

interface LogsTabProps {
  users: ManagedUser[]
  onOpenRun: (runId: string) => void
}

/** The warnings and errors of the last 30 days. */
export function LogsTab({ users, onOpenRun }: LogsTabProps) {
  const [filter, setFilter] = useState(NO_FILTER)
  const [limit, setLimit] = useState(PAGE)
  const [typed, setTyped] = useState('')

  const change = useCallback((part: Partial<LogFilter>) => {
    setFilter((prev) => ({ ...prev, ...part }))
    setLimit(PAGE)
  }, [])

  // Searched once the typing stops, not on every letter
  useEffect(() => {
    if (typed.trim() === filter.text) return
    const timer = setTimeout(() => change({ text: typed.trim() }), TYPING_PAUSE)
    return () => clearTimeout(timer)
  }, [typed, filter.text, change])

  const load = useCallback(() => getLogs(filter, limit), [filter, limit])
  const { data, isOld, failed } = useLive(load, EVERY)
  const isFiltered = filter.level !== 'all' || filter.agent !== '' || filter.userId !== null || filter.text !== ''

  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 mb-5">
        <Segments<LogFilter['level']>
          label="Level"
          options={[
            { value: 'all', name: 'All' },
            { value: 'WARNING', name: 'Warnings' },
            { value: 'ERROR', name: 'Errors' },
          ]}
          value={filter.level}
          onChoose={(level) => change({ level })}
        />
        <select
          aria-label="Agent"
          value={filter.agent}
          onChange={(e) => change({ agent: e.target.value })}
          className={`${SELECT} w-44`}
        >
          <option value="">All agents</option>
          {data?.agents.map(({ id, name }) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
        </select>
        <PersonSelect users={users} userId={filter.userId} onChoose={(userId) => change({ userId })} />
        <Input
          type="search"
          aria-label="Search in messages"
          placeholder="Search in messages"
          maxLength={200}
          value={typed}
          onChange={(e) => setTyped(e.target.value)}
          className="h-8 w-44"
        />
        <span className="sm:ml-auto text-sm text-dim">Kept for 30 days</span>
      </div>

      {failed && (
        <p role="alert" className="mb-5 text-sm rounded-xs px-3 py-2 border text-neg bg-neg-bg border-neg-dim">
          The logs could not be loaded. Trying again every few seconds.
        </p>
      )}

      {data && (
        <div className={isOld ? 'opacity-50' : ''} aria-busy={isOld}>
          {data.logs.length === 0 ? (
            <p className="text-sm text-dim">{isFiltered ? 'Nothing matches these filters.' : 'No warnings or errors in the last 30 days.'}</p>
          ) : (
            <>
              <div className="px-4 border border-line bg-panel">
                <AdminTable
                  head={['Time', 'Level', 'Message', 'Agent', 'Run']}
                  textColumns={5}
                  rows={data.logs.map((line) => {
                    const { run } = line
                    return {
                      key: String(line.id),
                      cells: [
                        <span key="time" className="whitespace-nowrap text-dim font-tabular">{whenExactly(line.at)}</span>,
                        <LogLevel key="level" level={line.level} />,
                        <div key="message" className="min-w-64">
                          <LogText line={line} />
                        </div>,
                        <span key="agent" className="whitespace-nowrap text-dim">{line.agent}</span>,
                        <div key="run" className="w-48">
                          {run && (
                            <button
                              type="button"
                              onClick={() => onOpenRun(run.id)}
                              className="text-left text-acc cursor-pointer hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-acc [overflow-wrap:anywhere]"
                            >
                              {runName(run)}
                            </button>
                          )}
                          <div className="text-xs text-dim break-all">{line.person}</div>
                        </div>,
                      ],
                    }
                  })}
                />
              </div>
              <ShowMore
                shown={data.logs.length}
                total={data.total}
                most={MOST_ROWS}
                onMore={() => setLimit(Math.min(data.logs.length + PAGE, MOST_ROWS))}
              />
            </>
          )}
        </div>
      )}
    </div>
  )
}
