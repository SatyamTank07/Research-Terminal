import { useCallback, useState } from 'react'
import { IS_LOCAL_APP } from '@/shared/config/env'
import { AdminTable } from './AdminTable'
import { getRuns, MOST_ROWS, type Shown } from './activityService'
import type { ManagedUser } from './adminService'
import { PersonSelect, Segments, ShowMore } from './filters'
import { duration, exact, when } from './format'
import { RunPage } from './RunPage'
import { StatusText } from './StatusText'
import { useLive } from './useLive'

const PAGE = 20
const EVERY = 3000

interface ActivityTabProps {
  users: ManagedUser[]
  /** The run that is open; null for the list. */
  runId: string | null
  onOpen: (runId: string | null) => void
}

/** What the app is doing and has done: the list of runs, or one of them. */
export function ActivityTab({ users, runId, onOpen }: ActivityTabProps) {
  const [show, setShow] = useState<Shown>('all')
  const [userId, setUserId] = useState<number | null>(null)
  const [limit, setLimit] = useState(PAGE)

  if (runId !== null) return <RunPage key={runId} id={runId} onBack={() => onOpen(null)} />
  return (
    <RunList
      users={users}
      show={show}
      userId={userId}
      limit={limit}
      onShow={(next) => {
        setShow(next)
        setLimit(PAGE)
      }}
      onPerson={(next) => {
        setUserId(next)
        setLimit(PAGE)
      }}
      onLimit={setLimit}
      onOpen={onOpen}
    />
  )
}

interface RunListProps {
  users: ManagedUser[]
  show: Shown
  userId: number | null
  limit: number
  onShow: (show: Shown) => void
  onPerson: (userId: number | null) => void
  onLimit: (limit: number) => void
  onOpen: (runId: string) => void
}

const EMPTY: Record<Shown, string> = {
  all: 'No runs yet. Chats and uploads show up here as soon as they start.',
  running: 'Nothing is running right now.',
  problems: 'No run had a problem.',
}

function RunList({ users, show, userId, limit, onShow, onPerson, onLimit, onOpen }: RunListProps) {
  const load = useCallback(() => getRuns(show, userId, limit), [show, userId, limit])
  const { data, isOld, failed } = useLive(load, EVERY)

  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 mb-5">
        <Segments<Shown>
          label="Runs"
          options={[
            { value: 'all', name: 'All' },
            { value: 'running', name: data ? `Running (${data.running})` : 'Running' },
            { value: 'problems', name: 'Problems' },
          ]}
          value={show}
          onChoose={onShow}
        />
        <PersonSelect users={users} userId={userId} onChoose={onPerson} />
        <span className="sm:ml-auto text-sm text-dim">Updates by itself</span>
      </div>

      {failed && (
        <p role="alert" className="mb-5 text-sm rounded-xs px-3 py-2 border text-neg bg-neg-bg border-neg-dim">
          The runs could not be loaded. Trying again every few seconds.
        </p>
      )}

      {data && (
        <div className={isOld ? 'opacity-50' : ''} aria-busy={isOld}>
          {data.runs.length === 0 ? (
            <p className="text-sm text-dim">{EMPTY[show]}</p>
          ) : (
            <>
              <div className="px-4 border border-line bg-panel">
                <AdminTable
                  head={['Started', ...(IS_LOCAL_APP ? [] : ['Person']), 'What', 'Status', 'Time', 'Cost']}
                  textColumns={IS_LOCAL_APP ? 3 : 4}
                  rows={data.runs.map((run) => ({
                    key: run.id,
                    onOpen: () => onOpen(run.id),
                    cells: [
                      <span key="started" className="whitespace-nowrap text-dim font-tabular">{when(run.started_at)}</span>,
                      ...(IS_LOCAL_APP ? [] : [run.person]),
                      <div key="what">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            onOpen(run.id)
                          }}
                          className="whitespace-nowrap text-fg-strong cursor-pointer hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-acc"
                        >
                          {run.type}
                        </button>
                        <div className="text-xs text-dim break-all">{run.ticker ?? run.file_name}</div>
                      </div>,
                      <div key="status">
                        <span className="whitespace-nowrap">
                          <StatusText run={run} />
                        </span>
                        {run.working.length > 0 && <div className="text-xs text-dim">{run.working.join(', ')}</div>}
                      </div>,
                      run.seconds === null ? '' : duration(run.seconds),
                      exact(run.cost_usd),
                    ],
                  }))}
                />
              </div>
              <ShowMore
                shown={data.runs.length}
                total={data.total}
                most={MOST_ROWS}
                onMore={() => onLimit(Math.min(data.runs.length + PAGE, MOST_ROWS))}
              />
            </>
          )}
        </div>
      )}
    </div>
  )
}
