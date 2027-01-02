import { Fragment, useCallback, useEffect, useState, type FormEvent } from 'react'
import { X } from 'lucide-react'
import { Button } from '@/shared/ui/button'
import { Input } from '@/shared/ui/input'
import { IS_LOCAL_APP } from '@/shared/config/env'
import { dollars } from '@/shared/lib/utils'
import { ActivityTab } from './ActivityTab'
import { LogsTab } from './LogsTab'
import { PersonPanel } from './PersonPanel'
import { UsageTab } from './UsageTab'
import {
  addCredit,
  addUser,
  getUsers,
  removeGatewayKey,
  resetPassword,
  setGatewayKey,
  switchUser,
  type ManagedUser,
} from './adminService'

interface Notice {
  text: string
  isError: boolean
}

type Tab = 'Users' | 'Usage' | 'Activity' | 'Logs'
// The local app has one person, who pays with their own key: nobody to add, no credit to give
const TABS: Tab[] = IS_LOCAL_APP ? ['Usage', 'Activity', 'Logs'] : ['Users', 'Usage', 'Activity', 'Logs']

interface AdminPageProps {
  onClose: () => void
}

export function AdminPage({ onClose }: AdminPageProps) {
  const [tab, setTab] = useState<Tab>(TABS[0])
  const [users, setUsers] = useState<ManagedUser[] | null>(null)
  const [email, setEmail] = useState('')
  const [fullName, setFullName] = useState('')
  const [notice, setNotice] = useState<Notice | null>(null)
  const [isBusy, setIsBusy] = useState(false)
  const [openId, setOpenId] = useState<number | null>(null)
  const [runId, setRunId] = useState<string | null>(null)

  /** Runs one change, then shows its result and the list as the backend now has it. */
  const run = useCallback(async (change: () => Promise<string | null>): Promise<boolean> => {
    setIsBusy(true)
    setNotice(null)
    try {
      const done = await change()
      setUsers(await getUsers())
      if (done) setNotice({ text: done, isError: false })
      return true
    } catch (err) {
      const text = err instanceof Error && !(err instanceof TypeError) ? err.message : 'The backend did not answer. Try again.'
      setNotice({ text, isError: true })
      return false
    } finally {
      setIsBusy(false)
    }
  }, [])

  useEffect(() => {
    run(async () => null)
  }, [run])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const added = await run(async () => {
      const user = await addUser(email.trim(), fullName.trim())
      return `Added ${user.email}. Tell them to open ${window.location.origin} and choose "First time here?".`
    })
    if (added) {
      setEmail('')
      setFullName('')
    }
  }

  const reset = (user: ManagedUser) => {
    if (!window.confirm(`Reset the password of ${user.email}?\n\nThey are logged out and must set a new password.`)) return
    run(async () => {
      await resetPassword(user.id)
      return `${user.email} must set a new password under "First time here?".`
    })
  }

  const toggle = (user: ManagedUser) => {
    if (user.is_active && !window.confirm(`Switch off ${user.email}?\n\nThey are logged out and cannot log in. Their chats are kept.`)) return
    run(async () => {
      await switchUser(user.id, !user.is_active)
      return `${user.email} is switched ${user.is_active ? 'off' : 'on'}.`
    })
  }

  const saveKey = (user: ManagedUser, key: string) => {
    run(async () => {
      await setGatewayKey(user.id, key)
      return `${user.email} now runs on the key ending in ${key.trim().slice(-4)}.`
    })
  }

  const removeKey = (user: ManagedUser) => {
    if (!window.confirm(`Remove the AI key of ${user.email}?\n\nThey cannot start chats, reports or uploads until you set a new one.`)) return
    run(async () => {
      await removeGatewayKey(user.id)
      return `${user.email} has no AI key now. Delete the key on the AI Gateway dashboard too.`
    })
  }

  const topUp = (user: ManagedUser, amount: number, note: string) =>
    run(async () => {
      const { credit, gateway_key_last4 } = await addCredit(user.id, amount, note)
      const change = amount < 0 ? `Took back ${dollars(-amount)} from` : `Added ${dollars(amount)} for`
      const limit = amount < 0 ? `Lower the limit of their key on the AI Gateway dashboard by ${dollars(-amount)}` : `Raise the limit of their key on the AI Gateway dashboard by ${dollars(amount)}`
      return `${change} ${user.email}: ${dollars(credit?.left_usd ?? 0)} left. ${gateway_key_last4 ? limit : 'Now set their AI key'}.`
    })

  return (
    <section className="flex-1 overflow-y-auto p-4 sm:p-6" aria-label={tab}>
      <div className="max-w-6xl mx-auto">
        <div className="flex items-end gap-6 mb-5 border-b border-line">
          <div role="tablist" aria-label="Admin" className="flex gap-6">
            {TABS.map((name) => (
              <button
                key={name}
                type="button"
                role="tab"
                aria-selected={tab === name}
                onClick={() => {
                  setTab(name)
                  setRunId(null)
                }}
                className={`-mb-px pb-2.5 text-base cursor-pointer ${
                  tab === name ? 'font-semibold text-fg-strong shadow-[inset_0_-2px_0_var(--color-acc)]' : 'text-dim hover:text-fg'
                }`}
              >
                {name}
              </button>
            ))}
          </div>
          <Button variant="ghost" size="sm" className="ml-auto mb-1" onClick={onClose} title="Back to research">
            <X className="w-4 h-4 mr-1.5" />
            Close
          </Button>
        </div>

        {tab === 'Usage' ? (
          <UsageTab users={users ?? []} />
        ) : tab === 'Activity' ? (
          <ActivityTab users={users ?? []} runId={runId} onOpen={setRunId} />
        ) : tab === 'Logs' ? (
          <LogsTab
            users={users ?? []}
            onOpenRun={(id) => {
              setTab('Activity')
              setRunId(id)
            }}
          />
        ) : (
          <>
            <p className="mb-5 text-sm text-dim">Only people listed here can log in.</p>

            <form onSubmit={submit} className="flex flex-wrap items-end gap-3 mb-5 p-4 border border-line bg-panel">
              <label className="flex-1 min-w-[200px]">
                <span className="block mb-1.5 font-mono text-[11px] text-dim">Email</span>
                <Input type="email" required maxLength={120} value={email} onChange={(e) => setEmail(e.target.value)} />
              </label>
              <label className="flex-1 min-w-[160px]">
                <span className="block mb-1.5 font-mono text-[11px] text-dim">Name (optional)</span>
                <Input maxLength={100} value={fullName} onChange={(e) => setFullName(e.target.value)} />
              </label>
              <Button type="submit" disabled={isBusy}>
                ADD PERSON
              </Button>
            </form>

            {notice && (
              <p
                role={notice.isError ? 'alert' : 'status'}
                className={`mb-5 text-sm rounded-xs px-3 py-2 border ${
                  notice.isError ? 'text-neg bg-neg-bg border-neg-dim' : 'text-fg bg-raised border-line-strong'
                }`}
              >
                {notice.text}
              </p>
            )}

            {users && (
              <div className="overflow-x-auto border border-line">
                <table className="w-full text-sm text-left">
                  <thead className="font-mono text-[11px] text-dim bg-surface">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Person</th>
                      <th className="px-4 py-2.5 font-medium">Status</th>
                      <th className="px-4 py-2.5 font-medium">Added</th>
                      <th className="px-4 py-2.5 font-medium">AI key</th>
                      <th className="px-4 py-2.5 font-medium text-right">Credit</th>
                      <th className="px-4 py-2.5 font-medium text-right">Spent</th>
                      <th className="px-4 py-2.5 font-medium text-right">Left</th>
                      <th className="px-4 py-2.5 font-medium">
                        <span className="sr-only">Actions</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {users.map((user) => (
                      <Fragment key={user.id}>
                        <tr className="border-t border-line">
                          <td className="px-4 py-3">
                            <div className="text-fg-strong whitespace-nowrap">{user.email || user.username}</div>
                            {user.full_name && <div className="text-xs text-dim">{user.full_name}</div>}
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap">
                            <Status user={user} />
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap text-dim font-tabular">
                            {new Date(user.created_at).toLocaleDateString()}
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap text-dim">
                            {user.role === 'admin' ? 'From .env' : user.gateway_key_last4 ? `…${user.gateway_key_last4}` : 'No key'}
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap text-right text-fg font-tabular">
                            {user.credit ? dollars(user.credit.credit_usd) : ''}
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap text-right text-fg font-tabular">{dollars(user.spent_usd)}</td>
                          <td className="px-4 py-3 whitespace-nowrap text-right font-tabular">
                            <Left user={user} />
                          </td>
                          <td className="px-4 py-3 text-right">
                            {user.role !== 'admin' && user.email && (
                              <Button
                                variant="outline"
                                size="sm"
                                disabled={isBusy}
                                aria-expanded={openId === user.id}
                                onClick={() => setOpenId(openId === user.id ? null : user.id)}
                              >
                                Manage
                              </Button>
                            )}
                          </td>
                        </tr>
                        {openId === user.id && (
                          <tr className="bg-panel">
                            <td colSpan={8} className="px-4 pb-4 pt-2">
                              <PersonPanel
                                user={user}
                                isBusy={isBusy}
                                onSaveKey={saveKey}
                                onRemoveKey={removeKey}
                                onAddCredit={topUp}
                                onResetPassword={reset}
                                onToggle={toggle}
                                onClose={() => setOpenId(null)}
                              />
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  )
}

function Status({ user }: { user: ManagedUser }) {
  if (!user.is_active) return <span className="text-neg">Switched off</span>
  if (user.role === 'admin') return <span className="text-acc">Admin</span>
  if (!user.has_password) return <span className="text-dim">Has not logged in yet</span>
  return <span className="text-pos">Active</span>
}

function Left({ user: { credit } }: { user: ManagedUser }) {
  if (!credit) return <span className="text-dim">No limit</span>
  if (credit.state === 'none') return <span className="text-dim">No credit</span>
  const mark = { fine: null, low: 'Low', used_up: 'Used up' }[credit.state]
  const color = { fine: 'text-fg', low: 'text-acc', used_up: 'text-neg' }[credit.state]
  return (
    <span className={color}>
      {dollars(credit.left_usd)}
      {mark && <span className="block text-xs">{mark}</span>}
    </span>
  )
}
