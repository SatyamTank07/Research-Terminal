import { Fragment, useCallback, useEffect, useState, type FormEvent } from 'react'
import { X } from 'lucide-react'
import { Button } from '@/shared/ui/button'
import { Input } from '@/shared/ui/input'
import {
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

interface AdminPageProps {
  onClose: () => void
}

export function AdminPage({ onClose }: AdminPageProps) {
  const [users, setUsers] = useState<ManagedUser[] | null>(null)
  const [email, setEmail] = useState('')
  const [fullName, setFullName] = useState('')
  const [notice, setNotice] = useState<Notice | null>(null)
  const [isBusy, setIsBusy] = useState(false)
  const [keyFor, setKeyFor] = useState<number | null>(null)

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

  const saveKey = async (user: ManagedUser, key: string) => {
    const saved = await run(async () => {
      await setGatewayKey(user.id, key)
      return `${user.email} now runs on the key ending in ${key.trim().slice(-4)}.`
    })
    if (saved) setKeyFor(null)
  }

  const removeKey = async (user: ManagedUser) => {
    if (!window.confirm(`Remove the AI key of ${user.email}?\n\nThey cannot start chats, reports or uploads until you set a new one.`)) return
    const removed = await run(async () => {
      await removeGatewayKey(user.id)
      return `${user.email} has no AI key now. Delete the key on the AI Gateway dashboard too.`
    })
    if (removed) setKeyFor(null)
  }

  return (
    <section className="flex-1 overflow-y-auto p-4 sm:p-6" aria-label="Users">
      <div className="max-w-5xl mx-auto">
        <div className="flex items-start justify-between gap-4 mb-5">
          <div>
            <h2 className="text-base font-semibold text-fg-strong">Users</h2>
            <p className="mt-1 text-sm text-dim">Only people listed here can log in.</p>
          </div>
          <Button variant="ghost" size="sm" onClick={onClose} title="Back to research">
            <X className="w-4 h-4 mr-1.5" />
            Close
          </Button>
        </div>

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
                  <th className="px-4 py-2.5 font-medium text-right">Spent</th>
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
                      <td className="px-4 py-3 whitespace-nowrap">
                        {user.role === 'admin' ? (
                          <span className="text-dim">From .env</span>
                        ) : (
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={isBusy}
                            aria-expanded={keyFor === user.id}
                            onClick={() => setKeyFor(keyFor === user.id ? null : user.id)}
                          >
                            {user.gateway_key_last4 ? `…${user.gateway_key_last4}` : 'Set key'}
                          </Button>
                        )}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-right text-fg font-tabular">{dollars(user.spent_usd)}</td>
                      <td className="px-4 py-3">
                        {user.role !== 'admin' && user.email && (
                          <div className="flex justify-end gap-2">
                            {user.has_password && (
                              <Button variant="outline" size="sm" disabled={isBusy} onClick={() => reset(user)}>
                                Reset password
                              </Button>
                            )}
                            <Button
                              variant={user.is_active ? 'destructive' : 'outline'}
                              size="sm"
                              disabled={isBusy}
                              onClick={() => toggle(user)}
                            >
                              {user.is_active ? 'Switch off' : 'Switch on'}
                            </Button>
                          </div>
                        )}
                      </td>
                    </tr>
                    {keyFor === user.id && (
                      <tr className="bg-panel">
                        <td colSpan={6} className="px-4 pb-4 pt-1">
                          <KeyForm user={user} isBusy={isBusy} onSave={saveKey} onRemove={removeKey} onCancel={() => setKeyFor(null)} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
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

interface KeyFormProps {
  user: ManagedUser
  isBusy: boolean
  onSave: (user: ManagedUser, key: string) => void
  onRemove: (user: ManagedUser) => void
  onCancel: () => void
}

function KeyForm({ user, isBusy, onSave, onRemove, onCancel }: KeyFormProps) {
  const [key, setKey] = useState('')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    onSave(user, key)
  }
  return (
    // On a phone the table is wider than the screen: the form stays in view while the table scrolls.
    <form onSubmit={submit} className="sticky left-4 max-w-[calc(100vw-4rem)] flex flex-wrap items-end gap-3">
      <label className="flex-1 min-w-[240px]">
        <span className="block mb-1.5 text-xs text-dim">
          Create a key with a budget on the AI Gateway dashboard and paste it here.
          {user.gateway_key_last4 && ' It replaces the current one.'}
        </span>
        <Input
          type="password"
          required
          autoFocus
          autoComplete="off"
          placeholder="vck_…"
          aria-label={`AI key of ${user.email}`}
          value={key}
          onChange={(e) => setKey(e.target.value)}
        />
      </label>
      <Button type="submit" size="sm" disabled={isBusy}>
        Save key
      </Button>
      {user.gateway_key_last4 && (
        <Button type="button" variant="destructive" size="sm" disabled={isBusy} onClick={() => onRemove(user)}>
          Remove key
        </Button>
      )}
      <Button type="button" variant="ghost" size="sm" onClick={onCancel}>
        Cancel
      </Button>
    </form>
  )
}

/** A report costs a few cents, so a smaller amount is named instead of being rounded to nothing. */
function dollars(amount: number): string {
  return amount > 0 && amount < 0.01 ? 'under $0.01' : `$${amount.toFixed(2)}`
}
