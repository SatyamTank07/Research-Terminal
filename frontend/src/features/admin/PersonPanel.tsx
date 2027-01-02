import { useEffect, useState, type FormEvent } from 'react'
import { Button } from '@/shared/ui/button'
import { Input } from '@/shared/ui/input'
import { dollars } from '@/shared/lib/utils'
import { getCreditEntries, type CreditEntry, type ManagedUser } from './adminService'

/** The gateway's own limit sits slightly above the credit, so that a running report can finish. */
const GATEWAY_MARGIN = 0.5

interface PersonPanelProps {
  user: ManagedUser
  isBusy: boolean
  onSaveKey: (user: ManagedUser, key: string) => void
  onRemoveKey: (user: ManagedUser) => void
  onAddCredit: (user: ManagedUser, amount: number, note: string) => Promise<boolean>
  onResetPassword: (user: ManagedUser) => void
  onToggle: (user: ManagedUser) => void
  onClose: () => void
}

/** A person's credit, AI key and login, opened under their row. */
export function PersonPanel(props: PersonPanelProps) {
  const { user, isBusy, onSaveKey, onRemoveKey, onAddCredit, onResetPassword, onToggle, onClose } = props
  return (
    // On a phone the table is wider than the screen: the panel stays in view while the table scrolls.
    <div className="sticky left-4 max-w-[calc(100vw-4rem)] grid gap-6 lg:grid-cols-2">
      <CreditSection user={user} isBusy={isBusy} onAdd={onAddCredit} />
      <div>
        {/* A new key starts with an empty field */}
        <KeyForm key={user.gateway_key_last4} user={user} isBusy={isBusy} onSave={onSaveKey} onRemove={onRemoveKey} />
        <h3 className="mt-6 mb-1.5 text-sm font-medium text-fg-strong">Login</h3>
        <div className="flex flex-wrap gap-3">
          {user.has_password && (
            <Button variant="outline" size="sm" disabled={isBusy} onClick={() => onResetPassword(user)}>
              Reset password
            </Button>
          )}
          <Button
            variant={user.is_active ? 'destructive' : 'outline'}
            size="sm"
            disabled={isBusy}
            onClick={() => onToggle(user)}
          >
            {user.is_active ? 'Switch off' : 'Switch on'}
          </Button>
          <Button variant="ghost" size="sm" className="ml-auto" onClick={onClose}>
            Close panel
          </Button>
        </div>
      </div>
    </div>
  )
}

interface CreditSectionProps {
  user: ManagedUser
  isBusy: boolean
  onAdd: PersonPanelProps['onAddCredit']
}

function CreditSection({ user, isBusy, onAdd }: CreditSectionProps) {
  const [amount, setAmount] = useState('')
  const [note, setNote] = useState('')
  const [entries, setEntries] = useState<CreditEntry[] | null>(null)
  const [failed, setFailed] = useState(false)

  // Read again after every change of the total
  useEffect(() => {
    let isCurrent = true
    getCreditEntries(user.id)
      .then((loaded) => {
        if (!isCurrent) return
        setEntries(loaded)
        setFailed(false)
      })
      .catch(() => isCurrent && setFailed(true))
    return () => {
      isCurrent = false
    }
  }, [user.id, user.credit?.credit_usd])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (await onAdd(user, Number(amount), note.trim())) {
      setAmount('')
      setNote('')
    }
  }

  return (
    <div>
      <h3 className="mb-1.5 text-sm font-medium text-fg-strong">Credit</h3>
      <form onSubmit={submit} className="flex flex-wrap items-end gap-3">
        <label className="w-28">
          <span className="block mb-1.5 text-xs text-dim">Amount in $</span>
          <Input
            type="number"
            required
            autoFocus
            step="0.01"
            placeholder="10"
            aria-label={`Credit for ${user.email}`}
            value={amount}
            onChange={(e) => setAmount(e.target.value)}
          />
        </label>
        <label className="flex-1 min-w-[140px]">
          <span className="block mb-1.5 text-xs text-dim">Note (optional)</span>
          <Input maxLength={200} value={note} onChange={(e) => setNote(e.target.value)} />
        </label>
        <Button type="submit" size="sm" disabled={isBusy}>
          Add credit
        </Button>
      </form>
      <p className="mt-2 text-xs text-dim">To correct a mistake, add a minus amount.</p>
      {failed && <p role="alert" className="mt-3 text-sm text-neg">The list of top-ups could not be loaded.</p>}
      {!failed && entries && entries.length > 0 && (
        <ul aria-label="Top-ups" className="mt-3 max-h-48 overflow-y-auto border-t border-line text-sm">
          {entries.map((entry) => (
            <li key={entry.id} className="flex gap-4 py-1.5 border-b border-line">
              <span className="w-24 shrink-0 text-dim font-tabular">{new Date(entry.created_at).toLocaleDateString()}</span>
              <span className={`w-20 shrink-0 text-right font-tabular ${entry.amount_usd < 0 ? 'text-neg' : 'text-fg'}`}>
                {dollars(entry.amount_usd)}
              </span>
              <span className="min-w-0 break-words text-dim">{entry.note}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

interface KeyFormProps {
  user: ManagedUser
  isBusy: boolean
  onSave: (user: ManagedUser, key: string) => void
  onRemove: (user: ManagedUser) => void
}

function KeyForm({ user, isBusy, onSave, onRemove }: KeyFormProps) {
  const [key, setKey] = useState('')
  const left = user.credit?.left_usd ?? 0
  const submit = (event: FormEvent) => {
    event.preventDefault()
    onSave(user, key)
  }
  return (
    <form onSubmit={submit}>
      <h3 className="mb-1.5 text-sm font-medium text-fg-strong">AI key</h3>
      <p className="mb-2 text-xs text-dim">
        {left > 0
          ? `Create a key with a limit of ${dollars(left + GATEWAY_MARGIN)} that never resets on the AI Gateway dashboard, and paste it here.`
          : 'Add credit first: the limit of the key on the AI Gateway dashboard depends on it.'}
        {user.gateway_key_last4 && ` It replaces the one ending in ${user.gateway_key_last4}.`}
      </p>
      <div className="flex flex-wrap items-end gap-3">
        <Input
          type="password"
          required
          autoComplete="off"
          placeholder="vck_…"
          className="flex-1 min-w-[200px]"
          aria-label={`AI key of ${user.email}`}
          value={key}
          onChange={(e) => setKey(e.target.value)}
        />
        <Button type="submit" size="sm" disabled={isBusy}>
          Save key
        </Button>
        {user.gateway_key_last4 && (
          <Button type="button" variant="destructive" size="sm" disabled={isBusy} onClick={() => onRemove(user)}>
            Remove key
          </Button>
        )}
      </div>
    </form>
  )
}
