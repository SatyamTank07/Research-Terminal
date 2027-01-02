import { useState, type FormEvent } from 'react'
import { TrendingUp } from 'lucide-react'
import { Button } from '@/shared/ui/button'
import { Input } from '@/shared/ui/input'
import { IS_LOCAL_APP } from '@/shared/config/env'
import type { UserProfile } from '@/shared/types/user'
import { FORMS, type FormName } from './forms'

const MIN_PASSWORD_LENGTH = 10 // the backend's rule (services/auth_service.py)

interface LoginPageProps {
  /** The person was logged in and the login ended by itself. */
  expired: boolean
  /** The local app has no account yet: this page makes it. */
  isNew: boolean
  onLoggedIn: (user: UserProfile) => void
}

export function LoginPage({ expired, isNew, onLoggedIn }: LoginPageProps) {
  const [formName, setFormName] = useState<FormName>(isNew ? 'create-account' : IS_LOCAL_APP ? 'local-log-in' : 'log-in')
  const form = FORMS[formName]
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [repeated, setRepeated] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [isSending, setIsSending] = useState(false)

  const switchForm = () => {
    setFormName((prev) => (prev === 'log-in' ? 'first-password' : 'log-in'))
    setPassword('')
    setRepeated('')
    setError(null)
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (form.setsPassword && password.length < MIN_PASSWORD_LENGTH) {
      setError(`Use at least ${MIN_PASSWORD_LENGTH} characters.`)
      return
    }
    if (form.setsPassword && password !== repeated) {
      setError('The two passwords differ.')
      return
    }
    setError(null)
    setIsSending(true)
    try {
      onLoggedIn(await form.send(email, password))
    } catch (err) {
      // fetch throws a TypeError when the backend does not answer
      setError(err instanceof Error && !(err instanceof TypeError) ? err.message : 'The backend did not answer. Try again.')
      setIsSending(false)
    }
  }

  return (
    <main className="min-h-screen bg-canvas text-fg flex items-center justify-center p-4">
      <div className="w-full max-w-sm border border-line border-t-2 border-t-acc bg-surface p-6">
        <div className="flex items-center gap-2.5 mb-6">
          <div className="w-7 h-7 rounded-xs bg-acc text-black flex items-center justify-center shrink-0">
            <TrendingUp className="w-4 h-4 stroke-[2.4]" />
          </div>
          <h1 className="font-mono text-[13px] font-semibold tracking-[0.12em] text-fg-strong">RESEARCH TERMINAL</h1>
        </div>

        <h2 className="text-base font-semibold text-fg-strong">{form.title}</h2>
        <p className="mt-1 mb-5 text-sm text-dim">
          {expired && !form.setsPassword ? 'Your login has ended. Please log in again.' : form.text}
        </p>

        <form onSubmit={submit} className="space-y-4">
          <Field label="Email" type="email" autoComplete="username" value={email} onChange={setEmail} autoFocus />
          <Field
            label={form.setsPassword ? `New password (${MIN_PASSWORD_LENGTH}+ characters)` : 'Password'}
            type="password"
            autoComplete={form.setsPassword ? 'new-password' : 'current-password'}
            value={password}
            onChange={setPassword}
          />
          {form.setsPassword && (
            <Field
              label="New password again"
              type="password"
              autoComplete="new-password"
              value={repeated}
              onChange={setRepeated}
            />
          )}

          {error && (
            <p role="alert" className="text-sm text-neg bg-neg-bg border border-neg-dim rounded-xs px-3 py-2">
              {error}
            </p>
          )}

          <Button type="submit" className="w-full" disabled={isSending}>
            {isSending ? 'PLEASE WAIT' : form.button}
          </Button>
        </form>

        {!IS_LOCAL_APP && (
          <Button variant="link" size="sm" onClick={switchForm} className="mt-4 px-0" disabled={isSending}>
            {form.setsPassword ? 'Already have a password? Log in' : 'First time here? Set your password'}
          </Button>
        )}
        {formName === 'local-log-in' && (
          <p className="mt-4 text-sm text-dim">
            Forgot your password? Run <code className="font-mono text-fg">research-terminal password</code> in a new
            terminal window, then reload this page.
          </p>
        )}
      </div>
    </main>
  )
}

interface FieldProps {
  label: string
  type: 'email' | 'password'
  autoComplete: string
  value: string
  onChange: (value: string) => void
  autoFocus?: boolean
}

function Field({ label, onChange, ...input }: FieldProps) {
  return (
    <label className="block">
      <span className="block mb-1.5 font-mono text-[11px] text-dim">{label}</span>
      <Input {...input} required onChange={(event) => onChange(event.target.value)} />
    </label>
  )
}
