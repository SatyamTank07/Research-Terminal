import { useCallback, useEffect, useState } from 'react'
import { onLoginNeeded } from '@/shared/services/apiClient'
import type { UserProfile } from '@/shared/types/user'
import { getLoggedInUser, logOut as endLogin } from '../authService'

export type AuthState =
  | { status: 'checking' }
  | { status: 'unreachable' }
  | { status: 'logged-out'; expired: boolean }
  | { status: 'logged-in'; user: UserProfile }

export function useAuth() {
  const [auth, setAuth] = useState<AuthState>({ status: 'checking' })

  const check = useCallback(async () => {
    setAuth({ status: 'checking' })
    try {
      const user = await getLoggedInUser()
      setAuth(user ? { status: 'logged-in', user } : { status: 'logged-out', expired: false })
    } catch {
      setAuth({ status: 'unreachable' })
    }
  }, [])

  useEffect(() => {
    check()
  }, [check])

  // Any call can find that the login has ended (expired, reset or switched off)
  useEffect(
    () =>
      onLoginNeeded(() =>
        setAuth((current) => (current.status === 'logged-in' ? { status: 'logged-out', expired: true } : current))
      ),
    []
  )

  const logOut = useCallback(async () => {
    try {
      await endLogin()
    } catch (err) {
      // The cookie is still valid: showing the login page would only look like a log-out
      console.error('Failed to log out:', err)
      window.alert('Could not log out: the backend did not answer. Please try again.')
      return
    }
    // The open chat belongs to this user; the next one starts without it
    window.history.replaceState({}, '', window.location.pathname)
    setAuth({ status: 'logged-out', expired: false })
  }, [])

  const logInAs = useCallback((user: UserProfile) => setAuth({ status: 'logged-in', user }), [])

  return { auth, check, logInAs, logOut }
}
