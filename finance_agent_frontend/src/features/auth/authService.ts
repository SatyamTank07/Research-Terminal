import { ApiError, request } from '@/shared/services/apiClient'
import type { UserProfile } from '@/shared/types/user'

const withCredentials = (email: string, password: string): RequestInit => ({
  method: 'POST',
  body: JSON.stringify({ email, password }),
})

export function logIn(email: string, password: string): Promise<UserProfile> {
  return request<UserProfile>('/auth/login', withCredentials(email, password))
}

/** Sets the password of an email the admin added, and logs in. Works once per email. */
export function setFirstPassword(email: string, password: string): Promise<UserProfile> {
  return request<UserProfile>('/auth/first-password', withCredentials(email, password))
}

/** The local app only: whether its one account has been made. */
export async function hasLocalAccount(): Promise<boolean> {
  return (await request<{ exists: boolean }>('/local/account')).exists
}

/** The local app only: makes its one account, and logs in. */
export function createAccount(email: string, password: string): Promise<UserProfile> {
  return request<UserProfile>('/local/account', withCredentials(email, password))
}

export function logOut(): Promise<void> {
  return request<void>('/auth/logout', { method: 'POST' })
}

/** The logged-in user, or null when nobody is. Throws when the backend cannot be reached. */
export async function getLoggedInUser(): Promise<UserProfile | null> {
  try {
    return await request<UserProfile>('/user/me')
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) return null
    throw err
  }
}
