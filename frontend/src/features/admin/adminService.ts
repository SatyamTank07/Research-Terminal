import { request } from '@/shared/services/apiClient'
import type { Credit } from '@/shared/types/credit'
import type { UserProfile } from '@/shared/types/user'

export interface ManagedUser extends UserProfile {
  has_password: boolean
  /** Last characters of the person's AI gateway key; null without one. The admin's calls use the key in .env. */
  gateway_key_last4: string | null
  spent_usd: number
  /** Null for the admin, whose calls are not limited. */
  credit: Credit | null
}

export interface CreditEntry {
  id: number
  amount_usd: number
  note: string | null
  created_at: string
}

export function getUsers(): Promise<ManagedUser[]> {
  return request<ManagedUser[]>('/admin/users')
}

export function addUser(email: string, fullName: string): Promise<ManagedUser> {
  return request<ManagedUser>('/admin/users', {
    method: 'POST',
    body: JSON.stringify({ email, full_name: fullName || null }),
  })
}

export function switchUser(id: number, isActive: boolean): Promise<ManagedUser> {
  return request<ManagedUser>(`/admin/users/${id}`, {
    method: 'PATCH',
    body: JSON.stringify({ is_active: isActive }),
  })
}

export function resetPassword(id: number): Promise<ManagedUser> {
  return request<ManagedUser>(`/admin/users/${id}/reset-password`, { method: 'POST' })
}

export function setGatewayKey(id: number, key: string): Promise<ManagedUser> {
  return request<ManagedUser>(`/admin/users/${id}/gateway-key`, { method: 'PUT', body: JSON.stringify({ key }) })
}

export function removeGatewayKey(id: number): Promise<ManagedUser> {
  return request<ManagedUser>(`/admin/users/${id}/gateway-key`, { method: 'DELETE' })
}

export function getCreditEntries(id: number): Promise<CreditEntry[]> {
  return request<CreditEntry[]>(`/admin/users/${id}/credit`)
}

export function addCredit(id: number, amount: number, note: string): Promise<ManagedUser> {
  return request<ManagedUser>(`/admin/users/${id}/credit`, {
    method: 'POST',
    body: JSON.stringify({ amount_usd: amount, note: note || null }),
  })
}
