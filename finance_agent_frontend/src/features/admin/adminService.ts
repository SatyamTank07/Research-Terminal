import { request } from '@/shared/services/apiClient'
import type { UserProfile } from '@/shared/types/user'

export interface ManagedUser extends UserProfile {
  has_password: boolean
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
