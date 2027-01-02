import { request } from './apiClient'
import type { HealthCheckResponse } from '@/shared/types/common'

export async function checkBackendHealth(): Promise<HealthCheckResponse> {
  try {
    await request('/health') // not '/': in the local app that is this page
    return { ok: true }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Connection failed'
    return { ok: false, message }
  }
}
