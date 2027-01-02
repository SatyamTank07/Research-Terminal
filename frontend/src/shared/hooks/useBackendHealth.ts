import { useState, useEffect, useCallback } from 'react'
import type { BackendStatus } from '@/shared/types/common'
import { checkBackendHealth } from '@/shared/services/healthService'

export function useBackendHealth() {
  const [status, setStatus] = useState<BackendStatus>('checking')
  const [statusMessage, setStatusMessage] = useState<string>('Checking backend...')

  const verifyHealth = useCallback(async () => {
    setStatus('checking')
    const res = await checkBackendHealth()

    if (res.ok) {
      setStatus('online')
      setStatusMessage(res.message || 'Connected to FastAPI backend')
    } else {
      setStatus('offline')
      setStatusMessage(res.message || 'Backend unreachable')
    }
  }, [])

  useEffect(() => {
    verifyHealth()
    const interval = setInterval(verifyHealth, 30000)
    return () => clearInterval(interval)
  }, [verifyHealth])

  return {
    status,
    statusMessage,
    verifyHealth,
    setStatus,
  }
}
