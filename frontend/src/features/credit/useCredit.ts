import { useCallback, useEffect, useState } from 'react'
import { request } from '@/shared/services/apiClient'
import type { Credit } from '@/shared/types/credit'

/** The logged-in person's own credit; null until it is known, and for the admin, who has no limit. */
export function useCredit() {
  const [credit, setCredit] = useState<Credit | null>(null)

  const refreshCredit = useCallback(async () => {
    try {
      setCredit(await request<Credit | null>('/user/credit'))
    } catch (err) {
      // The backend checks the credit itself before every chat: the last known amount may stay on screen
      console.error('Failed to load the credit:', err)
    }
  }, [])

  // The admin may have added credit while this tab was in the background
  useEffect(() => {
    window.addEventListener('focus', refreshCredit)
    return () => window.removeEventListener('focus', refreshCredit)
  }, [refreshCredit])

  return { credit, refreshCredit }
}
