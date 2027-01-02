import { useEffect, useState } from 'react'

interface Live<T> {
  data: T | null
  /** The data on screen still belongs to the filters chosen before. */
  isOld: boolean
  /** The last try failed; the next one follows by itself. */
  failed: boolean
}

/**
 * Loads something, and again every `every` milliseconds while the page is visible and `isLive` says that it may still
 * change. `load` must keep its identity (useCallback): a new one starts over.
 */
export function useLive<T>(load: () => Promise<T>, every: number, isLive?: (data: T) => boolean): Live<T> {
  const [loaded, setLoaded] = useState<{ data: T; by: () => Promise<T> } | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let isCurrent = true
    let timer: ReturnType<typeof setTimeout>

    const refresh = async () => {
      try {
        const data = await load()
        if (!isCurrent) return
        setLoaded({ data, by: load })
        setFailed(false)
        if (isLive && !isLive(data)) return
      } catch {
        if (!isCurrent) return
        setFailed(true)
      }
      wait()
    }
    const wait = () => {
      timer = setTimeout(() => (document.hidden ? wait() : refresh()), every)
    }

    refresh()
    return () => {
      isCurrent = false
      clearTimeout(timer)
    }
  }, [load, every, isLive])

  return { data: loaded?.data ?? null, isOld: loaded !== null && loaded.by !== load, failed }
}
