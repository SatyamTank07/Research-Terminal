import { API_BASE_URL } from '@/shared/config/env'

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

type Listener = () => void
const loginNeededListeners = new Set<Listener>()

/** Calls `listener` whenever the backend answers that nobody is logged in. Returns the function that stops it. */
export function onLoginNeeded(listener: Listener): () => void {
  loginNeededListeners.add(listener)
  return () => {
    loginNeededListeners.delete(listener)
  }
}

/** `fetch` for every backend call: sends the login cookie and notices when the login has ended. */
export async function apiFetch(url: string, options: RequestInit = {}): Promise<Response> {
  const response = await fetch(url, { ...options, credentials: 'include' })
  if (response.status === 401) loginNeededListeners.forEach((listener) => listener())
  return response
}

export async function request<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = endpoint.startsWith('http')
    ? endpoint
    : `${API_BASE_URL}${endpoint.startsWith('/') ? '' : '/'}${endpoint}`

  const headers: Record<string, string> = {
    Accept: 'application/json',
    ...(options.headers as Record<string, string>),
  }

  if (options.body && typeof options.body === 'string' && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json'
  }

  const res = await apiFetch(url, {
    ...options,
    headers,
  })

  if (!res.ok) {
    let errorDetail = `Request failed (${res.status})`
    try {
      const errorJson = await res.json()
      if (errorJson.detail) {
        errorDetail =
          typeof errorJson.detail === 'string'
            ? errorJson.detail
            : JSON.stringify(errorJson.detail)
      } else if (errorJson.message) {
        errorDetail = errorJson.message
      }
    } catch {
      // Non-JSON response body
    }
    throw new ApiError(errorDetail, res.status)
  }

  // Handle empty responses (e.g., 204 No Content)
  if (res.status === 204) {
    return {} as T
  }

  return (await res.json()) as T
}
