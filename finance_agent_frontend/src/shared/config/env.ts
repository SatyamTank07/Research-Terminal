const configured = import.meta.env.VITE_API_BASE_URL

/** Empty for 'same-origin' (the local app): the backend serves this page, whatever port it got. */
export const API_BASE_URL = configured === 'same-origin' ? '' : configured || 'http://localhost:8000'
