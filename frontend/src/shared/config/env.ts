/** The app that `research-terminal` runs on one person's computer: one account, and the backend serves this page. */
export const IS_LOCAL_APP = import.meta.env.VITE_LOCAL_APP === 'true'

/** Empty in the local app: it calls the address the page was opened from, whatever port that got. */
export const API_BASE_URL = IS_LOCAL_APP ? '' : import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
