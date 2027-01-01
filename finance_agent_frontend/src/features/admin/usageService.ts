import { request } from '@/shared/services/apiClient'

/** One row of a breakdown. A run is one chat message or one upload, with all its AI calls. */
export interface UsageRow {
  name: string
  cost_usd: number
  runs: number
}

export interface PersonUsage extends UsageRow {
  /** Null for people who were removed. */
  user_id: number | null
}

export interface DayUsage {
  /** YYYY-MM-DD on the reader's own clock. */
  day: string
  runs: number
  cost_usd: number
}

export interface Usage {
  totals: {
    spent_usd: number
    chats: number
    /** Null when no full report ran in the period. */
    average_full_report_usd: number | null
    people: number
  }
  days: DayUsage[]
  /** Always everybody, also when one person is chosen. */
  people: PersonUsage[]
  types: UsageRow[]
  agents: Omit<UsageRow, 'runs'>[]
  calls_without_cost: number
}

export interface UsageFilter {
  days: number
  /** Null for everyone. */
  userId: number | null
}

function query({ days, userId }: UsageFilter): string {
  const params = new URLSearchParams({
    days: String(days),
    time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
  })
  if (userId !== null) params.set('user_id', String(userId))
  return params.toString()
}

export function getUsage(filter: UsageFilter): Promise<Usage> {
  return request<Usage>(`/admin/usage?${query(filter)}`)
}
