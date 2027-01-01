export interface Credit {
  /** Everything the admin added, in dollars. */
  credit_usd: number
  /** Can be slightly below zero: a report that is running when the credit ends still finishes. */
  left_usd: number
  /** `low` from 80% used since the latest top-up; with `none` and `used_up` nothing new can be started. */
  state: 'none' | 'fine' | 'low' | 'used_up'
}
