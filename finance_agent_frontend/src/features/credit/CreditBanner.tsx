import { dollars } from '@/shared/lib/utils'
import type { Credit } from '@/shared/types/credit'

/** Shown above the command bar when the credit runs low or nothing new can be started. */
export function CreditBanner({ credit }: { credit: Credit | null }) {
  if (!credit || credit.state === 'fine') return null
  const isLow = credit.state === 'low'
  const text = {
    low: `You have ${dollars(credit.left_usd)} of credit left. Ask the admin to add more.`,
    used_up: 'Your credit is used up. Ask the admin to add more. You can still read your chats and reports.',
    none: 'You have no credit yet. Ask the admin to add some before you start.',
  }[credit.state]
  return (
    <div className="w-full max-w-[880px] mx-auto px-3 sm:px-5 pt-2 shrink-0">
      <p
        role="status"
        className={`text-sm rounded-xs px-3 py-2 border ${
          isLow ? 'text-acc bg-acc-bg border-acc-dim' : 'text-neg bg-neg-bg border-neg-dim'
        }`}
      >
        {text}
      </p>
    </div>
  )
}
