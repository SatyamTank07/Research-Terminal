import { IS_LOCAL_APP } from '@/shared/config/env'
import { Button } from '@/shared/ui/button'
import type { ManagedUser } from './adminService'

/** The look of a drop-down list. */
export const SELECT = 'h-8 px-2 max-w-full text-sm text-fg bg-raised border border-line-strong rounded-xs'

interface SegmentsProps<T> {
  label: string
  options: { value: T; name: string }[]
  value: T
  onChoose: (value: T) => void
}

/** A few choices side by side, one of them chosen. */
export function Segments<T extends string | number>({ label, options, value, onChoose }: SegmentsProps<T>) {
  return (
    <div role="group" aria-label={label} className="flex border border-line-strong rounded-xs">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={option.value === value}
          onClick={() => onChoose(option.value)}
          className={`h-8 px-3 text-sm cursor-pointer border-r border-line-strong last:border-r-0 ${
            option.value === value ? 'bg-raised text-fg-strong' : 'text-dim hover:text-fg'
          }`}
        >
          {option.name}
        </button>
      ))}
    </div>
  )
}

interface PersonSelectProps {
  users: ManagedUser[]
  /** Null for everyone. */
  userId: number | null
  onChoose: (userId: number | null) => void
}

export function PersonSelect({ users, userId, onChoose }: PersonSelectProps) {
  if (IS_LOCAL_APP) return null
  return (
    <select
      aria-label="Person"
      value={userId ?? ''}
      onChange={(e) => onChoose(e.target.value ? Number(e.target.value) : null)}
      className={`${SELECT} w-60`}
    >
      <option value="">Everyone</option>
      {users.map((user) => (
        <option key={user.id} value={user.id}>
          {user.email || user.username}
        </option>
      ))}
    </select>
  )
}

interface ShowMoreProps {
  shown: number
  total: number
  /** The most that the backend returns at once. */
  most?: number
  onMore: () => void
}

/** How much of a list is on screen, with a button for the next part. */
export function ShowMore({ shown, total, most = Infinity, onMore }: ShowMoreProps) {
  return (
    <div className="mt-3 flex items-center gap-3 text-xs text-dim">
      <span>
        {shown.toLocaleString()} of {total.toLocaleString()}
      </span>
      {shown < Math.min(total, most) && (
        <Button variant="outline" size="sm" onClick={onMore}>
          Show more
        </Button>
      )}
    </div>
  )
}
