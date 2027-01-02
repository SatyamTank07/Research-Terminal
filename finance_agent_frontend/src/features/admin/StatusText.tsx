import type { ActivityRun } from './activityService'
import { plural } from './format'

/** How a run ended, in words. */
export function StatusText({ run }: { run: ActivityRun }) {
  const { status, warnings, missing_agents: missing } = run
  if (status === 'running') return <span className="text-acc">Running</span>
  if (status === 'failed') return <span className="text-neg">Failed</span>
  if (status === 'interrupted') return <span className="text-neg">Cut off by a restart</span>
  if (status === 'stopped') return <span className="text-dim">Page closed</span>
  if (!warnings && !missing) return <span className="text-pos">Finished</span>
  return (
    <span className="text-acc">
      Finished{missing > 0 && ` without ${plural(missing, 'agent')}`}
      {warnings > 0 && `, ${plural(warnings, 'warning')}`}
    </span>
  )
}
