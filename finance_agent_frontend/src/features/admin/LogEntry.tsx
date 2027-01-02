import type { LogLine } from './activityService'

export function LogLevel({ level }: { level: LogLine['level'] }) {
  return level === 'WARNING' ? <span className="text-acc">Warning</span> : <span className="text-neg">Error</span>
}

/** The text of a log line, with its error trace on demand. */
export function LogText({ line }: { line: LogLine }) {
  return (
    <div className="min-w-0">
      <div className="whitespace-pre-wrap [overflow-wrap:anywhere]">{line.message}</div>
      {line.trace && (
        <details className="mt-1">
          <summary className="text-xs text-dim cursor-pointer hover:text-fg">Error trace</summary>
          <pre className="mt-2 p-3 max-h-64 overflow-auto text-xs leading-relaxed bg-canvas border border-line">{line.trace}</pre>
        </details>
      )}
    </div>
  )
}
