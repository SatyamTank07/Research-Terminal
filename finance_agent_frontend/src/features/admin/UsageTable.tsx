import type { ReactNode } from 'react'

interface UsageTableProps {
  /** The last column holds the cost. */
  head: string[]
  rows: { key: string; cells: ReactNode[] }[]
  /** How many columns from the left hold text; the others hold numbers. */
  textColumns?: number
  /** Keeps a long table at the height of a chart. */
  isScrolling?: boolean
}

/** Usage as a plain table: the same numbers as a chart, or the list of runs. */
export function UsageTable({ head, rows, textColumns = 1, isScrolling = false }: UsageTableProps) {
  const align = (column: number) => (column < textColumns ? 'text-left' : 'text-right font-tabular whitespace-nowrap')
  return (
    // `tabIndex`: a scrolling area must be reachable with the keyboard
    <div tabIndex={0} className={`overflow-auto focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-acc ${isScrolling ? 'max-h-96' : ''}`}>
      <table className="w-full text-sm">
        <thead className="sticky top-0 bg-panel text-xs text-dim">
          <tr>
            {head.map((name, column) => (
              <th key={name} className={`py-2 pr-4 last:pr-1 font-medium ${align(column)}`}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ key, cells }) => (
            <tr key={key} className="border-t border-line">
              {cells.map((cell, column) => (
                <td key={head[column]} className={`py-2 pr-4 last:pr-1 ${align(column)}`}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
