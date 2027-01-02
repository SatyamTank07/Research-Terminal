import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { dollars } from '@/shared/lib/utils'

/** The details of the bar under the pointer or with the keyboard focus. `linesOf` gives them by the bar's key, so that
 * they change with the data. One per chart. */
function useTip(linesOf: (key: string) => [title: string, ...lines: string[]] | null) {
  const [tip, setTip] = useState<{ key: string; x: number; y: number } | null>(null)
  const show = (key: string) => ({
    onPointerMove: (e: React.PointerEvent) => setTip({ key, x: e.clientX, y: e.clientY }),
    onPointerLeave: () => setTip(null),
    onFocus: (e: React.FocusEvent) => {
      const box = e.currentTarget.getBoundingClientRect()
      setTip({ key, x: box.left + box.width / 2, y: box.top })
    },
    onBlur: () => setTip(null),
  })
  const [title, ...lines] = (tip && linesOf(tip.key)) ?? []
  const tooltip = tip && title && (
    <div
      role="tooltip"
      className="fixed z-50 pointer-events-none max-w-[260px] px-2.5 py-2 text-xs bg-black border border-line-strong rounded-xs"
      style={{
        // Opens towards the middle of the window, so that it never leaves it
        left: tip.x,
        top: tip.y,
        transform: `translate(${tip.x > window.innerWidth / 2 ? 'calc(-100% - 12px)' : '12px'}, ${tip.y < 100 ? '16px' : 'calc(-100% - 8px)'})`,
      }}
    >
      <div className="text-sm font-semibold text-fg-strong">{title}</div>
      {lines.map((line) => (
        <div key={line} className="text-dim break-words">{line}</div>
      ))}
    </div>
  )
  return { show, tooltip }
}

export interface Bar {
  key: string
  name: string
  cost: number
  details: string[]
  isMuted?: boolean
  onClick?: () => void
}

/** Costs compared with each other, one horizontal bar per name. */
export function CostBars({ bars, hasLongNames = false }: { bars: Bar[]; hasLongNames?: boolean }) {
  const { show, tooltip } = useTip((key) => {
    const bar = bars.find((one) => one.key === key)
    return bar ? [dollars(bar.cost), bar.name, ...bar.details] : null
  })
  const highest = Math.max(...bars.map((bar) => bar.cost))
  return (
    <div>
      {bars.map((bar) => {
        const content: ReactNode = (
          <>
            <span className="truncate text-fg">{bar.name}</span>
            <span className="flex items-center gap-2 min-w-0">
              <span
                className={`h-4 min-w-0.5 rounded-r-[4px] ${bar.isMuted ? 'bg-faint' : 'bg-acc group-hover:bg-acc-hover'}`}
                // Leaves room for the amount behind the longest bar
                style={{ width: `calc((100% - 90px) * ${highest > 0 ? bar.cost / highest : 0})` }}
              />
              <span className="whitespace-nowrap font-tabular text-fg">{dollars(bar.cost)}</span>
            </span>
          </>
        )
        const shared = {
          className: `group grid w-full items-center gap-3 py-1.5 text-sm text-left rounded-xs focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-acc ${
            hasLongNames ? 'grid-cols-[minmax(0,9fr)_minmax(0,11fr)]' : 'grid-cols-[140px_minmax(0,1fr)]'
          }`,
          ...show(bar.key),
        }
        return bar.onClick ? (
          <button key={bar.key} type="button" aria-pressed={!bar.isMuted} onClick={bar.onClick} {...shared} className={`${shared.className} cursor-pointer`}>
            {content}
          </button>
        ) : (
          <div key={bar.key} tabIndex={0} {...shared}>
            {content}
          </div>
        )
      })}
      {tooltip}
    </div>
  )
}

export interface Column {
  key: string
  label: string
  cost: number
  details: string[]
}

const HEIGHT = 220
const LEFT = 52
const TOP = 16
const PLOT = HEIGHT - TOP - 24

/** The distance between two grid lines: 1, 2 or 5 times a power of ten, for at most four lines. */
function gridStep(highest: number): number {
  const power = 10 ** Math.floor(Math.log10(highest / 4))
  return [1, 2, 5, 10].map((factor) => factor * power).find((step) => highest / step <= 4) ?? 10 * power
}

/** Costs over time, one column per day. */
export function CostColumns({ columns, label }: { columns: Column[]; label: string }) {
  const { show, tooltip } = useTip((key) => {
    const column = columns.find((one) => one.key === key)
    return column ? [dollars(column.cost), column.label, ...column.details] : null
  })
  const frame = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const element = frame.current
    if (!element) return
    setWidth(element.clientWidth)
    const observer = new ResizeObserver(() => setWidth(element.clientWidth))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const peak = columns.reduce((best, column) => (column.cost > best.cost ? column : best), columns[0])
  const step = gridStep(Math.max(peak.cost, 0.01))
  const lines = Math.ceil(Math.max(peak.cost, 0.01) / step - 1e-9)
  const yOf = (cost: number) => TOP + PLOT * (1 - cost / (lines * step))
  const slot = (width - LEFT) / columns.length
  const bar = Math.min(24, Math.max(2, slot - 2))
  const labelEvery = Math.ceil(columns.length / (width < 500 ? 4 : 8))
  // Enough decimals to tell the lines apart: a single question costs a tenth of a cent
  const decimals = Math.max(2, -Math.floor(Math.log10(step) + 1e-9))

  return (
    <div ref={frame} className="min-w-0">
      {width > 0 && (
        <svg width={width} height={HEIGHT} role="group" aria-label={label} className="block text-xs font-tabular fill-dim">
          {Array.from({ length: lines + 1 }, (_, i) => (
            <g key={i}>
              <line x1={LEFT} x2={width} y1={yOf(i * step)} y2={yOf(i * step)} className="stroke-line" />
              <text x={LEFT - 8} y={yOf(i * step) + 4} textAnchor="end">
                ${(i * step).toFixed(decimals)}
              </text>
            </g>
          ))}
          {columns.map((column, i) => {
            const x = LEFT + i * slot + (slot - bar) / 2
            const y = yOf(column.cost)
            const r = Math.min(4, bar / 2, TOP + PLOT - y)
            const isLast = i === columns.length - 1
            return (
              <g key={column.key} className="group">
                <rect
                  x={LEFT + i * slot}
                  y={TOP}
                  width={slot}
                  height={PLOT}
                  tabIndex={0}
                  aria-label={`${column.label}: ${dollars(column.cost)}`}
                  className="fill-transparent outline-none"
                  {...show(column.key)}
                />
                {column.cost > 0 && (
                  <path
                    d={`M${x},${TOP + PLOT}V${y + r}q0,${-r} ${r},${-r}h${bar - 2 * r}q${r},0 ${r},${r}V${TOP + PLOT}Z`}
                    className="pointer-events-none fill-acc group-hover:fill-acc-hover group-focus-within:fill-acc-hover"
                  />
                )}
                {(columns.length - 1 - i) % labelEvery === 0 && (
                  <text x={isLast ? width : x + bar / 2} y={HEIGHT - 4} textAnchor={isLast ? 'end' : 'middle'}>
                    {column.label}
                  </text>
                )}
                {column === peak && column.cost > 0 && (
                  <text
                    x={i > columns.length / 2 ? x + bar : x}
                    y={y - 5}
                    textAnchor={i > columns.length / 2 ? 'end' : 'start'}
                    className="fill-fg"
                  >
                    {dollars(column.cost)}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
      )}
      {tooltip}
    </div>
  )
}
