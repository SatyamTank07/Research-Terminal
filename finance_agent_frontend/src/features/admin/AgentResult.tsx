import type { ReactNode } from 'react'
import { MarkdownRenderer } from '@/shared/components/MarkdownRenderer'
import { plural } from './format'

/** Parts of field names that are not plain words. */
const WORDS: Record<string, string> = {
  pct: '%',
  wacc: 'WACC',
  ev: 'EV',
  dcf: 'DCF',
  fcf: 'FCF',
  fcfs: 'FCFs',
  ebitda: 'EBITDA',
  nopat: 'NOPAT',
  ronic: 'RONIC',
  pv: 'PV',
  cagr: 'CAGR',
  mdna: 'MD&A',
}

/** "revenue_cagr_pct" -> "Revenue CAGR %" */
function label(key: string): string {
  const words = key.split('_').filter((word) => word !== 'markdown')
  const text = words.map((word) => WORDS[word] ?? word).join(' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

function shown(key: string, value: unknown): string {
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (typeof value === 'number' && !key.endsWith('year')) return value.toLocaleString(undefined, { maximumFractionDigits: 4 })
  return String(value)
}

const isEmpty = (value: unknown) =>
  value === null || value === '' || (typeof value === 'object' && Object.keys(value).length === 0)

/**
 * What an agent passed on. One reader for every agent, so that a new field shows up by itself: short values first, then
 * texts, then tables, lists and the rest to open. `without` are fields that the page shows already.
 */
export function AgentResult({ result, without = [] }: { result: Record<string, unknown>; without?: string[] }) {
  const values: ReactNode[] = []
  const texts: ReactNode[] = []
  const tables: ReactNode[] = []
  const others: ReactNode[] = []

  for (const [key, value] of Object.entries(result)) {
    if (isEmpty(value) || without.includes(key)) continue
    if (typeof value === 'object') {
      const size = Array.isArray(value) ? plural(value.length, 'item') : plural(Object.keys(value as object).length, 'field')
      others.push(
        <Fold key={key} title={label(key)} hint={size}>
          <pre className="p-3 max-h-80 overflow-auto text-xs leading-relaxed bg-canvas border border-line">{JSON.stringify(value, null, 2)}</pre>
        </Fold>,
      )
    } else if (typeof value === 'string' && value.includes('\n|')) {
      tables.push(
        <Fold key={key} title={label(key)} hint="table">
          <MarkdownRenderer content={value} />
        </Fold>,
      )
    } else if (key.endsWith('_slots')) {
      others.push(
        <Fold key={key} title={label(key)} hint="before the figures were filled in">
          <p className="max-w-[80ch] [overflow-wrap:anywhere]">{String(value)}</p>
        </Fold>,
      )
    } else if (typeof value === 'string' && value.length > 40) {
      texts.push(
        <div key={key} className="max-w-[80ch]">
          <div className="mb-0.5 text-xs text-dim">{label(key)}</div>
          <MarkdownRenderer content={value} />
        </div>,
      )
    } else {
      values.push(
        <div key={key} className="flex justify-between gap-3 py-1.5 border-b border-line">
          <dt className="text-dim">{label(key)}</dt>
          <dd className="text-right text-fg-strong font-tabular [overflow-wrap:anywhere]">{shown(key, value)}</dd>
        </div>,
      )
    }
  }

  return (
    <div className="space-y-3.5">
      {values.length > 0 && <dl className="grid grid-cols-[repeat(auto-fill,minmax(230px,1fr))] gap-x-7">{values}</dl>}
      {texts}
      {tables.length + others.length > 0 && (
        <div>
          {tables}
          {others}
        </div>
      )}
    </div>
  )
}

function Fold({ title, hint, children }: { title: string; hint: string; children: ReactNode }) {
  return (
    <details className="py-1.5 border-t border-line">
      <summary className="cursor-pointer hover:text-fg-strong">
        {title}
        <span className="ml-2 text-xs text-dim">{hint}</span>
      </summary>
      <div className="mt-2 mb-1.5">{children}</div>
    </details>
  )
}
