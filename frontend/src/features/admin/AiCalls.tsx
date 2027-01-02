import { useCallback, useState } from 'react'
import { getCallTexts, type ActivityCall, type RunDetail } from './activityService'
import { AdminTable } from './AdminTable'
import { Mark } from './AgentSteps'
import { Segments } from './filters'
import { duration, exact } from './format'
import { useLive } from './useLive'

const count = (tokens: number | null) => tokens?.toLocaleString() ?? ''

/** Every AI call of a run; in a chat, each opens to its prompt and its reply. */
export function AiCalls({ run }: { run: RunDetail }) {
  const [openId, setOpenId] = useState<string | null>(null)
  const canOpen = run.file_name === null // the texts that an upload sends are not kept
  return (
    <AdminTable
      head={['Agent', 'Model', 'Time', 'Tokens in', 'Tokens out', 'Cost']}
      textColumns={2}
      rows={run.calls.map((call) => {
        const isOpen = openId === call.id
        const toggle = () => setOpenId(isOpen ? null : call.id)
        const agent = call.agent ?? 'Other'
        return {
          key: call.id,
          onOpen: canOpen ? toggle : undefined,
          cells: [
            <div key="agent">
              {canOpen ? (
                <button
                  type="button"
                  aria-expanded={isOpen}
                  onClick={(event) => {
                    event.stopPropagation()
                    toggle()
                  }}
                  className="flex items-center gap-2 text-left cursor-pointer"
                >
                  <Mark isOpen={isOpen} />
                  {agent}
                </button>
              ) : (
                agent
              )}
              {call.error && <div className={`text-xs text-neg [overflow-wrap:anywhere] ${canOpen ? 'pl-[22px]' : ''}`}>{call.error}</div>}
            </div>,
            <span key="model" className="text-dim">{call.model}</span>,
            call.seconds === null ? '' : duration(call.seconds),
            count(call.input_tokens),
            count(call.output_tokens),
            call.cost_usd === null ? '' : exact(call.cost_usd),
          ],
          below: isOpen && <Texts call={call} run={run} />,
        }
      })}
    />
  )
}

const never = () => false

function Texts({ call, run }: { call: ActivityCall; run: RunDetail }) {
  const load = useCallback(() => getCallTexts(call.id).then((texts) => ({ texts })), [call.id])
  const { data: loaded, failed } = useLive(load, 3000, never)
  const [part, setPart] = useState<'prompt' | 'reply'>('prompt')
  const [isCopied, setIsCopied] = useState(false)

  if (!loaded) return <p className="text-dim">{failed ? 'Could not be loaded. Trying again.' : 'Loading…'}</p>
  if (loaded.texts === null) {
    return (
      <p className="text-dim">
        {run.question === null ? 'The chat was deleted, and this prompt and reply with it.' : 'Not kept. Prompts and replies are deleted after 30 days.'}
      </p>
    )
  }

  const text = loaded.texts[part]
  const copy = async () => {
    await navigator.clipboard.writeText(text ?? '')
    setIsCopied(true)
    setTimeout(() => setIsCopied(false), 2000)
  }
  return (
    <>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 mb-2.5">
        <Segments
          label="Prompt or reply"
          options={[
            { value: 'prompt', name: 'Prompt' },
            { value: 'reply', name: 'Reply' },
          ]}
          value={part}
          onChoose={setPart}
        />
        {text && <span className="text-xs text-dim font-tabular">{text.length.toLocaleString()} characters</span>}
        {text && (
          <button type="button" onClick={copy} className="ml-auto text-xs text-acc cursor-pointer hover:underline">
            {isCopied ? 'Copied' : 'Copy'}
          </button>
        )}
      </div>
      {text ? (
        <pre tabIndex={0} className="p-3 max-h-80 overflow-auto text-xs leading-relaxed whitespace-pre-wrap bg-canvas border border-line [overflow-wrap:anywhere]">
          {text}
        </pre>
      ) : (
        <p className="text-dim">{call.error ? 'No reply, the call failed.' : 'This call returned no text.'}</p>
      )}
    </>
  )
}
