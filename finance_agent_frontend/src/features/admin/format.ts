/** A question costs a tenth of a cent, so a single run is shown with four decimals. */
export const exact = (amount: number) => `$${amount.toFixed(4)}`

export const when = (at: string) =>
  new Date(at).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

export const whenExactly = (at: string) =>
  new Date(at).toLocaleString(undefined, {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })

/** "4.2 s", "38 s" or "1 min 36 s". */
export function duration(seconds: number): string {
  if (seconds < 9.95) return `${seconds.toFixed(1)} s`
  const whole = Math.round(seconds)
  return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${whole % 60} s`
}

export const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`
