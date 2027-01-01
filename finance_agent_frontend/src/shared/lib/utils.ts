import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** A report costs a few cents, so an amount below one cent is named instead of being rounded to nothing. */
export function dollars(amount: number): string {
  if (amount > 0 && amount < 0.01) return 'under $0.01'
  return `${amount < 0 ? '-' : ''}$${Math.abs(amount).toFixed(2)}`
}
