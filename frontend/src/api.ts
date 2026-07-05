const API_BASE = (import.meta as Record<string, any>).env?.VITE_API_URL || ''

import type { SSEEvent, ResearchResult } from './types'

export interface ResearchConfig {
  topic: string
  max_budget: number
  max_revisions: number
}

export async function streamResearch(
  config: ResearchConfig,
  onEvent: (event: SSEEvent) => void,
  signal?: AbortSignal,
): Promise<ResearchResult> {
  const res = await fetch(`${API_BASE}/research/run/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
    signal,
  })

  if (!res.ok) {
    const text = await res.text().catch(() => 'unknown error')
    throw new Error(`Backend error (${res.status}): ${text}`)
  }

  const body = res.body
  if (!body) {
    throw new Error('No response body')
  }

  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let done = false

  while (!done) {
    const result = await reader.read()
    done = result.done
    if (done) break

    buffer += decoder.decode(result.value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''

    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data: ')) continue

      try {
        const parsed = JSON.parse(trimmed.slice(6))
        if (parsed.type) {
          onEvent(parsed as SSEEvent)
        }
        if (parsed.type === 'complete') {
          reader.cancel()
          return parsed.result
        }
        if (parsed.type === 'error') {
          reader.cancel()
          throw new Error(parsed.message)
        }
      } catch {
        // skip malformed lines
      }
    }
  }

  throw new Error('Stream ended without complete event')
}

export async function compileLatex(latex: string, filename = 'paper') {
  const res = await fetch(`${API_BASE}/compile`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ latex, filename }),
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: 'Unknown error' }))
    throw new Error(detail.detail || 'Compilation failed')
  }
  return res.blob()
}

export async function fetchHistory() {
  const res = await fetch(`${API_BASE}/research/history`)
  if (!res.ok) throw new Error('Failed to fetch history')
  const data = await res.json()
  return data.runs as import('./types').HistoryRun[]
}

export async function fetchResult(id: string) {
  const res = await fetch(`${API_BASE}/research/result/${id}`)
  if (!res.ok) throw new Error('Failed to fetch result')
  return (await res.json()) as import('./types').FullResult
}
