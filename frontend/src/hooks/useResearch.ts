import { useState, useCallback, useRef } from 'react'
import type { ResearchResult, SSEEvent, Source } from '../types'
import { streamResearch, type ResearchConfig } from '../api'

export interface PipelineState {
  stage: 'idle' | 'planning' | 'searching' | 'writing' | 'reviewing' | 'done' | 'error'
  statusMessage: string
  queries: string[]
  sources: Source[]
  latestScore: number | null
  result: ResearchResult | null
  error: string | null
}

export function useResearch() {
  const [state, setState] = useState<PipelineState>({
    stage: 'idle',
    statusMessage: '',
    queries: [],
    sources: [],
    latestScore: null,
    result: null,
    error: null,
  })
  const abortRef = useRef<AbortController | null>(null)

  const run = useCallback(async (config: ResearchConfig) => {
    abortRef.current?.abort()
    const abort = new AbortController()
    abortRef.current = abort

    setState({
      stage: 'planning',
      statusMessage: 'Planning research approach...',
      queries: [],
      sources: [],
      latestScore: null,
      result: null,
      error: null,
    })

    try {
      const result = await streamResearch(
        config,
        (event: SSEEvent) => {
          switch (event.type) {
            case 'status':
              setState((prev) => ({ ...prev, statusMessage: event.message }))
              break
            case 'plan':
              setState((prev) => ({ ...prev, queries: event.queries, stage: 'searching', statusMessage: `Generated ${event.queries.length} search queries` }))
              break
            case 'sources':
              setState((prev) => ({ ...prev, sources: event.sources, stage: 'writing', statusMessage: `Found ${event.sources.length} sources` }))
              break
            case 'review':
              setState((prev) => ({ ...prev, latestScore: event.score, stage: 'reviewing', statusMessage: `Scored ${event.score}/100` }))
              break
          }
        },
        abort.signal,
      )

      setState({
        stage: 'done',
        statusMessage: 'Research complete',
        queries: [],
        sources: result.sources,
        latestScore: result.review_score,
        result,
        error: null,
      })
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') return
      setState((prev) => ({
        ...prev,
        stage: 'error',
        statusMessage: (err as Error).message,
        error: (err as Error).message,
      }))
    }
  }, [])

  const reset = useCallback(() => {
    abortRef.current?.abort()
    setState({
      stage: 'idle',
      statusMessage: '',
      queries: [],
      sources: [],
      latestScore: null,
      result: null,
      error: null,
    })
  }, [])

  return { state, run, reset }
}
