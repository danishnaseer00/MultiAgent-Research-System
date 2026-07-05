export interface Source {
  title: string
  authors: string[]
  url: string
  source_type: string
  published_date?: string
  content_snippet?: string
  citation_key: string
}

export interface ResearchResult {
  review_score: number
  review_feedback: string
  status: string
  latex_content: string
  sources: Source[]
  errors: string[]
}

export interface SSESourceEvent {
  type: 'sources'
  sources: Source[]
}

export interface SSEStatusEvent {
  type: 'status'
  message: string
}

export interface SSEPlanEvent {
  type: 'plan'
  queries: string[]
}

export interface SSEReviewEvent {
  type: 'review'
  score: number
  feedback: string
}

export interface SSECompleteEvent {
  type: 'complete'
  result: ResearchResult
}

export interface SSEErrorEvent {
  type: 'error'
  message: string
}

export type SSEEvent =
  | SSESourceEvent
  | SSEStatusEvent
  | SSEPlanEvent
  | SSEReviewEvent
  | SSECompleteEvent
  | SSEErrorEvent

export type PipelineStage = 'idle' | 'planning' | 'searching' | 'writing' | 'reviewing' | 'done' | 'error'

export interface HistoryRun {
  id: string
  topic: string
  status: string
  review_score: number
  created_at: string
}

export interface FullResult extends ResearchResult {
  id: string
  topic: string
  created_at: string
}
