import { createSseParser } from './sse'

export interface Source {
  index: number
  title: string
  heading: string
  source: string
  content: string
  score: number
  matched_by: string[]
}

export interface Citation {
  source_index: number
  quote: string
}

export interface Segment {
  text: string
  citations: Citation[]
}

export interface FinalAnswer {
  segments: Segment[]
  grounded: boolean
  stop_reason: string
  model: string
  usage: { input_tokens: number; output_tokens: number }
}

export interface DocumentInfo {
  id: string
  title: string
  source: string
  chunks: number
}

export interface AskHandlers {
  onSources(sources: Source[]): void
  onToken(text: string): void
  onFinal(answer: FinalAnswer): void
}

const BASE = '/api'

async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null)
  const detail = typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status})`
  return new Error(detail)
}

export async function ask(question: string, handlers: AskHandlers, signal: AbortSignal) {
  const response = await fetch(`${BASE}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
    signal,
  })
  if (!response.ok || !response.body) throw await failure(response)

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  const parser = createSseParser()
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
    for (const { event, data } of parser.feed(value)) {
      if (event === 'sources') handlers.onSources((data as { sources: Source[] }).sources)
      else if (event === 'token') handlers.onToken((data as { text: string }).text)
      else if (event === 'final') handlers.onFinal(data as FinalAnswer)
      else if (event === 'error') throw new Error((data as { message: string }).message)
    }
  }
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const response = await fetch(`${BASE}/documents`)
  if (!response.ok) throw await failure(response)
  return response.json()
}

export async function uploadDocument(file: File): Promise<void> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch(`${BASE}/documents/upload`, { method: 'POST', body: form })
  if (!response.ok) throw await failure(response)
}
