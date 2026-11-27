import { type FormEvent, useEffect, useRef, useState } from 'react'
import {
  ask,
  type DocumentInfo,
  type FinalAnswer,
  listDocuments,
  type Source,
  uploadDocument,
} from './api'

type Status = 'idle' | 'streaming' | 'done' | 'error'

export default function App() {
  const [question, setQuestion] = useState('')
  const [status, setStatus] = useState<Status>('idle')
  const [draft, setDraft] = useState('')
  const [answer, setAnswer] = useState<FinalAnswer | null>(null)
  const [sources, setSources] = useState<Source[]>([])
  const [active, setActive] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [notice, setNotice] = useState('')
  const controller = useRef<AbortController | null>(null)

  const refreshDocuments = () =>
    listDocuments()
      .then(setDocuments)
      .catch((e: Error) => setNotice(`Could not load documents: ${e.message}`))

  useEffect(() => {
    refreshDocuments()
    return () => controller.current?.abort()
  }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text) return
    controller.current?.abort()
    controller.current = new AbortController()
    setStatus('streaming')
    setDraft('')
    setAnswer(null)
    setSources([])
    setActive(null)
    setError('')
    try {
      await ask(
        text,
        {
          onSources: setSources,
          onToken: (token) => setDraft((current) => current + token),
          onFinal: setAnswer,
        },
        controller.current.signal,
      )
      setStatus('done')
    } catch (e) {
      if ((e as Error).name === 'AbortError') return
      setError((e as Error).message)
      setStatus('error')
    }
  }

  async function upload(file: File | undefined) {
    if (!file) return
    setNotice(`Indexing ${file.name}…`)
    try {
      await uploadDocument(file)
      setNotice(`${file.name} indexed.`)
      await refreshDocuments()
    } catch (e) {
      setNotice(`Could not index ${file.name}: ${(e as Error).message}`)
    }
  }

  const cited = new Set(answer?.segments.flatMap((s) => s.citations.map((c) => c.source_index)))
  const quotes = (index: number) =>
    answer?.segments.flatMap((s) =>
      s.citations.filter((c) => c.source_index === index).map((c) => c.quote),
    ) ?? []

  return (
    <div className="layout">
      <main>
        <header>
          <h1>ragkb</h1>
          <p>Ask your documents. Every claim links to the passage it came from.</p>
        </header>

        <form onSubmit={submit}>
          <label htmlFor="question">Question</label>
          <div className="ask">
            <input
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="What is the hotel limit in Paris?"
              autoComplete="off"
            />
            <button type="submit" disabled={status === 'streaming' || !question.trim()}>
              {status === 'streaming' ? 'Answering…' : 'Ask'}
            </button>
          </div>
        </form>

        <section className="answer" aria-live="polite" aria-busy={status === 'streaming'}>
          {status === 'idle' && <p className="muted">The answer will appear here.</p>}
          {error && <p className="error">{error}</p>}
          {answer ? (
            <>
              <p>
                {answer.segments.map((segment, i) => (
                  <span key={i}>
                    {segment.text}
                    {[...new Set(segment.citations.map((c) => c.source_index))].map((index) => (
                      <button
                        key={index}
                        type="button"
                        className="cite"
                        aria-label={`Show source ${index + 1}`}
                        onClick={() => setActive(index)}
                      >
                        {index + 1}
                      </button>
                    ))}
                  </span>
                ))}
              </p>
              {!answer.grounded && (
                <p className="warning">
                  This answer cites no passage. Treat it as "not found in your documents".
                </p>
              )}
              <p className="meta">
                {answer.model} · {answer.usage.input_tokens} in / {answer.usage.output_tokens} out
              </p>
            </>
          ) : (
            draft && <p>{draft}</p>
          )}
        </section>
      </main>

      <aside>
        <h2>Retrieved passages</h2>
        {sources.length === 0 && <p className="muted">Nothing retrieved yet.</p>}
        <ol className="sources">
          {sources.map((source) => (
            <li
              key={source.index}
              className={[
                cited.has(source.index) ? 'is-cited' : '',
                active === source.index ? 'is-active' : '',
              ].join(' ')}
            >
              <details open={active === source.index || undefined}>
                <summary>
                  <span className="num">{source.index + 1}</span>
                  <span>
                    <strong>{source.title}</strong>
                    {source.heading && <small>{source.heading}</small>}
                  </span>
                  <span className="tags">{source.matched_by.join(' + ')}</span>
                </summary>
                {quotes(source.index).map((quote, i) => (
                  <blockquote key={i}>{quote}</blockquote>
                ))}
                <p>{source.content}</p>
              </details>
            </li>
          ))}
        </ol>

        <h2>Documents ({documents.length})</h2>
        <ul className="documents">
          {documents.map((doc) => (
            <li key={doc.id}>
              {doc.title} <small>{doc.chunks} chunks</small>
            </li>
          ))}
        </ul>
        <label className="upload">
          Add a .md or .txt file
          <input type="file" accept=".md,.markdown,.txt" onChange={(e) => upload(e.target.files?.[0])} />
        </label>
        {notice && <p className="muted" role="status">{notice}</p>}
      </aside>
    </div>
  )
}
