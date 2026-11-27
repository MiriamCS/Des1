import { describe, expect, it } from 'vitest'
import { createSseParser } from './sse'

describe('createSseParser', () => {
  it('parses complete events', () => {
    const parser = createSseParser()
    expect(parser.feed('event: token\ndata: {"text":"hi"}\n\n')).toEqual([
      { event: 'token', data: { text: 'hi' } },
    ])
  })

  it('waits for events split across network chunks', () => {
    const parser = createSseParser()
    expect(parser.feed('event: tok')).toEqual([])
    expect(parser.feed('en\ndata: {"text":')).toEqual([])
    expect(parser.feed('"a"}\n\nevent: final\ndata: {"grounded":true}\n\n')).toEqual([
      { event: 'token', data: { text: 'a' } },
      { event: 'final', data: { grounded: true } },
    ])
  })

  it('handles CRLF, multi-line data and the default event name', () => {
    const parser = createSseParser()
    expect(parser.feed('data: {"a":\r\ndata: 1}\r\n\r\n')).toEqual([
      { event: 'message', data: { a: 1 } },
    ])
  })

  it('skips comments and malformed payloads without losing later events', () => {
    const parser = createSseParser()
    expect(parser.feed(': keep-alive\n\nevent: x\ndata: not json\n\ndata: 2\n\n')).toEqual([
      { event: 'message', data: 2 },
    ])
  })
})
