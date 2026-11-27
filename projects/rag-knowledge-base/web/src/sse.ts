export interface ServerEvent {
  event: string
  data: unknown
}

/**
 * Incremental Server-Sent Events parser.
 *
 * `EventSource` only supports GET, and `/ask` is a POST, so the stream is read with
 * `fetch` and parsed here. Network chunks do not respect event boundaries: feed each
 * chunk as it arrives and the parser returns only the events that are complete.
 */
export function createSseParser() {
  let buffer = ''
  return {
    feed(chunk: string): ServerEvent[] {
      buffer += chunk.replace(/\r\n/g, '\n')
      const events: ServerEvent[] = []
      let boundary = buffer.indexOf('\n\n')
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary)
        buffer = buffer.slice(boundary + 2)
        const parsed = parseBlock(block)
        if (parsed) events.push(parsed)
        boundary = buffer.indexOf('\n\n')
      }
      return events
    },
  }
}

function parseBlock(block: string): ServerEvent | null {
  let event = 'message'
  const data: string[] = []
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
  }
  if (data.length === 0) return null
  try {
    return { event, data: JSON.parse(data.join('\n')) }
  } catch {
    return null
  }
}
