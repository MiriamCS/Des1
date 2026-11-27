import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { beforeEach, describe, expect, it } from 'vitest'
import { createServer } from '../src/server.js'
import { NoteVault } from '../src/vault.js'
import { tempNotes } from './helpers.js'

let dir: string

/** A real MCP client talking to the server over an in-memory transport. */
async function connect(options = {}): Promise<Client> {
  const server = createServer(await NoteVault.open(dir), options)
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair()
  const client = new Client({ name: 'test-client', version: '0.0.0' })
  await Promise.all([server.connect(serverSide), client.connect(clientSide)])
  return client
}

async function call(client: Client, name: string, args: Record<string, unknown> = {}) {
  return (await client.callTool({ name, arguments: args })) as CallToolResult
}

function text(result: CallToolResult): string {
  const [block] = result.content
  return block?.type === 'text' ? block.text : ''
}

beforeEach(async () => {
  dir = await tempNotes()
})

describe('protocol surface', () => {
  it('advertises tools with schemas and safety annotations', async () => {
    const client = await connect()
    const { tools } = await client.listTools()
    expect(tools.map((t) => t.name).sort()).toEqual([
      'append_to_note', 'create_note', 'list_notes', 'list_tags', 'read_note', 'search_notes',
    ])
    const search = tools.find((t) => t.name === 'search_notes')
    expect(search?.annotations?.readOnlyHint).toBe(true)
    expect(search?.inputSchema.required).toEqual(['query'])
    expect(search?.outputSchema).toBeDefined()
    expect(tools.find((t) => t.name === 'create_note')?.annotations?.readOnlyHint).toBe(false)
    expect(client.getInstructions()).toMatch(/search_notes/)
  })

  it('hides the write tools entirely in read-only mode', async () => {
    const client = await connect({ readOnly: true })
    const names = (await client.listTools()).tools.map((t) => t.name)
    expect(names).not.toContain('create_note')
    expect(names).not.toContain('append_to_note')
    const result = await call(client, 'create_note', { path: 'x.md', content: 'x' })
    expect(result.isError).toBe(true)
    await expect(readFile(path.join(dir, 'x.md'))).rejects.toThrow()
  })
})

describe('tools', () => {
  it('searches, then reads the note it found', async () => {
    const client = await connect()
    const found = await call(client, 'search_notes', { query: 'partial index postgres' })
    const { results } = found.structuredContent as { results: { path: string; snippet: string }[] }
    expect(results[0]?.path).toBe('projects/database-notes.md')
    expect(JSON.parse(text(found))).toEqual(found.structuredContent)

    const note = await call(client, 'read_note', { path: results[0]!.path })
    expect(text(note)).toContain('A partial index only covers rows')
  })

  it('lists notes by tag and tags by frequency', async () => {
    const client = await connect()
    const listed = await call(client, 'list_notes', { tag: 'home' })
    expect((listed.structuredContent as { notes: { path: string }[] }).notes.map((n) => n.path)).toEqual([
      'projects/garden.md',
    ])
    const tags = await call(client, 'list_tags')
    expect((tags.structuredContent as { tags: { tag: string }[] }).tags[0]).toEqual({ tag: 'learning', notes: 2 })
  })

  it('creates and appends, and the change is on disk', async () => {
    const client = await connect()
    const created = await call(client, 'create_note', { path: 'ideas/app.md', content: '# App idea\n\nA #sideproject' })
    expect(created.structuredContent).toMatchObject({ note: { title: 'App idea', tags: ['sideproject'] } })
    await call(client, 'append_to_note', { path: 'ideas/app.md', content: 'Second thought.' })
    expect(await readFile(path.join(dir, 'ideas/app.md'), 'utf8')).toBe('# App idea\n\nA #sideproject\n\nSecond thought.\n')
  })

  it('returns actionable errors instead of throwing', async () => {
    const client = await connect()
    const duplicate = await call(client, 'create_note', { path: 'reading-list.md', content: 'x' })
    expect(duplicate.isError).toBe(true)
    expect(text(duplicate)).toMatch(/already exists.*append_to_note/)

    const escape = await call(client, 'read_note', { path: '../../etc/hosts.md' })
    expect(escape.isError).toBe(true)
    expect(text(escape)).toMatch(/outside the notes folder/)

    const invalid = await call(client, 'search_notes', { query: '', limit: 999 })
    expect(invalid.isError).toBe(true)
  })
})

describe('resources and prompts', () => {
  it('lists notes as resources and reads one by URI', async () => {
    const client = await connect()
    const { resources } = await client.listResources()
    expect(resources.map((r) => r.uri)).toContain('notes:///projects/garden.md')
    expect(resources.find((r) => r.name === 'Reading list')?.description).toBe('Tags: books, learning')

    const { contents } = await client.readResource({ uri: 'notes:///projects/garden.md' })
    expect(contents[0]).toMatchObject({ mimeType: 'text/markdown' })
    expect((contents[0] as { text: string }).text).toContain('Tomatoes need')
  })

  it('handles note names with spaces and refuses URIs that escape the folder', async () => {
    const client = await connect()
    await call(client, 'create_note', { path: 'trip plan.md', content: '# Trip' })
    const { resources } = await client.listResources()
    const uri = resources.find((r) => r.name === 'Trip')!.uri
    expect(uri).toBe('notes:///trip%20plan.md')
    expect(((await client.readResource({ uri })).contents[0] as { text: string }).text).toBe('# Trip\n')
    await expect(client.readResource({ uri: 'notes:///..%2F..%2Fetc%2Fpasswd.md' })).rejects.toThrow()
  })

  it('offers a prompt that tells the model to stay within the notes', async () => {
    const client = await connect()
    expect((await client.listPrompts()).prompts.map((p) => p.name)).toEqual(['summarize-topic'])
    const prompt = await client.getPrompt({ name: 'summarize-topic', arguments: { topic: 'indexes' } })
    const content = prompt.messages[0]?.content
    expect(content?.type === 'text' && content.text).toMatch(/"indexes".*instead of filling the gap/s)
  })
})
