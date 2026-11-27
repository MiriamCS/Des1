import { McpServer, ResourceTemplate } from '@modelcontextprotocol/sdk/server/mcp.js'
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { z } from 'zod'
import { type NoteVault, VaultError } from './vault.js'

export interface ServerOptions {
  /** When true the write tools are not registered at all, so the model cannot even see them. */
  readOnly?: boolean
}

const noteSummary = z.object({
  path: z.string(),
  title: z.string(),
  tags: z.array(z.string()),
  modified: z.string(),
})

/**
 * Run a tool body and turn expected failures into results the model can act on.
 * A VaultError is a message written for the model ("already exists, use append_to_note"),
 * so it is returned with isError instead of being thrown as a protocol error.
 */
async function guarded(run: () => Promise<CallToolResult>): Promise<CallToolResult> {
  try {
    return await run()
  } catch (error) {
    if (error instanceof VaultError) {
      return { isError: true, content: [{ type: 'text', text: error.message }] }
    }
    throw error
  }
}

function structured<T extends Record<string, unknown>>(data: T): CallToolResult {
  // Text mirrors the structured content for clients that only read `content`.
  return { content: [{ type: 'text', text: JSON.stringify(data, null, 2) }], structuredContent: data }
}

export function createServer(vault: NoteVault, options: ServerOptions = {}): McpServer {
  const server = new McpServer(
    { name: 'notes-mcp-server', version: '0.1.0' },
    {
      instructions:
        'Access to the user\'s personal Markdown notes. Find notes with search_notes or ' +
        'list_notes, then read them with read_note before answering from them. Note paths ' +
        'are relative to the notes folder, for example "projects/ideas.md".',
    },
  )

  server.registerTool(
    'search_notes',
    {
      title: 'Search notes',
      description:
        'Find notes by keywords. Matches words in titles, tags and text, ranked by relevance, ' +
        'and returns each note\'s path with a one-line snippet. Use a few distinctive words ' +
        'rather than a full sentence. Follow up with read_note to get the full text.',
      inputSchema: {
        query: z.string().min(1).max(200).describe('Keywords, e.g. "postgres index tuning"'),
        limit: z.number().int().min(1).max(25).default(8).describe('Maximum number of results'),
      },
      outputSchema: {
        results: z.array(noteSummary.extend({ score: z.number(), snippet: z.string() })),
      },
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    ({ query, limit }) => guarded(async () => structured({ results: await vault.search(query, limit) })),
  )

  server.registerTool(
    'list_notes',
    {
      title: 'List notes',
      description:
        'List every note with its title and tags, optionally only those carrying one tag. ' +
        'Use it to browse when you do not know what to search for.',
      inputSchema: { tag: z.string().max(100).optional().describe('Only notes with this tag') },
      outputSchema: { notes: z.array(noteSummary) },
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    ({ tag }) => guarded(async () => structured({ notes: await vault.list(tag) })),
  )

  server.registerTool(
    'read_note',
    {
      title: 'Read note',
      description: 'Return the full Markdown text of one note.',
      inputSchema: { path: z.string().describe('Path from search_notes or list_notes') },
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    ({ path }) =>
      guarded(async () => ({ content: [{ type: 'text', text: (await vault.read(path)).content }] })),
  )

  server.registerTool(
    'list_tags',
    {
      title: 'List tags',
      description: 'List all tags used in the notes with how many notes carry each one.',
      outputSchema: { tags: z.array(z.object({ tag: z.string(), notes: z.number() })) },
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    () => guarded(async () => structured({ tags: await vault.tags() })),
  )

  if (!options.readOnly) {
    server.registerTool(
      'create_note',
      {
        title: 'Create note',
        description:
          'Create a new Markdown note. Fails if a note already exists at that path, so ' +
          'existing notes are never overwritten; use append_to_note to add to one.',
        inputSchema: {
          path: z.string().describe('Where to create it, e.g. "meetings/2026-03-02.md"'),
          content: z.string().min(1).describe('Markdown text. Start with a "# Title" line.'),
        },
        outputSchema: { note: noteSummary },
        annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false },
      },
      ({ path, content }) =>
        guarded(async () => {
          const { content: _text, ...note } = await vault.create(path, content)
          return structured({ note })
        }),
    )

    server.registerTool(
      'append_to_note',
      {
        title: 'Append to note',
        description:
          'Add Markdown text to the end of an existing note, leaving what is there untouched.',
        inputSchema: {
          path: z.string().describe('Path of an existing note'),
          content: z.string().min(1).describe('Markdown text to add at the end'),
        },
        outputSchema: { note: noteSummary },
        annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false },
      },
      ({ path, content }) =>
        guarded(async () => {
          const { content: _text, ...note } = await vault.append(path, content)
          return structured({ note })
        }),
    )
  }

  // Notes are also exposed as resources, so a client can attach one to the conversation
  // directly (for example with an @-mention) without a tool call.
  server.registerResource(
    'note',
    new ResourceTemplate('notes:///{+path}', {
      list: async () => ({
        resources: (await vault.list()).map((note) => ({
          uri: noteUri(note.path),
          name: note.title,
          description: note.tags.length ? `Tags: ${note.tags.join(', ')}` : undefined,
          mimeType: 'text/markdown',
        })),
      }),
    }),
    { title: 'Note', description: 'A Markdown note', mimeType: 'text/markdown' },
    async (uri, { path }) => {
      const note = await vault.read(decodeURIComponent(String(path)))
      return { contents: [{ uri: uri.href, mimeType: 'text/markdown', text: note.content }] }
    },
  )

  server.registerPrompt(
    'summarize-topic',
    {
      title: 'Summarize a topic',
      description: 'Summarize everything the notes say about a topic, with the source notes.',
      argsSchema: { topic: z.string().min(1).describe('What to summarize') },
    },
    ({ topic }) => ({
      messages: [
        {
          role: 'user',
          content: {
            type: 'text',
            text:
              `Summarize what my notes say about "${topic}". Search the notes with a few ` +
              'different keyword combinations, read the relevant ones in full, and then write ' +
              'a short summary that separates decisions and facts from open questions. Name ' +
              'the note each point comes from. If the notes say little or nothing about it, ' +
              'tell me that instead of filling the gap from general knowledge.',
          },
        },
      ],
    }),
  )

  return server
}

export function noteUri(notePath: string): string {
  return `notes:///${notePath.split('/').map(encodeURIComponent).join('/')}`
}
