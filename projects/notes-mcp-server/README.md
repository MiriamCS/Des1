# notes-mcp-server — your Markdown notes as tools for an AI assistant

A [Model Context Protocol](https://modelcontextprotocol.io) server, written in TypeScript,
that gives Claude (or any MCP client) searchable access to a folder of Markdown notes: an
Obsidian vault, a docs folder, a personal wiki. The assistant can find and read notes, and,
unless you start the server read-only, create notes and append to existing ones.

## What it demonstrates

| Area | How it is done here |
| --- | --- |
| MCP primitives | **Tools** (6), **resources** (every note, through a URI template) and a **prompt** |
| Tool design | Descriptions written for the model, Zod input schemas, structured output with `outputSchema`, read-only and destructive **annotations** |
| Errors the model can act on | Expected failures come back as `isError` results that say what to do next ("already exists, use append_to_note") |
| Security | One path-resolution boundary: no `..`, absolute paths, null bytes or **symlink escapes**; writes never overwrite; `--read-only` removes the write tools entirely |
| Testing | 29 tests, including a real MCP client driving the server over an in-memory transport |
| TypeScript | Strict mode with `noUncheckedIndexedAccess`, ES modules, no runtime dependencies beyond the SDK and Zod |

## Tools

| Tool | Purpose | Writes |
| --- | --- | --- |
| `search_notes` | Ranked keyword search over titles, tags and text, with a snippet per hit | no |
| `list_notes` | Browse all notes, optionally by tag | no |
| `read_note` | Full Markdown of one note | no |
| `list_tags` | Tags with note counts | no |
| `create_note` | New note; fails if the path exists | yes |
| `append_to_note` | Add text to the end of an existing note | yes |

Resources: each note is listed as `notes:///<path>` so a client can attach it directly.
Prompt: `summarize-topic` searches, reads and summarises what the notes say about a topic,
and tells the model to report gaps instead of filling them from general knowledge.

Tags are read from YAML frontmatter (`tags: [a, b]` or a list) and from inline `#tags`,
ignoring headings, code and URL fragments.

## Use it

```bash
npm install
npm run build
```

Claude Code:

```bash
claude mcp add notes -- node /absolute/path/to/notes-mcp-server/dist/index.js ~/notes
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "notes": {
      "command": "node",
      "args": ["/absolute/path/to/notes-mcp-server/dist/index.js", "/Users/you/notes", "--read-only"]
    }
  }
}
```

Try it without a client using the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector node dist/index.js examples/notes
```

## Design decisions

- **Few tools, each with one job.** Search returns paths and snippets; reading is a separate
  call. The model pulls full text only for the notes it needs, which keeps context small on
  large vaults.
- **No overwrite and no delete.** The two write tools can only add. The worst a confused
  model can do to your notes is create an extra file or append a paragraph.
- **Read-only means invisible, not refused.** With `--read-only` the write tools are not
  registered, so the model never plans around a capability it does not have.
- **Coverage before frequency in ranking.** A note matching every query term outranks one
  that repeats a single term fifty times.
- **Everything human-facing goes to stderr.** With the stdio transport, stdout is the
  protocol channel; a stray `console.log` would corrupt it.

## Tests

```bash
npm test            # vitest
npm run typecheck
```

`tests/server.test.ts` connects a real `Client` to the server and checks the advertised
schemas and annotations, tool results, resource reads (including names with spaces and
escape attempts) and the prompt. `tests/vault.test.ts` covers search ranking, tag and title
parsing, and the path-safety boundary, symlinks included.

## Layout

```
src/vault.ts    file access: path safety, search, tags, create/append
src/server.ts   MCP surface: tools, resources, prompt
src/index.ts    stdio entry point
```
