#!/usr/bin/env node
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { createServer } from './server.js'
import { NoteVault, VaultError } from './vault.js'

const USAGE = `Usage: notes-mcp-server <notes-folder> [--read-only]

The folder can also be given with the NOTES_DIR environment variable.`

async function main(): Promise<void> {
  const args = process.argv.slice(2)
  const readOnly = args.includes('--read-only')
  const folder = args.find((arg) => !arg.startsWith('--')) ?? process.env.NOTES_DIR
  if (!folder || args.includes('--help')) {
    // stdout is the protocol channel in stdio transport: everything for humans goes to stderr.
    console.error(USAGE)
    process.exit(folder ? 0 : 1)
  }
  const vault = await NoteVault.open(folder)
  const server = createServer(vault, { readOnly })
  await server.connect(new StdioServerTransport())
  console.error(`notes-mcp-server ready (${readOnly ? 'read-only' : 'read-write'}): ${folder}`)
}

main().catch((error: unknown) => {
  console.error(error instanceof VaultError ? error.message : error)
  process.exit(1)
})
