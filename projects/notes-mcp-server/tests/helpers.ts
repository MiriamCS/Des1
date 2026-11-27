import { cp, mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const EXAMPLES = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'examples', 'notes')

/** A fresh copy of the example notes, so tests that write never touch the repository. */
export async function tempNotes(): Promise<string> {
  const dir = await mkdtemp(path.join(tmpdir(), 'notes-mcp-'))
  await cp(EXAMPLES, dir, { recursive: true })
  return dir
}
