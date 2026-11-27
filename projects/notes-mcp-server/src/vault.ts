import { mkdir, readdir, readFile, realpath, stat, writeFile } from 'node:fs/promises'
import path from 'node:path'

export interface NoteSummary {
  path: string
  title: string
  tags: string[]
  modified: string
}

export interface Note extends NoteSummary {
  content: string
}

export interface SearchHit extends NoteSummary {
  score: number
  snippet: string
}

/** An error whose message is safe and useful to show to the model. */
export class VaultError extends Error {}

const NOTE_EXTENSION = '.md'
const MAX_NOTE_BYTES = 1_000_000

/**
 * A folder of Markdown notes.
 *
 * Every path that comes from the model goes through `resolve`, which is the security
 * boundary of this server: whatever the model asks for, nothing outside the vault root is
 * read or written, including through `..` segments, absolute paths and symlinks.
 */
export class NoteVault {
  private constructor(private readonly root: string) {}

  static async open(root: string): Promise<NoteVault> {
    let real: string
    try {
      real = await realpath(root)
    } catch {
      throw new VaultError(`Notes folder not found: ${root}`)
    }
    if (!(await stat(real)).isDirectory()) throw new VaultError(`Not a folder: ${root}`)
    return new NoteVault(real)
  }

  private async resolve(notePath: string): Promise<string> {
    if (typeof notePath !== 'string' || notePath.trim() === '' || notePath.includes('\0')) {
      throw new VaultError('A note path is required, for example "projects/ideas.md".')
    }
    if (path.extname(notePath).toLowerCase() !== NOTE_EXTENSION) {
      throw new VaultError(`Only ${NOTE_EXTENSION} notes are supported: "${notePath}".`)
    }
    const absolute = path.resolve(this.root, notePath)
    if (!this.isInside(absolute)) {
      throw new VaultError(`"${notePath}" is outside the notes folder.`)
    }
    // A symlink inside the vault may point anywhere. Check where the deepest existing
    // ancestor really lives, which also covers notes that do not exist yet.
    let existing = absolute
    for (;;) {
      try {
        const real = await realpath(existing)
        // The walk can reach the root itself (a new note directly inside it).
        if (real !== this.root && !this.isInside(real)) {
          throw new VaultError(`"${notePath}" is outside the notes folder.`)
        }
        break
      } catch (error) {
        if (error instanceof VaultError) throw error
        const parent = path.dirname(existing)
        if (parent === existing) break
        existing = parent
      }
    }
    return absolute
  }

  private isInside(absolute: string): boolean {
    const relative = path.relative(this.root, absolute)
    return relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative)
  }

  private relative(absolute: string): string {
    return path.relative(this.root, absolute).split(path.sep).join('/')
  }

  async list(tag?: string): Promise<NoteSummary[]> {
    const entries = await readdir(this.root, { recursive: true, withFileTypes: true })
    const notes: NoteSummary[] = []
    for (const entry of entries) {
      if (!entry.isFile() || path.extname(entry.name).toLowerCase() !== NOTE_EXTENSION) continue
      const relative = this.relative(path.join(entry.parentPath, entry.name))
      // Hidden folders (.git, .obsidian, .trash) are tooling, not notes.
      if (relative.split('/').some((segment) => segment.startsWith('.'))) continue
      const note = await this.read(relative)
      if (!tag || note.tags.includes(normalizeTag(tag))) notes.push(summary(note))
    }
    return notes.sort((a, b) => a.path.localeCompare(b.path))
  }

  async read(notePath: string): Promise<Note> {
    const absolute = await this.resolve(notePath)
    let content: string
    let modified: Date
    try {
      const info = await stat(absolute)
      if (info.size > MAX_NOTE_BYTES) {
        throw new VaultError(`"${notePath}" is larger than 1 MB and was not read.`)
      }
      modified = info.mtime
      content = await readFile(absolute, 'utf8')
    } catch (error) {
      if (error instanceof VaultError) throw error
      throw new VaultError(`Note not found: "${notePath}". Use search_notes or list_notes to find it.`)
    }
    return {
      path: this.relative(absolute),
      title: extractTitle(content, notePath),
      tags: extractTags(content),
      modified: modified.toISOString(),
      content,
    }
  }

  async create(notePath: string, content: string): Promise<Note> {
    const absolute = await this.resolve(notePath)
    await mkdir(path.dirname(absolute), { recursive: true })
    try {
      // 'wx' fails if the file exists, so a note is never overwritten by accident.
      await writeFile(absolute, ensureTrailingNewline(content), { encoding: 'utf8', flag: 'wx' })
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'EEXIST') {
        throw new VaultError(`"${notePath}" already exists. Use append_to_note to add to it.`)
      }
      throw error
    }
    return this.read(notePath)
  }

  async append(notePath: string, content: string): Promise<Note> {
    const note = await this.read(notePath)
    const absolute = await this.resolve(notePath)
    const separator = note.content.endsWith('\n\n') ? '' : note.content.endsWith('\n') ? '\n' : '\n\n'
    await writeFile(absolute, note.content + separator + ensureTrailingNewline(content), 'utf8')
    return this.read(notePath)
  }

  async tags(): Promise<{ tag: string; notes: number }[]> {
    const counts = new Map<string, number>()
    for (const note of await this.list()) {
      for (const tag of note.tags) counts.set(tag, (counts.get(tag) ?? 0) + 1)
    }
    return [...counts]
      .map(([tag, notes]) => ({ tag, notes }))
      .sort((a, b) => b.notes - a.notes || a.tag.localeCompare(b.tag))
  }

  /** Ranked keyword search. Title and tag matches weigh more than body matches. */
  async search(query: string, limit = 8): Promise<SearchHit[]> {
    const terms = tokenize(query)
    if (terms.length === 0) throw new VaultError('The search query has no searchable words.')
    const hits: (SearchHit & { matched: number })[] = []
    for (const item of await this.list()) {
      const note = await this.read(item.path)
      const title = tokenize(note.title)
      const body = tokenize(note.content)
      let score = 0
      let matched = 0
      for (const term of terms) {
        const inBody = body.filter((word) => word === term).length
        const inTitle = title.includes(term)
        const inTags = note.tags.includes(term)
        if (inBody || inTitle || inTags) matched += 1
        score += Math.log1p(inBody) + (inTitle ? 3 : 0) + (inTags ? 2 : 0)
      }
      if (matched === 0) continue
      hits.push({ ...summary(note), score: Number(score.toFixed(3)), snippet: snippet(note.content, terms), matched })
    }
    // Coverage first: a note matching every term beats one repeating a single term many times.
    return hits
      .sort((a, b) => b.matched - a.matched || b.score - a.score || a.path.localeCompare(b.path))
      .slice(0, limit)
      .map(({ matched: _matched, ...hit }) => hit)
  }
}

function summary({ path, title, tags, modified }: Note): NoteSummary {
  return { path, title, tags, modified }
}

function ensureTrailingNewline(text: string): string {
  return text.endsWith('\n') ? text : `${text}\n`
}

export function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
}

function normalizeTag(tag: string): string {
  return tag.replace(/^#/, '').toLowerCase()
}

function splitFrontmatter(content: string): { frontmatter: string; body: string } {
  const match = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(content)
  return match ? { frontmatter: match[1] ?? '', body: content.slice(match[0].length) } : { frontmatter: '', body: content }
}

export function extractTitle(content: string, notePath: string): string {
  const { frontmatter, body } = splitFrontmatter(content)
  const fromFrontmatter = /^title:\s*(.+)$/m.exec(frontmatter)?.[1]
  if (fromFrontmatter) return fromFrontmatter.trim().replace(/^["']|["']$/g, '')
  const heading = /^#\s+(.+)$/m.exec(body)?.[1]
  return heading?.trim() ?? path.basename(notePath, NOTE_EXTENSION)
}

/** Tags from frontmatter (`tags: [a, b]` or a YAML list) and inline `#tags` in the body. */
export function extractTags(content: string): string[] {
  const { frontmatter, body } = splitFrontmatter(content)
  const tags = new Set<string>()
  const inline = /^tags:\s*\[(.*)\]\s*$/m.exec(frontmatter)?.[1]
  const block = /^tags:\s*\r?\n((?:\s*-\s*.+\r?\n?)+)/m.exec(frontmatter)?.[1]
  const single = /^tags:\s*([^[\s].*)$/m.exec(frontmatter)?.[1]
  const declared = inline?.split(',') ?? block?.split('\n').map((line) => line.replace(/^\s*-\s*/, '')) ?? single?.split(',') ?? []
  for (const tag of declared) {
    const clean = normalizeTag(tag.trim().replace(/^["']|["']$/g, ''))
    if (clean) tags.add(clean)
  }
  const withoutCode = body.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '')
  for (const match of withoutCode.matchAll(/(?<![\w/#])#([\p{L}][\p{L}\p{N}_/-]*)/gu)) {
    if (match[1]) tags.add(match[1].toLowerCase())
  }
  return [...tags].sort()
}

function snippet(content: string, terms: string[]): string {
  const { body } = splitFrontmatter(content)
  const lines = body.split('\n').map((line) => line.trim()).filter(Boolean)
  const best = lines
    .map((line) => ({ line, hits: tokenize(line).filter((word) => terms.includes(word)).length }))
    .sort((a, b) => b.hits - a.hits)[0]
  const text = best && best.hits > 0 ? best.line : (lines[0] ?? '')
  return text.length > 200 ? `${text.slice(0, 197)}...` : text
}
