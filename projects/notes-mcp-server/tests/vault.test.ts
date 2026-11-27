import { mkdir, mkdtemp, readFile, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { beforeEach, describe, expect, it } from 'vitest'
import { extractTags, extractTitle, NoteVault, VaultError } from '../src/vault.js'
import { tempNotes } from './helpers.js'

let dir: string
let vault: NoteVault

beforeEach(async () => {
  dir = await tempNotes()
  vault = await NoteVault.open(dir)
})

describe('reading', () => {
  it('lists notes recursively with titles and tags', async () => {
    const notes = await vault.list()
    expect(notes.map((n) => [n.path, n.title, n.tags])).toEqual([
      ['projects/database-notes.md', 'Database notes', ['learning', 'postgres']],
      ['projects/garden.md', 'Balcony garden', ['home']],
      ['reading-list.md', 'Reading list', ['books', 'learning']],
    ])
  })

  it('filters by tag, with or without the hash, and counts tags', async () => {
    expect((await vault.list('#Learning')).map((n) => n.path)).toEqual([
      'projects/database-notes.md',
      'reading-list.md',
    ])
    expect(await vault.tags()).toEqual([
      { tag: 'learning', notes: 2 },
      { tag: 'books', notes: 1 },
      { tag: 'home', notes: 1 },
      { tag: 'postgres', notes: 1 },
    ])
  })

  it('skips hidden folders and files that are not notes', async () => {
    await mkdir(path.join(dir, '.obsidian'))
    await writeFile(path.join(dir, '.obsidian', 'cache.md'), '# cache')
    await writeFile(path.join(dir, 'photo.png'), 'x')
    expect(await vault.list()).toHaveLength(3)
  })

  it('explains how to recover when a note does not exist', async () => {
    await expect(vault.read('nope.md')).rejects.toThrow(/Note not found.*search_notes/)
  })
})

describe('search', () => {
  it('ranks title and tag matches first and returns the matching line', async () => {
    const hits = await vault.search('partial index')
    expect(hits[0]?.path).toBe('projects/database-notes.md')
    expect(hits[0]?.snippet).toMatch(/^A partial index only covers/)
    expect(hits).toHaveLength(1)
  })

  it('prefers notes that match every term', async () => {
    await writeFile(path.join(dir, 'spam.md'), `# Spam\n\n${'tomatoes '.repeat(50)}`)
    const hits = await vault.search('tomatoes sun')
    expect(hits.map((h) => h.path)).toEqual(['projects/garden.md', 'spam.md'])
  })

  it('respects the limit and rejects queries with no words', async () => {
    expect(await vault.search('notes learning books home', 2)).toHaveLength(2)
    await expect(vault.search('?!')).rejects.toThrow(VaultError)
    expect(await vault.search('zzzz')).toEqual([])
  })
})

describe('writing', () => {
  it('creates notes in new folders and never overwrites', async () => {
    const note = await vault.create('meetings/standup.md', '# Standup\n\nShipped search. #work')
    expect(note).toMatchObject({ path: 'meetings/standup.md', title: 'Standup', tags: ['work'] })
    await expect(vault.create('meetings/standup.md', 'other')).rejects.toThrow(/already exists.*append_to_note/)
    expect(await readFile(path.join(dir, 'meetings/standup.md'), 'utf8')).toBe('# Standup\n\nShipped search. #work\n')
  })

  it('appends with exactly one blank line and keeps existing text', async () => {
    await vault.append('projects/garden.md', 'Basil goes next to the tomatoes.')
    const text = await readFile(path.join(dir, 'projects/garden.md'), 'utf8')
    expect(text.endsWith('not at night.\n\nBasil goes next to the tomatoes.\n')).toBe(true)
    await expect(vault.append('missing.md', 'x')).rejects.toThrow(/Note not found/)
  })
})

describe('path safety', () => {
  it.each([
    '../outside.md',
    'projects/../../outside.md',
    '/etc/passwd.md',
    'notes\0.md',
    '',
    'secrets.txt',
    'projects',
  ])('rejects %j', async (bad) => {
    await expect(vault.read(bad)).rejects.toThrow(VaultError)
    await expect(vault.create(bad, 'x')).rejects.toThrow(VaultError)
  })

  it('does not follow symlinks out of the notes folder', async () => {
    const outside = await mkdtemp(path.join(tmpdir(), 'outside-'))
    await writeFile(path.join(outside, 'secret.md'), '# Secret')
    await symlink(path.join(outside, 'secret.md'), path.join(dir, 'link.md'))
    await symlink(outside, path.join(dir, 'linked-folder'))

    await expect(vault.read('link.md')).rejects.toThrow(/outside the notes folder/)
    await expect(vault.read('linked-folder/secret.md')).rejects.toThrow(/outside the notes folder/)
    await expect(vault.create('linked-folder/new.md', 'x')).rejects.toThrow(/outside the notes folder/)
    await expect(readFile(path.join(outside, 'new.md'))).rejects.toThrow()
  })

  it('fails clearly when the folder does not exist', async () => {
    await expect(NoteVault.open(path.join(dir, 'missing'))).rejects.toThrow(/Notes folder not found/)
  })
})

describe('metadata parsing', () => {
  it('reads the title from frontmatter, then the first heading, then the file name', () => {
    expect(extractTitle('---\ntitle: "From FM"\n---\n# Heading', 'a.md')).toBe('From FM')
    expect(extractTitle('text\n# Heading\n', 'a.md')).toBe('Heading')
    expect(extractTitle('no heading', 'folder/my-note.md')).toBe('my-note')
  })

  it('collects frontmatter and inline tags but not headings, code or URLs', () => {
    const content = [
      '---', 'tags: [Alpha, "beta"]', '---',
      '# Heading is not a tag',
      'Inline #gamma and #nested/tag, issue #123, url https://x.dev/#anchor',
      '`#code` and', '```', '#fenced', '```',
    ].join('\n')
    expect(extractTags(content)).toEqual(['alpha', 'beta', 'gamma', 'nested/tag'])
    expect(extractTags('---\ntags: solo\n---\n')).toEqual(['solo'])
  })
})
