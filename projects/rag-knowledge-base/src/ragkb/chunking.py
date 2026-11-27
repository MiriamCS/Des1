"""Markdown-aware chunking.

Documents are split on headings first, so a chunk never straddles two sections, and
each chunk remembers its heading trail ("Guide > Setup"). Sections longer than
`chunk_size` are split on paragraph boundaries with a character overlap, so a sentence
that lands on a boundary is still retrievable from both sides.
"""

import re

from .models import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
# Lines that must keep their own line: lists, tables, quotes, indented code.
_STRUCTURAL = re.compile(r"^(\s{4,}|\s*([-*+>|]|\d+[.)])\s)")


def _reflow(body: str) -> str:
    """Join soft-wrapped prose lines; leave code fences, lists and tables untouched."""
    out: list[str] = []
    in_fence = False
    previous_is_prose = False
    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            previous_is_prose = False
            continue
        is_prose = bool(line.strip()) and not in_fence and not _STRUCTURAL.match(line)
        if is_prose and previous_is_prose:
            out[-1] = f"{out[-1].rstrip()} {line.strip()}"
        else:
            out.append(line)
        previous_is_prose = is_prose
    return "\n".join(out)


def _sections(text: str) -> list[tuple[str, str]]:
    """Return (heading trail, body) pairs. Headings inside code fences are ignored."""
    trail: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            level = len(match.group(1))
            trail = [(lvl, name) for lvl, name in trail if lvl < level]
            trail.append((level, match.group(2)))
            sections.append((" > ".join(name for _, name in trail), []))
        else:
            sections[-1][1].append(line)
    bodies = [(h, _reflow("\n".join(body)).strip()) for h, body in sections]
    return [(h, body) for h, body in bodies if body]


def _split_long(body: str, size: int, overlap: int) -> list[str]:
    if len(body) <= size:
        return [body]
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # A single paragraph longer than the budget is hard-wrapped on whitespace.
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            head, paragraph = paragraph[:cut].strip(), paragraph[cut:].strip()
            if current:
                pieces.append(current)
                current = ""
            pieces.append(head)
        if current and len(current) + len(paragraph) + 2 > size:
            pieces.append(current)
            tail = current[-overlap:] if overlap else ""
            # Start the overlap on a word boundary.
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = f"{tail}\n\n{paragraph}" if tail else paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(text: str, *, chunk_size: int = 900, chunk_overlap: int = 150) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        for piece in _split_long(body, chunk_size, chunk_overlap):
            chunks.append(Chunk(ordinal=len(chunks), heading=heading, content=piece))
    return chunks
