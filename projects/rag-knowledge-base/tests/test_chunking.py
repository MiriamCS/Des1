import pytest

from ragkb.chunking import chunk_markdown

DOC = """# Guide

Intro paragraph.

## Setup

Install it.

### Linux

Use the package manager.

## Usage

Run it.
"""


def test_chunks_follow_headings_and_keep_their_trail():
    chunks = chunk_markdown(DOC)
    assert [c.heading for c in chunks] == [
        "Guide",
        "Guide > Setup",
        "Guide > Setup > Linux",
        "Guide > Usage",
    ]
    assert chunks[2].content == "Use the package manager."
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3]


def test_sibling_heading_replaces_the_previous_one_in_the_trail():
    chunks = chunk_markdown("# A\n\n## B\n\nb\n\n## C\n\nc\n")
    assert [c.heading for c in chunks] == ["A > B", "A > C"]


def test_headings_inside_code_fences_are_not_sections():
    text = "# Title\n\n```bash\n# not a heading\necho hi\n```\n"
    [chunk] = chunk_markdown(text)
    assert chunk.heading == "Title"
    assert "# not a heading" in chunk.content


def test_long_sections_are_split_with_overlap():
    paragraphs = [f"Paragraph {i} " + "word " * 30 for i in range(10)]
    chunks = chunk_markdown(
        "# Long\n\n" + "\n\n".join(paragraphs), chunk_size=400, chunk_overlap=80
    )
    assert len(chunks) > 1
    assert all(len(c.content) <= 400 + 80 + 2 for c in chunks)
    # Nothing is lost: every paragraph marker survives in some chunk.
    joined = " ".join(c.content for c in chunks)
    assert all(f"Paragraph {i} " in joined for i in range(10))
    # Consecutive chunks share text.
    assert chunks[0].content[-40:] in chunks[1].content


def test_a_single_oversized_paragraph_is_hard_wrapped():
    chunks = chunk_markdown("word " * 500, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c.content) <= 300 for c in chunks)


def test_text_without_headings_and_empty_text():
    assert chunk_markdown("just text")[0].heading == ""
    assert chunk_markdown("   \n\n") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_markdown("x", chunk_size=100, chunk_overlap=100)


def test_soft_wrapped_prose_is_reflowed_but_structure_is_kept():
    text = "# T\n\nFirst line\nsecond line.\n\n- item one\n- item two\n\n```py\na = 1\nb = 2\n```\n"
    [chunk] = chunk_markdown(text)
    assert "First line second line." in chunk.content
    assert "- item one\n- item two" in chunk.content
    assert "a = 1\nb = 2" in chunk.content
