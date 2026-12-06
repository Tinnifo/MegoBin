"""The commands in the docs can be pasted into a terminal as they are.

zsh, the shell of a Mac, does not treat ``#`` as the start of a comment at the
prompt: its option ``interactivecomments`` is off unless the user switched it
on. So a comment after a command reaches the command as more words
(``pixi install  # CPU by default`` fails with ``unexpected argument '#'``),
and a line that is only a comment is run as a command named ``#``.

Shell blocks in the docs therefore carry no comments. What a comment would
say stands in the text beside the block, or in a table.
"""

import re
from pathlib import Path

REPO = Path(__file__).parent.parent
SHELL = {"bash", "sh", "shell", "zsh", "console"}


def shell_lines(text: str):
    """Yield ``(line number, line)`` for every line inside a fenced shell block."""
    language = None
    for number, line in enumerate(text.splitlines(), 1):
        fence = re.match(r"^\s*```(\w*)\s*$", line)
        if fence:
            language = fence.group(1).lower() if language is None else None
        elif language in SHELL:
            yield number, line


def has_comment(line: str) -> bool:
    """True for a line that is a comment, or that ends in one."""
    return line.lstrip().startswith("#") or re.search(r"\s#(\s|$)", line) is not None


def test_the_check_itself_finds_comments():
    text = """\
```bash
pixi install   # builds the environment
# a note
pixi run testrun
grep '#' notes.txt
```
```
an output block  # is not a shell block
```
"""
    found = [line for _number, line in shell_lines(text) if has_comment(line)]
    assert found == ["pixi install   # builds the environment", "# a note"]


def test_shell_blocks_in_the_docs_have_no_comments():
    # The notebooks are Python files whose text cells hold shell blocks as well.
    pages = [
        REPO / "README.md",
        REPO / "CHANGES.md",
        *sorted((REPO / "docs").rglob("*.md")),
        *sorted((REPO / "notebooks").glob("*.py")),
    ]
    found = [
        f"{page.relative_to(REPO)}:{number}: {line.strip()}"
        for page in pages
        if page.is_file()
        for number, line in shell_lines(page.read_text())
        if has_comment(line)
    ]
    assert not found, (
        "A shell block in the docs has a # comment. zsh hands it to the command "
        "when the line is pasted. Move the note into the text beside the block:\n"
        + "\n".join(found)
    )
