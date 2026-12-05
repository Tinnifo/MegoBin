"""Gives the package its long description, the page that pypi.org shows.

Everything else about the package is in ``pyproject.toml``. The long
description is the README with one kind of change. A link such as
``docs/02-getting-started/installation.md`` works on GitHub and in a clone, and
leads nowhere on pypi.org. So every relative address in the README becomes the
full address of that file on GitHub, at the tag of the release.
"""

import re
import tomllib
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).parent
REPOSITORY = "https://github.com/Tinnifo/MegoBin"
RAW_FILES = "https://raw.githubusercontent.com/Tinnifo/MegoBin"

#: Pictures of which pypi.org gets a smaller copy. The README shows the full
#: picture, which is 6 MB, more than a web page should load.
SMALLER_COPY = {"msc/pipeline.png": "msc/pipeline_1680.png"}

#: An address that already says where it leads: `https://...`, `mailto:...`,
#: `#heading`, `//host/...` or `/path`.
_NOT_RELATIVE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*:|#|/")

_MARKDOWN_PICTURE = re.compile(r'(!\[[^\]]*\]\()([^)\s]+)((?:\s+"[^"]*")?\))')
_MARKDOWN_LINK = re.compile(r'(\]\()([^)\s]+)((?:\s+"[^"]*")?\))')
_HTML_ADDRESS = re.compile(r'\b(src|href)="([^"]+)"')
_CODE_BLOCK = re.compile(r"(```.*?```)", re.DOTALL)


def pypi_readme(readme: str, version: str) -> str:
    """The README as pypi.org should show it for the release ``version``."""
    tag = f"v{version}"

    def page(address: str) -> str:
        """A file or a folder as GitHub shows it. Folders end with a slash."""
        kind = "tree" if address.endswith("/") else "blob"
        return f"{REPOSITORY}/{kind}/{tag}/{address}"

    def picture(address: str) -> str:
        return f"{RAW_FILES}/{tag}/{SMALLER_COPY.get(address, address)}"

    def markdown(full_address):
        def replace(match: re.Match) -> str:
            before, address, after = match.groups()
            if _NOT_RELATIVE.match(address):
                return match.group(0)
            return before + full_address(address) + after

        return replace

    def html(match: re.Match) -> str:
        name, address = match.groups()
        if _NOT_RELATIVE.match(address):
            return match.group(0)
        return f'{name}="{picture(address) if name == "src" else page(address)}"'

    # Text inside a code block is shown as it is written, so it is left alone.
    parts = _CODE_BLOCK.split(readme)
    for index in range(0, len(parts), 2):
        text = _MARKDOWN_PICTURE.sub(markdown(picture), parts[index])
        text = _MARKDOWN_LINK.sub(markdown(page), text)
        parts[index] = _HTML_ADDRESS.sub(html, text)
    return "".join(parts)


if __name__ == "__main__":
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    setup(
        long_description=pypi_readme(
            (ROOT / "README.md").read_text(encoding="utf-8"), project["version"]
        ),
        long_description_content_type="text/markdown",
    )
