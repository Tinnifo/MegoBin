"""Makes the smaller copy of the README picture that pypi.org shows.

    pixi run small-picture

The README shows ``msc/pipeline.png``, which is about 6 MB. The page on
pypi.org shows ``msc/pipeline_1680.png``, the same picture 1680 pixels wide
(``setup.py`` puts its address into the description of the package).

Run this after ``msc/pipeline.png`` has changed. The copy stores a fingerprint
of the picture it was made from, and a test compares the two
(``tests/test_packaging.py``), so a copy that was forgotten is noticed.
"""

import hashlib
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

FOLDER = Path(__file__).parent
SOURCE = FOLDER / "pipeline.png"
COPY = FOLDER / "pipeline_1680.png"
WIDTH = 1680


def main() -> None:
    picture = Image.open(SOURCE)
    height = round(picture.height * WIDTH / picture.width)
    note = PngInfo()
    note.add_text("source-sha256", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    small = picture.resize((WIDTH, height), Image.Resampling.LANCZOS)
    small.save(COPY, optimize=True, pnginfo=note)
    print(f"{COPY.name}: {WIDTH} x {height} pixels, {COPY.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
