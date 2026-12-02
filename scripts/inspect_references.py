"""Print text from the provided PDF and PowerPoint for source review."""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "docs/references"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    reader = PdfReader(REFERENCES / "research_paper.pdf")
    print(f"PDF pages: {len(reader.pages)}")
    for page_number in (3, 4, 5, 6, 10, 11, 14, 15):
        if page_number < len(reader.pages):
            print(f"\n=== PDF PAGE {page_number + 1} ===")
            print((reader.pages[page_number].extract_text() or "")[:5000])

    with zipfile.ZipFile(REFERENCES / "review_presentation.pptx") as archive:
        slides = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda name: int(re.search(r"slide(\d+)", name).group(1)),
        )
        print(f"\nPresentation slides: {len(slides)}")
        for name in slides:
            root = ElementTree.fromstring(archive.read(name))
            texts = [node.text for node in root.iter()
                     if node.tag.endswith("}t") and node.text]
            print(f"\n=== {name} ===\n" + " | ".join(texts))


if __name__ == "__main__":
    main()
