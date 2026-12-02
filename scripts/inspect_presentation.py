"""Extract review presentation text without third-party dependencies."""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree


presentation = Path(__file__).resolve().parents[1] / "docs/references/review_presentation.pptx"
with zipfile.ZipFile(presentation) as archive:
    media = [name for name in archive.namelist() if name.startswith("ppt/media/")]
    print(f"Embedded media: {[(name, archive.getinfo(name).file_size) for name in media]}")
    slides = sorted(
        (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
        key=lambda name: int(re.search(r"slide(\d+)", name).group(1)),
    )
    print(f"Slides: {len(slides)}")
    for slide in slides:
        root = ElementTree.fromstring(archive.read(slide))
        text = [node.text for node in root.iter() if node.tag.endswith("}t") and node.text]
        print(f"{slide}: " + " | ".join(text))
