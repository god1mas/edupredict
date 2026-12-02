"""Download the original Kaggle Dataset 2 archive and extract its CSV unchanged."""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/raw/StudentPerformanceFactors.csv"
URL = "https://www.kaggle.com/api/v1/datasets/download/lainguyn123/student-performance-factors"


def main() -> int:
    if DESTINATION.exists():
        print(f"Already present; refusing to overwrite: {DESTINATION}")
        return 0
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "EduPredict/1.0"})
    try:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "dataset.zip"
            with urllib.request.urlopen(request, timeout=90) as response:
                with archive_path.open("wb") as archive:
                    shutil.copyfileobj(response, archive)
            with zipfile.ZipFile(archive_path) as archive:
                candidates = [name for name in archive.namelist()
                              if Path(name).name == "StudentPerformanceFactors.csv"]
                if len(candidates) != 1:
                    raise ValueError(f"Expected exactly one StudentPerformanceFactors.csv; found {candidates}")
                with archive.open(candidates[0]) as source, DESTINATION.open("xb") as target:
                    shutil.copyfileobj(source, target)
        print(f"Downloaded original CSV: {DESTINATION}")
        return 0
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
        DESTINATION.unlink(missing_ok=True)
        print(f"Dataset download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("If Kaggle requires authentication, download the original dataset from its page "
              "and place StudentPerformanceFactors.csv in data/raw/.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
