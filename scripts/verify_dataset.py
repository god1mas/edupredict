"""Read-only verification of the original Kaggle Dataset 2 CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/raw/StudentPerformanceFactors.csv"
DEFAULT_OUTPUT = ROOT / "results/metrics/dataset_verification.json"
SOURCE = "https://www.kaggle.com/datasets/lainguyn123/student-performance-factors"
EXPECTED_COLUMNS = [
    "Hours_Studied",
    "Attendance",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Sleep_Hours",
    "Previous_Scores",
    "Motivation_Level",
    "Internet_Access",
    "Tutoring_Sessions",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Physical_Activity",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
    "Exam_Score",
]
NUMERIC_COLUMNS = {
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Exam_Score",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path) -> dict:
    result = {
        "source": SOURCE,
        "file": str(path.resolve()),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected": {"rows": 6607, "columns": 20, "target": "Exam_Score", "input_features": 19},
        "checks": {},
    }
    checks = result["checks"]
    checks["file_exists"] = path.is_file()
    if not path.is_file():
        result["error"] = "Raw CSV not found. Download the original Kaggle CSV to data/raw/."
        result["status"] = "FAIL"
        return result

    result["file_size_bytes"] = path.stat().st_size
    result["sha256"] = sha256(path)
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        raw_header = next(csv.reader(source), [])
    result["raw_header"] = raw_header
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        checks["readable_csv"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "FAIL"
        return result

    checks["readable_csv"] = True
    rows, columns = frame.shape
    names = list(frame.columns)
    result["shape"] = {"rows": rows, "columns": columns, "input_features": columns - 1}
    result["columns"] = [{
        "name": name,
        "dtype": str(frame[name].dtype),
        "missing": int(frame[name].isna().sum()),
    } for name in names]
    result["missing_values_total"] = int(frame.isna().sum().sum())
    result["missing_values_by_column"] = {
        name: int(count) for name, count in frame.isna().sum().items()
    }
    result["duplicate_records"] = int(frame.duplicated().sum())

    checks["expected_rows"] = rows == 6607
    checks["expected_columns"] = columns == 20
    checks["target_column"] = "Exam_Score" in names
    checks["input_feature_count"] = columns - 1 == 19
    checks["unique_column_names"] = len(raw_header) == len(set(raw_header))
    checks["expected_column_names_and_order"] = raw_header == EXPECTED_COLUMNS and names == EXPECTED_COLUMNS
    checks["expected_data_types"] = all(
        pd.api.types.is_numeric_dtype(frame[name]) if name in NUMERIC_COLUMNS
        else pd.api.types.is_object_dtype(frame[name]) or pd.api.types.is_string_dtype(frame[name])
        for name in names
    )

    if "Exam_Score" in names and pd.api.types.is_numeric_dtype(frame["Exam_Score"]):
        target = frame["Exam_Score"]
        stats = target.describe()
        result["target_statistics"] = {
            "count": int(stats["count"]),
            "missing": int(target.isna().sum()),
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
            "min": float(stats["min"]),
            "q25": float(stats["25%"]),
            "median": float(stats["50%"]),
            "q75": float(stats["75%"]),
            "max": float(stats["max"]),
        }
        checks["target_numeric_and_complete"] = bool(target.notna().all())
    else:
        checks["target_numeric_and_complete"] = False

    result["status"] = "PASS" if all(checks.values()) else "FAIL"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = verify(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": result["checks"],
                      "output": str(args.output)}, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
