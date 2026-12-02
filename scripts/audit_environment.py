"""Record runtime resources and verify direct dependency imports."""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/metrics/environment_audit.json"
PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "xgboost": "xgboost",
    "catboost": "catboost",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "shap": "shap",
    "lime": "lime",
    "joblib": "joblib",
    "streamlit": "streamlit",
    "jupyter": "jupyter",
    "pytest": "pytest",
}


class MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in (
            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
            "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"
        )
    ]


def main() -> int:
    memory = MemoryStatus()
    memory.dwLength = ctypes.sizeof(memory)
    memory_ok = bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)))
    disk = shutil.disk_usage(ROOT)
    git = subprocess.run(["git", "--version"], capture_output=True, text=True, check=False)
    dependencies = {}
    for package, module in PACKAGES.items():
        entry = {"version": importlib.metadata.version(package)}
        try:
            importlib.import_module(module)
            entry["import_ok"] = True
        except Exception as exc:
            entry["import_ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        dependencies[package] = entry
    report = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "git_version": git.stdout.strip() if git.returncode == 0 else None,
        "cpu_logical_count": __import__("os").cpu_count(),
        "memory_total_bytes": memory.ullTotalPhys if memory_ok else None,
        "memory_available_bytes": memory.ullAvailPhys if memory_ok else None,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "venv_active": Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(),
        "python_311_note": "Python 3.11 is registered but its WindowsApps executable returned Access is denied; Python 3.14.5 used.",
        "dependencies": dependencies,
    }
    report["status"] = "PASS" if (
        report["venv_active"] and memory_ok and git.returncode == 0
        and all(item["import_ok"] for item in dependencies.values())
    ) else "FAIL"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "python": report["python_version"],
                      "dependency_imports": {k: v["import_ok"] for k, v in dependencies.items()}}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
