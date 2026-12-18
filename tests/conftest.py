import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_lab(lab_dir: str) -> ModuleType:
    """Import labs/<lab_dir>/solution.py, or exercise.py when LAB_TARGET=exercise."""
    target = os.environ.get("LAB_TARGET", "solution")
    if target not in ("solution", "exercise"):
        raise ValueError(f"LAB_TARGET must be 'solution' or 'exercise', got {target!r}")
    return importlib.import_module(f"labs.{lab_dir}.{target}")
