"""Tests import the modules in src/ (and lightgbm from .deps/); they build their own toy inputs."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".deps"), str(Path(__file__).resolve().parent)]
