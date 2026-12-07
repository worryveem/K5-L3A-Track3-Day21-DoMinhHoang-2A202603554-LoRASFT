"""Shared bits for the step scripts: repo root on sys.path, offline-friendly HF, small printing helpers."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# The step scripts print Vietnamese text; use UTF-8 on Windows consoles that default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GREEN, GREY, RED, BOLD, END = "\033[42;30m", "\033[90m", "\033[41;97m", "\033[1m", "\033[0m"


def banner(text):
    print(f"\n{BOLD}== {text} =={END}")
