#!/usr/bin/env python3
"""Build guide/index.html from guide/_src/*.html (sorted). Edit the parts, never index.html."""
from pathlib import Path

src = Path(__file__).resolve().parent
parts = sorted(p for p in src.glob("*.html"))
html = "".join(p.read_text(encoding="utf-8") for p in parts)
out = src.parent / "index.html"
out.write_text(html, encoding="utf-8")
print(f"{out}  ({len(parts)} parts, {len(html) // 1024} KB)")
