"""Render the pages of the report (paper/main.pdf) as PNG for the README.

The README shows page 1 and hides the other pages in a <details>. paper/_compile.ps1
calls this script after each build, so the README images never lag behind the PDF.

Usage (basic_env, which has PyMuPDF), from anywhere:
    python tools/paper_to_png.py
"""
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "paper" / "main.pdf"
OUT = ROOT / "assets" / "paper"
DPI = 150  # A4 page -> 1240 px wide, sharp enough on GitHub, about 300 Ko a page


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("page-*.png"):  # a shorter report must not leave stale pages behind
        old.unlink()
    with fitz.open(PDF) as doc:
        for number, page in enumerate(doc, start=1):
            target = OUT / f"page-{number}.png"
            page.get_pixmap(dpi=DPI).save(target)
            print(f"{target.relative_to(ROOT)}  {target.stat().st_size // 1024} Ko")
        print(f"{doc.page_count} pages: update the <details> of the README if this number changed")


if __name__ == "__main__":
    main()
