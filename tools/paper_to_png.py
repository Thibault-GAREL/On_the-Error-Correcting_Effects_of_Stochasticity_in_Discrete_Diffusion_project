"""Render the report and its supplement (paper/main.pdf, paper/supplement.pdf) as PNG for the README.

The README shows page 1 of the report and hides the other pages, and the supplement, in
<details> blocks. paper/_compile.ps1 calls this script after each build, so the README
images never lag behind the PDFs.

Usage (basic_env, which has PyMuPDF), from anywhere:
    python tools/paper_to_png.py
"""
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "paper"
DPI = 150  # A4 page -> 1240 px wide, sharp enough on GitHub, about 300 Ko a page
DOCUMENTS = {"page": ROOT / "paper" / "main.pdf", "supplement": ROOT / "paper" / "supplement.pdf"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for prefix, pdf in DOCUMENTS.items():
        for old in OUT.glob(f"{prefix}-*.png"):  # a shorter PDF must not leave stale pages behind
            old.unlink()
        with fitz.open(pdf) as doc:
            for number, page in enumerate(doc, start=1):
                target = OUT / f"{prefix}-{number}.png"
                page.get_pixmap(dpi=DPI).save(target)
                print(f"{target.relative_to(ROOT)}  {target.stat().st_size // 1024} Ko")
            print(f"{pdf.name}: {doc.page_count} pages, update the README <details> if this number changed")


if __name__ == "__main__":
    main()
