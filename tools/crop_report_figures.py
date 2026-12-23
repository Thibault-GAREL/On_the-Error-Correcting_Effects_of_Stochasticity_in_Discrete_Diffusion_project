"""Cut the figures of the report out of the slides, as vector PDF.

The report reuses the exact figures of the talk. PowerPoint exports the deck to PDF,
then each figure is a clip of one slide page (in points, the slide is 720 x 405).

Usage (basic_env), from the project root:
    python tools/crop_report_figures.py
"""
import sys
import tempfile
from pathlib import Path

import fitz  # PyMuPDF

sys.path.insert(0, r"C:\Users\garel\.claude\skills\thibault-slides\scripts")
from render import export_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "presentation" / "GENAI - Error correction in discrete diffusion - v15.pptx"
OUT = ROOT / "paper" / "assets"

# name: (slide number, x0, y0, x1, y1)
CROPS = {
    "where_is_our_paper": (7, 40, 88, 678, 356),
    "d3pm_noises": (6, 44, 90, 678, 352),
    "two_errors": (9, 34, 90, 678, 354),
    "redundant_transitions": (10, 44, 92, 676, 350),
    "contraction": (11, 38, 90, 676, 356),
    "tradeoff": (12, 44, 96, 676, 354),
    "samplers": (13, 44, 90, 676, 352),
    "paper_results": (14, 44, 96, 676, 358),
    "paper_fid": (15, 44, 92, 676, 356),
    "my_pipeline": (16, 36, 96, 676, 316),
    "my_score": (17, 44, 148, 676, 302),
    "my_digits": (18, 44, 78, 676, 324),
    "my_cost": (19, 44, 92, 676, 356),
    "my_dose": (20, 44, 96, 676, 354),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = Path(tempfile.mkdtemp(prefix="report_figs_")) / "deck.pdf"
    export_pdf(DECK, pdf, quiet=True)
    with fitz.open(str(pdf)) as deck:
        for name, (slide, x0, y0, x1, y1) in CROPS.items():
            clip = fitz.Rect(x0, y0, x1, y1)
            out = fitz.open()
            page = out.new_page(width=clip.width, height=clip.height)
            page.show_pdf_page(page.rect, deck, slide - 1, clip=clip)
            out.save(str(OUT / f"{name}.pdf"), garbage=4, deflate=True)
            print(f"slide {slide:02d} -> {name}.pdf")


if __name__ == "__main__":
    main()
