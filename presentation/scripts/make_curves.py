"""Build the pgfplots figures of the slides: sketches of slides 9 and 12, charts of slides 11, 19 and 20.

presentation/figures/curves_slides.tex holds every figure, one per PDF page. This script
compiles it and renders each page to a PNG for the deck, so the slides show the same
curves as the report (paper/figures/fig_tradeoff.tex and fig_contraction.tex).

Usage (basic_env, which has PyMuPDF), from the project root:
    python presentation/scripts/make_curves.py
"""
import os
import subprocess
import tempfile
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "presentation" / "figures" / "curves_slides.tex"
OUT = ROOT / "presentation" / "figures" / "images"
NAMES = ["fig_two_errors_slide.png", "fig_tradeoff_slide.png", "fig_cost_slide.png",
         "fig_dose_weak_slide.png", "fig_dose_good_slide.png", "fig_contraction_slide.png"]  # in the order of the PDF pages
DPI = 300


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # run from the figure folder, so that the relative paths to paper/data/ resolve
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        f"-output-directory={tmp}", SOURCE.name], check=True, stdout=subprocess.DEVNULL,
                       cwd=SOURCE.parent)
        pdf = Path(tmp) / (SOURCE.stem + ".pdf")
        with fitz.open(pdf) as doc:
            assert doc.page_count == len(NAMES), f"{doc.page_count} pages, expected {len(NAMES)}"
            for page, name in zip(doc, NAMES):
                target = OUT / name
                page.get_pixmap(dpi=DPI, alpha=False).save(target)
                print(f"{target.relative_to(ROOT)}  {page.rect.width / 72:.2f} x {page.rect.height / 72:.2f} in")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
