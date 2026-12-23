"""Crop the original figures and tables of the paper (nothing is redrawn).

Usage (basic_env), from the project root:
    python presentation/scripts/crop_paper_figures.py
"""
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
PDF = next(ROOT.parent.glob("Paper - *.pdf"))  # the paper stays at the project root
OUT = ROOT / "figures" / "paper"

# name: (page, crop box in PDF points)
CROPS = {
    "fig1a_redundant_transitions": (2, (108, 71, 278, 171)),
    "fig1bcd_samplers": (2, (278, 71, 504, 171)),
    "fig1e_cifar10_celeba_fid": (2, (106, 172, 504, 324)),
    "fig2_1d_experiment": (6, (104, 71, 506, 154)),
    "fig3_gaussians_w1": (8, (106, 468, 506, 628)),
    "table1_masked_language": (8, (106, 72, 506, 174)),
    "table3_cifar10": (27, (236, 117, 376, 382)),
    "table4_celeba": (27, (236, 385, 376, 650)),
    "table9_uniform_language": (36, (146, 100, 464, 193)),
}

OUT.mkdir(parents=True, exist_ok=True)
with fitz.open(PDF) as doc:
    for name, (page, box) in CROPS.items():
        pix = doc[page - 1].get_pixmap(clip=fitz.Rect(box), dpi=450)
        pix.save(OUT / f"{name}.png")
        print(f"{name}.png  {pix.width} x {pix.height}")
