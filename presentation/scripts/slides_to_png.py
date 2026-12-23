"""Turn the talk deck into the README screenshots.

Exports the slides with PowerPoint (deck opened read only, never saved), cuts the
bottom banner, and saves the PNGs listed in NAMES in assets/slides/.
With --pdf, also saves the whole deck as PDF, the way PowerPoint prints it.

Usage (basic_env, Windows, PowerPoint installed), from the project root:
    python presentation/scripts/slides_to_png.py
    python presentation/scripts/slides_to_png.py --pdf
"""
import argparse
import os
import tempfile
from pathlib import Path

import win32com.client
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

DECK = Path("presentation/GENAI - Error correction in discrete diffusion - v16.pptx")
SLIDE_COUNT = 26

# Slide number -> file name in assets/slides/ (title, GitHub and closing slides left out, the backup slide 26 kept)
NAMES = {
    2: "02-outline",
    6: "06-discrete-noise",
    7: "07-where-is-our-paper",
    8: "08-question",
    9: "09-two-errors",
    10: "10-redundant-transitions",
    11: "11-contraction",
    12: "12-tradeoff",
    13: "13-three-samplers",
    14: "14-paper-where",
    15: "15-paper-how-much",
    16: "16-my-test",
    17: "17-score",
    18: "18-digits",
    19: "19-cost",
    20: "20-dose",
    21: "21-limits",
    22: "22-conclusion",
    23: "23-what-it-changes",
    26: "26-backup-score",
}

EXPORT_SIZE = (2560, 1440)  # 16:9, rendered big then downscaled for sharp text
OUT_WIDTH = 1920
BANNER_TOP = 810 / 900  # the bottom banner starts at 90 % of the slide height


def export_slides(pptx: Path, tmp: Path, pdf: Path | None) -> int:
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(pptx.resolve()), True, False, False)  # ReadOnly, Untitled, WithWindow
    try:
        count = pres.Slides.Count
        for i in NAMES:
            pres.Slides(i).Export(str(tmp / f"slide-{i:02d}.png"), "PNG", *EXPORT_SIZE)
            print(f"exported slide {i}/{count}", flush=True)
        if pdf is not None:
            pres.SaveAs(str(pdf.resolve()), 32)  # 32 = ppSaveAsPDF
            print(f"pdf -> {pdf}  {pdf.stat().st_size // 1024} Ko")
    finally:
        pres.Close()
        app.Quit()
    return count


def crop_and_save(tmp: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for number, name in NAMES.items():
        im = Image.open(tmp / f"slide-{number:02d}.png").convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, round(h * BANNER_TOP)))
        im = im.resize((OUT_WIDTH, round(im.height * OUT_WIDTH / w)), Image.LANCZOS)
        target = out_dir / f"{name}.png"
        im.save(target, optimize=True)
        print(f"{target}  {im.size[0]}x{im.size[1]}  {target.stat().st_size // 1024} Ko")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("assets/slides"))
    parser.add_argument("--pdf", action="store_true", help="also save the deck as PDF next to it")
    args = parser.parse_args()

    pdf = DECK.with_suffix(".pdf") if args.pdf else None
    with tempfile.TemporaryDirectory() as t:
        count = export_slides(DECK, Path(t), pdf)
        assert count == SLIDE_COUNT, f"expected {SLIDE_COUNT} slides, got {count}: update NAMES"
        crop_and_save(Path(t), args.out)


if __name__ == "__main__":
    main()
