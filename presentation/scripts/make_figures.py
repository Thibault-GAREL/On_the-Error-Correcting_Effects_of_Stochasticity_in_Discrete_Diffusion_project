"""Small drawings of the introduction and of part 2 (vector, editable in PowerPoint).

Usage (basic_env), from the project root:
    python presentation/scripts/make_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\garel\.claude\skills\thibault-slides\scripts")

from figkit import SVG, text_width  # noqa: E402

TEAL, TINT, BORDER, GREY = "#007179", "#E6F1F2", "#CCE3E4", "#64748B"
W, H = 480, 164
ORANGE, ORANGE_TX, ORANGE_BG, BLUE, INK = "#F39100", "#B45309", "#FFF4E5", "#1F77B4", "#1E293B"


def _curve(s, d, color=TEAL, sw=3):
    s.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>')


def continuous(path: Path) -> Path:
    """A point slides along a smooth curve, through every value in between."""
    s = SVG(W, H, "A point slides from noise to data")
    _curve(s, "M 60,104 C 150,10 270,150 412,54")
    s.polygon([(424, 46), (405, 48), (414, 63)], TEAL)
    # points of the Bezier curve above
    p = [(60, 104), (150, 10), (270, 150), (412, 54)]
    for k, t in enumerate((0, 0.25, 0.5, 0.75)):
        c = [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3]
        x, y = (sum(ci * pi[j] for ci, pi in zip(c, p)) for j in (0, 1))
        s.circle(x, y, 9, fill=TEAL if k == 0 else TINT, stroke=TEAL, sw=2)
    s.text(60, 144, "noise", size=17, color=GREY, anchor="middle")
    s.text(420, 144, "data", size=17, color=GREY, anchor="middle")
    return s.save(path)


def discrete(path: Path) -> Path:
    """A token jumps from one state to another, with nothing in between (uniform diffusion)."""
    s = SVG(W, H, "A token jumps between states")
    words, w, h, y, gap = ["sky", "dog", "car", "cat"], 92, 46, 72, 24
    x0 = (W - 4 * w - 3 * gap) / 2
    cx = [x0 + k * (w + gap) + w / 2 for k in range(4)]
    for k, word in enumerate(words):
        last = k == 3
        assert text_width(word, 19, True) < w - 8
        s.rect(cx[k] - w / 2, y, w, h, fill=TEAL if last else TINT, stroke=TEAL if last else BORDER, sw=2, rx=10)
        s.text(cx[k], y + h / 2 + 7, word, size=19, bold=True, color="#FFFFFF" if last else TEAL, anchor="middle")
    for a, b in ((0, 1), (1, 3)):
        top = 34 if b - a == 1 else 8
        _curve(s, f"M {cx[a] + 8},{y - 4} C {cx[a] + 24},{top} {cx[b] - 30},{top} {cx[b] - 12},{y - 14}")
        s.polygon([(cx[b] - 5, y - 3), (cx[b] - 21, y - 12), (cx[b] - 5, y - 21)], TEAL)
    s.text(cx[0], 144, "random token", size=17, color=GREY, anchor="middle")
    s.text(cx[3], 144, "data", size=17, color=GREY, anchor="middle")
    return s.save(path)


def two_errors(path: Path) -> Path:
    """Sketch: the nearly deterministic sampler is fast then stuck, the random one is slow then better."""
    s = SVG(613, 440, "Error against the number of steps")
    s.rect(330, 30, 263, 330, fill=ORANGE_BG, rx=0)
    s.text(195, 56, "few steps", size=18, color=GREY, anchor="middle")
    s.text(461, 56, "many steps", size=18, color=GREY, anchor="middle")
    s.arrow([(60, 360), (60, 24)], color=INK, sw=2)
    s.arrow([(60, 360), (598, 360)], color=INK, sw=2)
    s.text(60, 14, "error ↓", size=18, color=INK, anchor="middle")
    s.text(330, 392, "number of steps (NFE)", size=18, color=INK, anchor="middle")
    _curve(s, "M 72,180 C 120,245 170,256 260,256 L 585,256", ORANGE, 4)
    _curve(s, "M 72,84 C 250,90 270,120 330,220 C 370,290 430,322 585,326", BLUE, 4)
    s.text(84, 290, "nearly deterministic (DPF)", size=18, bold=True, color=ORANGE_TX)
    s.text(300, 120, "random (τ-leaping)", size=18, bold=True, color=BLUE)
    return s.save(path)


def balance(path: Path) -> Path:
    """Two states: 5 one way, 3 the other way. DPF keeps only the net flow of 2."""
    s = SVG(461, 296, "Flows between A and B")
    for k, (name, col) in enumerate((("Random", BLUE), ("DPF", ORANGE))):
        y = 20 + k * 144
        s.rect(0, y - 16, 461, 132, fill="#F8F9FA", rx=12)
        s.text(16, y + 12, name, size=19, bold=True, color=BLUE if k == 0 else ORANGE_TX)
        cy = y + 56
        for x, lab in ((130, "A"), (370, "B")):
            s.circle(x, cy, 27, fill="#FFFFFF", stroke=INK, sw=3)
            s.text(x, cy + 8, lab, size=23, bold=True, color=INK, anchor="middle")
        if k == 0:
            s.arrow([(162, cy - 10), (338, cy - 10)], color=col, sw=5)
            s.arrow([(338, cy + 12), (162, cy + 12)], color=col, sw=3)
            s.text(250, cy - 20, "5", size=20, bold=True, color=col, anchor="middle")
            s.text(250, cy + 36, "3", size=20, bold=True, color=col, anchor="middle")
        else:
            s.arrow([(162, cy), (338, cy)], color=col, sw=3)
            s.text(250, cy - 12, "5 − 3 = 2", size=20, bold=True, color=ORANGE_TX, anchor="middle")
            s.text(250, cy + 30, "3 ⇄ 3 removed", size=17, color=GREY, anchor="middle")
    return s.save(path)


def dose(path: Path) -> Path:
    """Slider from nearly deterministic to fully random, with the right dose in between."""
    s = SVG(1149, 152, "The right dose of randomness")
    s.rect(60, 62, 1029, 14, fill="#E2E8F0", rx=7)
    s.rect(400, 62, 349, 14, fill="#02BA30", rx=7)
    for x, col in ((67, ORANGE), (1082, BLUE)):
        s.circle(x, 69, 15, fill=col)
    s.circle(574, 69, 19, fill="#02BA30", stroke="#FFFFFF", sw=4)
    s.text(574, 32, "the right dose", size=24, bold=True, color="#15803D", anchor="middle")
    s.text(50, 112, "Nearly deterministic (DPF)", size=20, bold=True, color=ORANGE_TX)
    s.text(50, 138, "fast, but errors pile up", size=18, color=GREY)
    s.text(1099, 112, "Very random", size=20, bold=True, color=BLUE, anchor="end")
    s.text(1099, 138, "slow, and the model error dominates", size=18, color=GREY, anchor="end")
    return s.save(path)


def _states(s, cy, labels, xs, r=44):
    for x, lab in zip(xs, labels):
        s.circle(x, cy, r, fill="#FFFFFF", stroke=INK, sw=4)
        s.text(x, cy + 11, lab, size=30 if len(lab) < 3 else 25, bold=True, color=INK, anchor="middle")


def flow_random(path: Path) -> Path:
    """A sends 5 to B and B sends 3 back."""
    s = SVG(540, 220, "A sends 5 to B, B sends 3 back")
    _states(s, 110, "AB", (80, 460))
    s.arrow([(134, 92), (404, 92)], color=BLUE, sw=9)
    s.arrow([(406, 130), (136, 130)], color=BLUE, sw=5)
    s.text(270, 70, "5", size=38, bold=True, color=BLUE, anchor="middle")
    s.text(270, 178, "3", size=38, bold=True, color=BLUE, anchor="middle")
    return s.save(path)


def flow_dpf(path: Path) -> Path:
    """Only the net flow of 2 is left."""
    s = SVG(540, 220, "Only the net flow of 2 is left")
    _states(s, 110, "AB", (80, 460))
    s.arrow([(134, 110), (404, 110)], color=ORANGE, sw=5)
    s.text(270, 88, "2", size=38, bold=True, color=ORANGE_TX, anchor="middle")
    return s.save(path)


def way_both(path: Path) -> Path:
    """Uniform noise: tokens go back and forth."""
    s = SVG(420, 130, "Back and forth between any two values")
    _states(s, 65, ("127", "12"), (60, 360), 42)
    s.arrow([(112, 50), (306, 50)], color=ORANGE, sw=6)
    s.arrow([(308, 82), (114, 82)], color=ORANGE, sw=6)
    return s.save(path)


def way_one(path: Path) -> Path:
    """Masking noise: one way only."""
    s = SVG(420, 130, "One way, from a value to the mask")
    _states(s, 65, ("127", "[M]"), (60, 360), 42)
    s.arrow([(112, 65), (306, 65)], color=GREY, sw=6)
    return s.save(path)


def way_near(path: Path) -> Path:
    """Gaussian noise: back and forth, but only to a nearby value."""
    s = SVG(420, 130, "Back and forth between two nearby pixel values")
    _states(s, 65, ("127", "128"), (60, 360), 42)
    s.arrow([(112, 50), (306, 50)], color=TEAL, sw=6)
    s.arrow([(308, 82), (114, 82)], color=TEAL, sw=6)
    return s.save(path)


def dose_simple(path: Path) -> Path:
    """Slider with three labels only."""
    s = SVG(1149, 170, "The right dose of randomness")
    s.rect(60, 78, 1029, 18, fill="#E2E8F0", rx=9)
    s.rect(400, 78, 349, 18, fill="#02BA30", rx=9)
    for x, col in ((69, ORANGE), (1080, BLUE)):
        s.circle(x, 87, 18, fill=col)
    s.circle(574, 87, 25, fill="#02BA30", stroke="#FFFFFF", sw=5)
    s.text(574, 42, "the right dose", size=32, bold=True, color="#15803D", anchor="middle")
    s.text(50, 146, "almost none", size=26, bold=True, color=ORANGE_TX)
    s.text(1099, 146, "too much", size=26, bold=True, color=BLUE, anchor="end")
    return s.save(path)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "figures"
    for draw in (continuous, discrete, two_errors, balance, dose,
                 flow_random, flow_dpf, way_both, way_one, way_near, dose_simple):
        print(draw(out / f"{draw.__name__}.svg"))
