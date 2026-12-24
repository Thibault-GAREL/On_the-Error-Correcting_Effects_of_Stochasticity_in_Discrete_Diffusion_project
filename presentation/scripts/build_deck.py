"""Build the 10 minute talk: introduction filled, other slides still waiting for content.

Only for the first version: once the deck is edited by hand, do not run this again.

Usage (basic_env), from the project root:
    python presentation/scripts/build_deck.py
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\garel\.claude\skills\thibault-slides\scripts")

from PIL import Image  # noqa: E402
from lxml import etree  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

import components as C  # noqa: E402
from deck_kit import Deck, chart, fill_text, notes, svg, textbox  # noqa: E402
from make_figures import balance, continuous, discrete, dose, two_errors  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSET = ROOT / "figures" / "images"  # pictures from the course, other papers, logos
PAPER = ROOT / "figures" / "paper"
OUT = ROOT / "archive" / "GENAI - Error correction in discrete diffusion - v3.pptx"  # historical: the deck is now edited by hand
REPO = "https://github.com/Thibault-GAREL/Type_of_Generative_models"
PAPER_REF = "Yuan, Jeong and Aghazadeh (2026), arXiv:2605.26582"


def picture(slide, path, x, y, w=None, h=None, alt="", source=None):
    """Whole picture, never cropped nor stretched, with an optional grey source line below."""
    with Image.open(path) as im:
        ratio = im.width / im.height
    w = w or h * ratio
    h = w / ratio
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.name = Path(path).stem
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    if source:
        textbox(slide, x, y + h + 0.04, w, 0.25,
                [{"text": source, "align": PP_ALIGN.CENTER}], size=9, color="64748B")
    return pic


def set_alpha(shape, percent):
    """Transparent solid fill (python-pptx has no API for it)."""
    clr = shape._element.spPr.find(qn("a:solidFill"))[0]
    etree.SubElement(clr, qn("a:alpha")).set("val", str(percent * 1000))


def circle(slide, cx, cy, d, title, body, pal, alpha=16, border_pt=0.75):
    """Transparent disc in the part colour, with the name of a family inside."""
    g = C.group(slide, f"family {title}")  # disc + text: moves as one piece
    shp = C.rounded(g, cx - d / 2, cy - d / 2, d, d, pal["color"], border=pal["color"],
                    border_pt=border_pt, shape=MSO_SHAPE.OVAL)
    set_alpha(shp, alpha)
    textbox(g, cx - d / 2 + 0.1, cy - d / 2, d - 0.2, d,
            [{"text": f"**{title}**", "size": 13, "color": pal["text"], "align": PP_ALIGN.CENTER, "space_after": 3},
             {"text": body, "size": 10, "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE, margin=0)
    return g


def space_tag(slide, text, pal, solid=False):
    """Pill at the top right: does this slide talk about continuous or discrete models?"""
    shp = C.rounded(slide, 8.01, 0.62, 1.3, 0.34, pal["color"] if solid else pal["header"], radius=0.17,
                    name=f"tag {text}")
    tf = shp.text_frame
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fill_text(tf, [{"text": f"**{text}**", "align": PP_ALIGN.CENTER}], size=12,
              color="FFFFFF" if solid else pal["text"])


deck = Deck("polytechnique", lang="en", course="Introduction to Generative Models",
            title="Error correction in discrete diffusion",
            subtitle="On the Error-Correcting Effects of Stochasticity in Discrete Diffusion",
            date="2027-01-19")
s = deck.title_slide()
for p in s.shapes.title.text_frame.paragraphs:  # long course name: smaller so nothing is cut
    for r in p.runs:
        r.font.size = Pt(28)
s.shapes.title.height = Inches(1.17)  # positions chosen by Thibault
sub = next(p for p in s.placeholders if p.placeholder_format.type.name == "SUBTITLE")
sub.left, sub.top, sub.width, sub.height = (Inches(v) for v in (0.99, 2.62, 8.02, 1.32))
notes(s, "Hello everyone. Today I present a paper about randomness in discrete diffusion models.")
deck.agenda([("Introduction", "generative models"), ("The paper", "why randomness helps"),
             ("Experiment", "my own test"), ("DCRS", "method and results"),
             ("Takeaways", "limits and opening")])

# Part 1: introduction
pal = deck.palette(1)
s = deck.content("What is a generative model?", part=1)
C.subtitle(s, "It sees examples of an unknown distribution, then draws new ones that look like them. Six families:")
FAMILIES = [("Autoregressive", "one piece after the other"),
            ("Normalizing flows", "a chain of invertible steps"),
            ("VAE", "compress, then rebuild"),
            ("Energy-based", "low energy means likely data"),
            ("GAN", "a generator against a discriminator"),
            ("Diffusion and flow matching", "from noise to data")]
for k, (name, idea) in enumerate(FAMILIES):
    last = k == len(FAMILIES) - 1  # the family of this talk stands out a little
    circle(s, 1.6 + k * 1.36, 2.36 if k % 2 == 0 else 3.96, 1.84, name, idea, pal,
           alpha=32 if last else 14, border_pt=2 if last else 0.75)

notes(s, "A generative model sees examples and learns to draw new ones. There are six big families. "
      "Autoregressive models, like GPT, write one piece after the other. Diffusion and flow matching start "
      "from noise and go to the data. This is the family of our paper.")

s = deck.content("Three paths from noise to data", part=1)
space_tag(s, "Continuous", pal)
C.subtitle(s, "Our focus: the diffusion family. Most models work on real numbers (pixels, latents).")
picture(s, ASSET / "Diffusion vs Flow Matching vs Rectified Flow Matching.jpg", 0.69, 1.38, w=5.2,
        alt="Diffusion, flow matching and rectified flow matching paths")
for k, (name, idea) in enumerate([
        ("Random", "Noise is added back at each step. Robust, but many steps."),
        ("Deterministic", "The model learns a velocity and follows it (ODE)."),
        ("Deterministic, straight", "Fewer steps. Used to train Stable Diffusion 3 and FLUX.")]):
    C.card(s, 6.09, 1.38 + k * 1.18, 3.22, 1.1, name, idea, pal, pad=0.14)
notes(s, "Inside this family there are three paths. Diffusion follows a random path. Flow matching follows a smooth "
      "path with no randomness. Rectified flow makes this path as straight as possible, so it needs fewer steps. "
      "So the trend is to remove the randomness. Keep this in mind.")

s = deck.content("Discrete: three kinds of noise", part=1)
space_tag(s, "Discrete", pal, solid=True)
picture(s, ASSET / "Diffusion for text - Autoregressive vs uniform vs masked.png", 0.69, 1.3, w=5.6,
        alt="Autoregressive, uniform and masked generation of a sentence", source="Text, from the course")
picture(s, ASSET / "D3PM - Figure 1 - Uniform vs Gaussian vs absorbing.png", 0.69, 3.14, w=5.6,
        alt="Uniform, Gaussian and absorbing noise on a swiss roll",
        source="Points on a grid, Austin et al. (2021), D3PM, Figure 1, arXiv:2107.03006")
C.card(s, 6.5, 1.3, 2.81, 1.6, "On text",
       ["- **Uniform**: a random token, it can change again later", "- **Masking**: a [M] token, once filled it stays"],
       pal, pad=0.14, body_size=10.5)
C.card(s, 6.5, 3.06, 2.81, 1.79, "On pixel levels",
       ["- **Gaussian**: move to a nearby level", "- **Absorbing** is another name for masking",
        {"text": "Our paper uses the three.", "bold": True, "color": pal["text"]}],
       pal, pad=0.14, body_size=10.5)
notes(s, "But text is not made of real numbers, it is made of tokens. So the noise changes too. With uniform noise, "
      "a token becomes a random one. With masking, it becomes a mask. And with discretized Gaussian noise, a pixel "
      "moves to a nearby level.")

s = deck.content("Continuous or discrete: what changes?", part=1)
X, WL, WC = 0.69, 1.42, 3.6
svg(s, continuous(ROOT / "figures" / "continuous.svg"), X + WL, 1.2, WC, alt="A point slides to the data")
svg(s, discrete(ROOT / "figures" / "discrete.svg"), X + WL + WC, 1.2, WC, alt="A token jumps between states")
C.table(s, X, 2.5, 8.62, [
    ["", "Continuous", "Discrete"],
    ["Data", "real numbers (pixels, latents)", "states from a finite list (tokens)"],
    ["Noise", "add Gaussian noise", "swap for another token or [MASK]"],
    ["Model learns", "a score or a velocity", "ratios p_{t}(y) / p_{t}(x), or the clean token"],
    ["One step", "a small move", "a jump to another state, or stay"],
    ["No randomness?", "yes, with an ODE", "only nearly: **the topic of our paper**"],
], col_w=[WL, WC, WC], size=11, header_fill=pal["header"], row_h=0.39)
notes(s, "In a continuous space, a point slides to the data. In a discrete space, a token jumps from one state to "
      "another, there is nothing in between. So we can never remove all the randomness, only nearly. "
      "And this is the topic of our paper.")

# Part 2: the paper
pal = deck.palette(2)
s = deck.content("Our question", part=2)
C.statement(s, 0.69, 1.7, 8.62, 2.0, "Can useless moves correct errors?",
            ["Random back and forth moves between states look useless, but the paper says "
             "they correct the errors of the model.",
             "So we need the right dose. **Is it true?**"],
            pal, icon_name="shuffle")
notes(s, "Here is our question. Random moves back and forth between two states look useless. "
      "The paper says the opposite: they correct the errors of the model, so we need the right dose. Is it true?")

s = deck.content("Discrete diffusion and its two errors", part=2)
svg(s, two_errors(ROOT / "figures" / "two_errors.svg"), 0.55, 1.3, 4.6, alt="Error against number of steps, sketch")
textbox(s, 0.55, 4.62, 4.6, 0.25, [{"text": "Sketch of the idea, not real data. NFE = number of network calls.",
                                   "align": PP_ALIGN.CENTER}], size=9, color="64748B")
C.card(s, 5.35, 1.3, 3.96, 1.68, "Discretization error",
       ["- Time is cut into steps that are too big", "- It dominates with **few steps**",
        "- Randomness makes it **worse**: more jumps per step"], pal, icon_name="timer", icon_pos="inline", pad=0.15)
C.card(s, 5.35, 3.17, 3.96, 1.68, "Model error",
       ["- The network is never perfect", "- It dominates with **many steps**",
        "- Randomness makes it **better**: old errors fade"], pal, icon_name="brain", icon_pos="inline", pad=0.15)
notes(s, "When we generate, there are two errors. First, we cut time into steps. With few steps, this error is big, "
      "and randomness makes it worse. Second, the network is not perfect. With many steps, its errors add up, "
      "and here randomness helps. So the nearly deterministic sampler is fast, but it stops improving. "
      "The random one is slow, but it ends lower.")

s = deck.content("Redundant transitions", part=2)
picture(s, PAPER / "fig1a_redundant_transitions.png", 0.69, 1.4, w=4.9,
        alt="Figure 1a of the paper", source=f"Figure 1a, {PAPER_REF}")
svg(s, balance(ROOT / "figures" / "balance.svg"), 5.85, 1.3, 3.46, alt="Flows between two states A and B")
C.card(s, 5.85, 3.62, 3.46, 1.23, "Useless? Not really",
       "The totals are the same at every time. But mixing the states gives a wrong token a chance to change.",
       pal, pad=0.14)
notes(s, "Take two states, A and B. A sends five to B, and B sends three to A. In the end, only two really move. "
      "The other three just swap, they are redundant. The sampler called DPF, for discrete probability flow, removes "
      "them and keeps only the two. The totals do not change. But we lose the mixing, and with it the chance to "
      "repair a wrong token.")

s = deck.content("Contraction: how much error is left?", part=2)
C.note_box(s, 0.69, 1.25, 8.62, 0.52, "error after the noise  **≤  η  ×**  error before       "
           "the smaller **η**, the more the error shrinks", pal, size=13, align=PP_ALIGN.CENTER)
C.card(s, 0.69, 1.93, 4.0, 1.36, "Uniform",
       ["- Tokens can go back and forth", "- η is **smaller**, above all with few states",
        "- Also true when we generate (DPF): η < 1"], pal, icon_name="shuffle", icon_pos="inline", pad=0.14)
C.card(s, 0.69, 3.49, 4.0, 1.36, "Masking",
       ["- One way only, no redundant transition", "- The **worst case** of the family they study",
        "- When we generate (DPF): η = 1"], pal, icon_name="lock", icon_pos="inline", pad=0.14)
r, states = 0.5, (2, 15, 30000)
eta = [n * r * r / ((n - 2) * r + 2) for n in states] + [r]  # Lemma 3.1
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 4.9, 1.93, 4.41, 2.62,
      ["Uniform S = 2", "Uniform S = 15", "Uniform S = 30k", "Masking"], [("η", eta)],
      "η for the forward noise", [pal["color"]], "0.00", labels=[[f"{v:.2f}" for v in eta]],
      legend=False, point_colors={3: "94A3B8"})
textbox(s, 4.9, 4.58, 4.41, 0.27, [{"text": "From Lemma 3.1 (upper bound for uniform), α_{t} / α_{s} = 0.5, S states.",
                                   "align": PP_ALIGN.CENTER}], size=9, color="64748B")
notes(s, "Why does mixing repair errors? When we add noise, two different distributions get closer. The factor is "
      "called eta. The smaller it is, the more the error shrinks. For masking, eta is the worst of all the cases "
      "they study. Uniform is better, because tokens go back and forth. But look at the chart. With two states, "
      "uniform is twice as good. With thirty thousand states, like the words of a language, there is almost no difference.")

s = deck.content("The tradeoff: how much randomness?", part=2)
C.note_box(s, 0.69, 1.25, 8.62, 0.62, "new error  **≤  A_{k}  ×**  old error  **+  B_{k}  ×**  model error",
           pal, size=17, align=PP_ALIGN.CENTER)
C.card(s, 0.69, 2.05, 4.21, 1.28, "A: what is left of the old errors",
       ["More randomness, **smaller A**.", "The past is forgotten, so old errors fade."],
       C.SEMANTIC["solution"], icon_name="trending-down", icon_pos="inline", pad=0.15)
C.card(s, 5.1, 2.05, 4.21, 1.28, "B: what the model adds at this step",
       ["More randomness, **bigger B**.", "Each step trusts the imperfect model more."],
       C.SEMANTIC["problem"], icon_name="trending-up", icon_pos="inline", pad=0.15)
svg(s, dose(ROOT / "figures" / "dose.svg"), 0.69, 3.48, 8.62, alt="From nearly deterministic to fully random")
textbox(s, 0.69, 4.64, 8.62, 0.25, [{"text": f"Theorem 3.3 (an upper bound, in total variation distance), {PAPER_REF}",
                                    "align": PP_ALIGN.CENTER}], size=9, color="64748B")
notes(s, "This is the main theorem. At each step, the new error is at most A times the old error, plus B times the "
      "error of the model. With more randomness, A goes down: old errors fade. But B goes up: each step depends more "
      "on the model. So we do not want zero randomness, and we do not want the maximum. We want the right dose in between.")

# Part 3: my experiment (to come)
deck.content("My experiment", part=3)

# Part 4: DCRS
s = deck.content("DCRS: Discrete Churn and Restart Sampling", part=4)
picture(s, PAPER / "fig1bcd_samplers.png", 0.69, 1.4, w=5.6,
        alt="Figure 1b, 1c and 1d of the paper", source=f"Figure 1b to 1d, {PAPER_REF}")
deck.content("Results", part=4)

# Part 5: takeaways
deck.content("Limits", part=5)
deck.content("Conclusion", part=5)
deck.content("What it changes for generative models", part=5)
s = deck.content("Going further: my notes on GitHub", part=5)
picture(s, ASSET / "github-logo.png", 7.95, 0.62, h=0.3, alt="GitHub logo")
pic = picture(s, ASSET / "github-repo.png", 0.69, 1.42, w=5.4, alt="GitHub page of Type_of_Generative_models")
pic.click_action.hyperlink.address = REPO
box = textbox(s, 0.69, 4.4, 5.4, 0.3, [{"text": REPO.removeprefix("https://"), "align": PP_ALIGN.CENTER}],
              size=12, color=deck.part_text(5))
box.text_frame.paragraphs[0].runs[0].hyperlink.address = REPO
pal = deck.palette(5)
C.rounded(s, 6.31, 1.42, 3.0, 2.87, pal["bg"], border=pal["border"], name="star card")
textbox(s, 6.46, 1.62, 2.7, 1.15, [{"text": "**Don't hesitate to have a look and leave a star!**",
                                   "align": PP_ALIGN.CENTER}], size=16, color=pal["text"], anchor=MSO_ANCHOR.MIDDLE)
for name, x in (("wink", 6.76), ("star", 7.86)):
    picture(s, ASSET / f"emoji-{name}.png", x, 2.95, w=1.0, alt=name)

if OUT.exists():
    sys.exit(f"{OUT.name} already exists, not overwritten")
print(deck.save(OUT))
deck.timing()
