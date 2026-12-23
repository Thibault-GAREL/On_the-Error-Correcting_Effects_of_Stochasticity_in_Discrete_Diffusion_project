"""Tables and figures of the supplementary document, read back from MLflow.

Writes, for paper/supplement.tex:
    paper/sections/supp_rows_distance.tex     Fréchet distance, mean and std over the seeds, 8 to 64 calls
    paper/sections/supp_rows_recognised.tex   share of digits the judge reads as the requested class
    paper/sections/supp_rows_dose.tex         Fréchet distance against the dose, the three noises
    paper/assets/supp_dose.pdf                the same dose study as curves
    paper/assets/supp_training.pdf            validation loss of the three networks
    paper/assets/supp_digits.pdf              digits 0 to 9, 16 calls, every noise and sampler

Every number comes from the last finished runs in mlruns/. The digits are drawn again
with the saved weights (outputs/models/) and the restart window logged in MLflow.

Usage (pytorch_py310), from the project root:
    python tools/supplement_results.py
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from mlflow.tracking import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiment_diffusion import DEVICE, EXPERIMENT, LEVELS, Noise, Restart, generate, load_unet  # noqa: E402

SECTIONS = ROOT / "paper" / "sections"
ASSETS = ROOT / "paper" / "assets"
NOISES = ("gaussian", "uniform", "masking")
METHODS = {"tau-leaping": r"$\tau$-leaping", "DPF": "DPF", "DCRS": "DCRS"}
COLOR = {"tau-leaping": "#F39100", "DPF": "#1F77B4", "DCRS": "#007179", "good": "#007179", "weak": "#E0359E"}
INK, GREY = "#1E293B", "#64748B"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.labelcolor": GREY, "axes.edgecolor": "#CBD5E1", "xtick.color": GREY,
                     "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#EEF2F6", "lines.linewidth": 1.8,
                     "lines.markersize": 4, "legend.frameon": False, "pdf.fonttype": 42})


# --- MLflow --------------------------------------------------------------------------------

def read():
    """{noise: {metric without seed: {step: [values]}}}, the comparison params, the training runs."""
    client = MlflowClient((ROOT / "mlruns").as_uri())
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    numbers, params, losses = {}, {}, {}
    for noise in NOISES:
        run = next(r for r in runs if r.info.run_name.startswith(f"comparison-{noise}"))
        params[noise] = run.data.params
        table = defaultdict(lambda: defaultdict(list))
        for key in run.data.metrics:
            if "/seed" in key:
                for point in client.get_metric_history(run.info.run_id, key):
                    table[key.rsplit("/", 1)[0]][point.step].append(point.value)
        numbers[noise] = table
        train = next(r for r in runs if r.info.run_name.startswith(f"unet-{noise}"))
        losses[noise] = sorted((p.step, p.value) for p in client.get_metric_history(train.info.run_id, "loss/val"))
    return numbers, params, losses


def cell(value, best, fmt):
    text = fmt(value)
    return rf"\textbf{{{text}}}" if best else text


def num(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


# --- tables --------------------------------------------------------------------------------

def table_distance(numbers, budgets):
    lines = []
    for noise in NOISES:
        means = {(m, b): np.mean(numbers[noise][f"distance/{noise}/{m}"][b]) for m in METHODS for b in budgets}
        for i, (m, label) in enumerate(METHODS.items()):
            first = rf"\multirow{{3}}{{*}}{{{noise.capitalize()}}}" if i == 0 else ""
            cells = []
            for b in budgets:
                values = numbers[noise][f"distance/{noise}/{m}"][b]
                best = np.isclose(means[m, b], min(means[k, b] for k in METHODS))
                cells.append(cell(np.mean(values), best, num) + rf"\,{{\scriptsize$\pm${num(np.std(values, ddof=1))}}}")
            lines.append(f"{first} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if noise != NOISES[-1] else "")
    (SECTIONS / "supp_rows_distance.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def table_recognised(numbers, budgets):
    lines = []
    for noise in NOISES:
        means = {(m, b): 100 * np.mean(numbers[noise][f"recognised/{noise}/{m}"][b]) for m in METHODS for b in budgets}
        for i, (m, label) in enumerate(METHODS.items()):
            first = rf"\multirow{{3}}{{*}}{{{noise.capitalize()}}}" if i == 0 else ""
            cells = [cell(means[m, b], np.isclose(means[m, b], max(means[k, b] for k in METHODS)), lambda v: f"{v:.1f}")
                     for b in budgets]
            lines.append(f"{first} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if noise != NOISES[-1] else "")
    (SECTIONS / "supp_rows_recognised.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def table_dose(numbers, doses, calls):
    lines = []
    for noise in NOISES:
        for i, net in enumerate(("weak", "good")):
            first = rf"\multirow{{2}}{{*}}{{{noise.capitalize()}}}" if i == 0 else ""
            row = [np.mean(numbers[noise][f"dose/{noise}/{net}"][round(100 * d)]) for d in doses]
            row.append(np.mean(numbers[noise][f"dose_dcrs/{noise}/{net}"][calls]))
            cells = [cell(v, np.isclose(v, min(row)), num) for v in row]
            lines.append(f"{first} & {net} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if noise != NOISES[-1] else "")
    (SECTIONS / "supp_rows_dose.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


# --- figures -------------------------------------------------------------------------------

def figure_dose(numbers, doses, calls, real):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    xs = np.arange(len(doses))
    for ax, noise in zip(axes, NOISES):
        for net in ("weak", "good"):
            pts = numbers[noise][f"dose/{noise}/{net}"]
            vals = [pts[round(100 * d)] for d in doses]
            ax.plot(xs, [np.mean(v) for v in vals], marker="o", color=COLOR[net], label=f"{net} network")
            ax.fill_between(xs, [min(v) for v in vals], [max(v) for v in vals], color=COLOR[net], alpha=0.15, lw=0)
            dcrs = np.mean(numbers[noise][f"dose_dcrs/{noise}/{net}"][calls])
            ax.axhline(dcrs, color=COLOR[net], ls=":", lw=1.3)
        ax.axhline(real, color=GREY, ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"{d:g}" for d in doses])
        ax.set_title(noise.capitalize())
        ax.set_xlabel(r"dose $\nu$ (0 = DPF, 1 = $\tau$-leaping)")
    axes[0].set_ylabel("Fréchet distance ↓ (log)")
    axes[0].plot([], [], color=GREY, ls=":", lw=1.3, label="DCRS (same colour)")
    axes[0].plot([], [], color=GREY, ls="--", lw=1, label="real digits")
    fig.tight_layout(w_pad=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.1))
    fig.savefig(ASSETS / "supp_dose.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_training(losses, early):
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for noise, color in zip(NOISES, ("#007179", "#F39100", "#E0359E")):
        steps, values = zip(*losses[noise])
        ax.plot(steps, values, color=color, label=noise, marker="")
    ax.axvline(early, color=GREY, ls="--", lw=1)
    gap = (min(v for _, v in losses["gaussian"]) + max(v for _, v in losses["uniform"])) / 2
    ax.text(early * 1.1, gap, "weak copy (step 400)", color=GREY, fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss ↓")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "supp_training.pdf", bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def figure_digits(params, calls=16, seed=7):
    labels = torch.arange(10, device=DEVICE)
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 2.6))
    for j, noise_name in enumerate(NOISES):
        p = params[noise_name]
        restart = Restart(*(float(p[f"restart.{k}"]) for k in ("low", "high", "share", "churn")))
        net, noise = load_unet(noise_name), Noise(noise_name)
        kwargs = {"tau-leaping": dict(nu=1.0), "DPF": dict(nu=0.0), "DCRS": dict(nu=0.0, restart=restart)}
        for i, m in enumerate(METHODS):
            torch.manual_seed(seed)
            x = generate(net, noise, labels, calls, **kwargs[m])
            ax = axes[i, j]
            ax.imshow(torch.cat(list(x), 1).cpu(), cmap="gray_r", vmin=0, vmax=LEVELS - 1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(noise_name.capitalize())
            if j == 0:
                ax.set_ylabel(METHODS[m].replace("$\\tau$", "τ"), rotation=0, ha="right", va="center",
                              color=COLOR[m], fontweight="bold")
    fig.tight_layout(h_pad=0.2, w_pad=0.8)
    fig.savefig(ASSETS / "supp_digits.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    numbers, params, losses = read()
    p = params["gaussian"]
    budgets = [int(b) for b in p["budgets"].strip("[]").split(",")]
    doses = [float(d) for d in p["doses"].strip("[]").split(",")]
    calls = int(p["dose_calls"])
    real = float(p["distance_of_real_digits"])
    table_distance(numbers, budgets)
    table_recognised(numbers, budgets)
    table_dose(numbers, doses, calls)
    figure_dose(numbers, doses, calls, real)
    figure_training(losses, early=400)
    figure_digits(params)
    for noise in NOISES:
        q = params[noise]
        print(f"{noise:9s} restart window [{q['restart.low']}, {q['restart.high']}], share {q['restart.share']}")
    print(f"real digits: {real:.2f}   budgets {budgets}   doses {doses}   dose at {calls} calls")
    for name in ("supp_rows_distance", "supp_rows_recognised", "supp_rows_dose"):
        print(f"--- {name}\n" + (SECTIONS / f"{name}.tex").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
