"""Write the numbers of the report, read back from MLflow.

    paper/sections/table_mine.tex   rows of Table 1: mean Fréchet distance over the seeds,
                                    best sampler of each column in bold
    paper/data/cost_<noise>.dat     Figure "quality against cost": mean distance per sampler
                                    for 8 to 64 network calls
    paper/data/dose_gaussian.dat    Figure "the right dose": weak and good network, Gaussian noise
    paper/data/real.tex             \\realdigits, the score of real digits

pgfplots draws the two figures from the .dat files, so no number is typed by hand.

Usage (pytorch_py310), from the project root:
    python tools/report_table.py
"""
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from mlflow.tracking import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "sections" / "table_mine.tex"
DATA = ROOT / "paper" / "data"
NOISES = ("gaussian", "uniform", "masking")
METHODS = {"tau-leaping": r"$\tau$-leaping", "DPF": "DPF", "DCRS": "DCRS"}
BUDGETS = (8, 16, 32)
DOSES = (0, 0.25, 0.5, 1)  # the doses shown in the report, the supplement has 2 and 4 too


def read():
    """{metric without the seed: {step: mean, lowest and highest seed}} for each noise, and the run params."""
    client = MlflowClient((ROOT / "mlruns").as_uri())
    exp = client.get_experiment_by_name("genai-discrete-diffusion")
    runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    mean, lo, hi, params = {}, {}, {}, {}
    for noise in NOISES:
        run = next(r for r in runs if r.info.run_name.startswith(f"comparison-{noise}"))
        params[noise] = run.data.params
        per_step = defaultdict(lambda: defaultdict(list))
        for key in run.data.metrics:
            if "/seed" in key:
                for point in client.get_metric_history(run.info.run_id, key):
                    per_step[key.rsplit("/", 1)[0]][point.step].append(point.value)
        for name, steps in per_step.items():
            mean[name] = {s: float(np.mean(v)) for s, v in steps.items()}
            lo[name] = {s: float(np.min(v)) for s, v in steps.items()}
            hi[name] = {s: float(np.max(v)) for s, v in steps.items()}
    return mean, lo, hi, params


def table(mean):
    cols = [(n, b) for n in NOISES for b in BUDGETS]
    value = {(n, m, b): mean[f"distance/{n}/{m}"][b] for n, b in cols for m in METHODS}
    best = {c: min(value[c[0], m, c[1]] for m in METHODS) for c in cols}
    lines = []
    for m, label in METHODS.items():
        cells = []
        for n, b in cols:
            v = value[n, m, b]
            text = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
            cells.append(rf"\textbf{{{text}}}" if np.isclose(v, best[n, b]) else text)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf8")


def figures(mean, lo, hi, params):
    """Each value comes with the lowest and the highest seed (columns _lo and _hi), for the bands."""
    DATA.mkdir(parents=True, exist_ok=True)
    short = {"tau-leaping": "tau", "DPF": "dpf", "DCRS": "dcrs"}
    for n in NOISES:
        calls = sorted(mean[f"distance/{n}/DCRS"])
        rows = ["calls " + " ".join(f"{s} {s}_lo {s}_hi" for s in short.values())]
        for c in calls:
            cells = []
            for m in METHODS:
                key = f"distance/{n}/{m}"
                cells.append(f"{mean[key][c]:.3f} {lo[key][c]:.3f} {hi[key][c]:.3f}")
            rows.append(f"{c} " + " ".join(cells))
        (DATA / f"cost_{n}.dat").write_text("\n".join(rows) + "\n", encoding="utf8")
    calls = int(params["gaussian"]["dose_calls"])
    rows = ["dose weak weak_lo weak_hi good good_lo good_hi"]
    def cell(key, step):
        return f"{mean[key][step]:.3f} {lo[key][step]:.3f} {hi[key][step]:.3f}"
    for d in DOSES:
        rows.append(f"{d:g} " + " ".join(cell(f"dose/gaussian/{v}", round(100 * d)) for v in ("weak", "good")))
    rows.append("DCRS " + " ".join(cell(f"dose_dcrs/gaussian/{v}", calls) for v in ("weak", "good")))
    (DATA / "dose_gaussian.dat").write_text("\n".join(rows) + "\n", encoding="utf8")
    real = float(params["gaussian"]["distance_of_real_digits"])
    (DATA / "real.tex").write_text(f"\\newcommand{{\\realdigits}}{{{real:.2f}}}\n", encoding="utf8")


def main():
    mean, lo, hi, params = read()
    table(mean)
    figures(mean, lo, hi, params)
    for f in [OUT, *sorted(DATA.iterdir())]:
        print(f"--- {f.relative_to(ROOT)}\n{f.read_text(encoding='utf8')}")


if __name__ == "__main__":
    main()
