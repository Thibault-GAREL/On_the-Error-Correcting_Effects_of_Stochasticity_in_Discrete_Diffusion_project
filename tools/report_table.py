"""Write the LaTeX rows of the report's result table, read back from MLflow.

Mean Frechet distance over the seeds, for each noise, sampler and budget of network calls.
The best sampler of each column is in bold.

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
NOISES = ("gaussian", "uniform", "masking")
METHODS = {"tau-leaping": r"$\tau$-leaping", "DPF": "DPF", "DCRS": "DCRS"}
BUDGETS = (8, 16, 32)


def read():
    client = MlflowClient((ROOT / "mlruns").as_uri())
    exp = client.get_experiment_by_name("genai-discrete-diffusion")
    runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    mean = {}
    for noise in NOISES:
        run = next(r for r in runs if r.info.run_name.startswith(f"comparison-{noise}"))
        for m in METHODS:
            per_step = defaultdict(list)
            for key in run.data.metrics:
                if key.startswith(f"distance/{noise}/{m}/seed"):
                    for point in client.get_metric_history(run.info.run_id, key):
                        per_step[point.step].append(point.value)
            for step, values in per_step.items():
                mean[noise, m, step] = float(np.mean(values))
    return mean


def main():
    mean = read()
    cols = [(n, b) for n in NOISES for b in BUDGETS]
    best = {c: min(mean[c[0], m, c[1]] for m in METHODS) for c in cols}
    lines = []
    for m, label in METHODS.items():
        cells = []
        for n, b in cols:
            v = mean[n, m, b]
            text = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
            cells.append(rf"\textbf{{{text}}}" if np.isclose(v, best[n, b]) else text)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(OUT.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
