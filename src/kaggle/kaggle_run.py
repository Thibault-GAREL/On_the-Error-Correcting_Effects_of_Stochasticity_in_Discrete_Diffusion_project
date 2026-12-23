"""Kaggle session: the three trainings on the two T4 GPUs, then the comparison notebook (experiment_compare.ipynb).

From the project root:  python src/kaggle/kaggle_tools.py push --entry src/kaggle/kaggle_run.py
"""
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]      # src/kaggle/ -> project root
sys.path.insert(0, str(ROOT))
from experiment_diffusion import EXPERIMENT, load_mnist  # noqa: E402
from src.kaggle.kaggle_session import KaggleSession  # noqa: E402

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
session = KaggleSession()
load_mnist(device="cpu")                      # download once, before the parallel jobs
import mlflow  # noqa: E402

mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
mlflow.set_experiment(EXPERIMENT)             # created once, before the parallel jobs

jobs, failed = queue.Queue(), []
for script in ("experiment_train_gaussian.py", "experiment_train_uniform.py", "experiment_train_masking.py"):
    jobs.put(script)


def worker(gpu):
    while not jobs.empty():
        script = jobs.get()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(ROOT)}
        if subprocess.call([sys.executable, "-u", script], cwd=ROOT, env=env):
            failed.append(script)


threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, torch.cuda.device_count()))]
for t in threads:
    t.start()
for t in threads:
    t.join()

notebook = ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=-1", "experiment_compare.ipynb"]
if not failed and subprocess.call(notebook, cwd=ROOT, env={**os.environ, "RUN": "1"}):
    failed.append("experiment_compare.ipynb")
session._write_status("error: " + ", ".join(failed) if failed else "finished")
print("failed:", failed or "nothing", flush=True)
