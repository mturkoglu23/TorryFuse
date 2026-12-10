"""Model size and inference cost of TorryFuse for Table 11 (fp32, cudnn.benchmark, CUDA synchronised, median of 200
runs after 30 warm-up runs; CPU 4 threads, median of 30 runs).

Components rebuilt with their exact architectures (random weights; timing does not depend on the values):
  R50  ResNet-50, 4-class head, 224 px      HR   ResNet-50, 4-class head, 448 px      TLD  ResNet-50, 14 outputs, 224 px
Vote: LDA + random forest (500 trees, leaf 2) on the 9 standardised features + product of experts, mean of the three,
fitted on real validation features (fold 0, seed 1, whole fish). Pipeline = one image in -> grade out
(HR and TLD sequential on the GPU, vote on the CPU). Fitting time of the three members is measured on the real folds.
Output: results/paper/extra/latency.csv (GPU + CPU), or latency_cpu.csv with --cpu (CPU only, 10 warm-up + 100 runs)
The paper reports the CPU run (--cpu), repeated three times (copy latency_cpu.csv to latency_cpu_run<i>.csv after
each run) and summarised by the median of the three runs. --cpu pins the process to logical CPUs 0, 2, 4 and 6 (four
distinct performance cores of the Intel Core i9-14900K used in the paper) and raises its priority with psutil; adapt
CPU_AFFINITY to other processors. Needs the sq outputs of training/train_r50.py, train_hr.py, train_tld.py.
Usage: python analysis/latency_paper.py [--cpu]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion")); sys.path.insert(0, str(ROOT / "common"))
import ablation_paper as ap  # noqa: E402
from ffr_common import WORK  # noqa: E402

CPU_AFFINITY = [0, 2, 4, 6]   # logical CPUs used with --cpu (see the docstring)


def timeit(fn, warm, rep, cuda):
    for _ in range(warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        t = time.perf_counter(); fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


def fit_vote(D, s):
    """Fit the three members on validation images; return a predictor for one feature row."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import log_loss
    y, va = D["y"], D["va"]
    X = ap.feats(D, "HR")
    lda = LinearDiscriminantAnalysis().fit(X[va], y[va])
    rf = RandomForestClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=1).fit(X[va], y[va])
    ll = [log_loss(y[va], ap.poe(D, "HR", va, a), labels=[0, 1, 2, 3]) for a in ap.ALPHAS]
    a = ap.ALPHAS[int(np.argmin(ll))]
    return lda, rf, a


@torch.no_grad()
def main():
    CPU = "--cpu" in sys.argv  # CPU-only run (GPU busy or unavailable): more repeats, end-to-end CPU pipeline
    W, N = (10, 100) if CPU else (3, 30)
    if CPU:  # hybrid CPU (8 P-cores = logical 0-15, 16 E-cores): pin the 4 threads to four distinct P-cores
        import psutil
        psutil.Process().cpu_affinity(CPU_AFFINITY)
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    torch.backends.cudnn.benchmark = True; torch.set_num_threads(4)
    r = lambda n: timm.create_model("resnet50.tv_in1k", pretrained=False, num_classes=n).eval()  # noqa: E731
    E = {"ResNet-50, 224 px": (r(4), 224), "HR expert, 448 px": (r(4), 448), "TLD expert, 224 px": (r(14), 224)}
    rows = []
    for k, (m, s) in E.items():
        fc = FlopCounterMode(display=False)
        with fc:
            m(torch.randn(1, 3, s, s))
        x = torch.randn(1, 3, s, s)
        row = {"component": k, "params_M": sum(t.numel() for t in m.parameters()) / 1e6,
               "GMACs": fc.get_total_flops() / 2e9, "cpu_ms_bs1": timeit(lambda: m(x), W, N, False)}
        if not CPU:
            mc = m.cuda(); x1 = x.cuda()
            row["gpu_ms_bs1"] = timeit(lambda: mc(x1), 30, 200, True)
        rows.append(row); print(row, flush=True)

    # vote on real features (whole fish, seed 1, fold 0)
    D = ap.load(ap.SETS["Whole fish"], 1, 0)
    lda, rf, a = fit_vote(D, 1)
    X = ap.feats(D, "HR"); i = D["te"][:1]; x9 = X[i]

    def vote():
        return (lda.predict_proba(x9) + rf.predict_proba(x9) + ap.poe(D, "HR", i, a)) / 3
    rows.append({"component": "Vote (LDA + RF + PoE)", "cpu_ms_bs1": timeit(vote, W, N, False)})

    hr, tld = E["HR expert, 448 px"][0], E["TLD expert, 224 px"][0]
    row = {"component": "TorryFuse pipeline", "params_M": rows[1]["params_M"] + rows[2]["params_M"],
           "GMACs": rows[1]["GMACs"] + rows[2]["GMACs"]}
    if CPU:
        c448 = torch.randn(1, 3, 448, 448); c224 = torch.randn(1, 3, 224, 224)
        row["cpu_ms_bs1"] = timeit(lambda: (hr(c448).softmax(1), tld(c224).softmax(1), vote()), W, N, False)
    else:
        x448 = torch.randn(1, 3, 448, 448, device="cuda"); x224 = torch.randn(1, 3, 224, 224, device="cuda")

        def pipe():
            o1, o2 = hr(x448).softmax(1), tld(x224).softmax(1)
            torch.cuda.synchronize(); _ = (o1.cpu(), o2.cpu())
            return vote()
        row["cpu_ms_bs1"] = rows[1]["cpu_ms_bs1"] + rows[2]["cpu_ms_bs1"] + rows[3]["cpu_ms_bs1"]
        row["gpu_ms_bs1"] = timeit(pipe, 30, 200, True)
    rows.append(row)

    # fitting time of the three members per fold (real data, all sets, seed 1)
    fit = []
    for name, b in ap.SETS.items():
        for f in range(5):
            Df = ap.load(b, 1, f); t = time.perf_counter(); fit_vote(Df, 1); fit.append(time.perf_counter() - t)
    rows.append({"component": "Vote fitting per fold (s)", "cpu_ms_bs1": float(np.median(fit)) * 1000,
                 "fit_s_min": min(fit), "fit_s_max": max(fit)})
    out = pd.DataFrame(rows)
    import subprocess
    try:  # GPU load at the end of the run (other jobs inflate GPU timings)
        out["gpu_util_at_end_pct"] = float(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                                           "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    except Exception:
        out["gpu_util_at_end_pct"] = np.nan
    (WORK / "results/paper/extra").mkdir(parents=True, exist_ok=True)
    out.to_csv(WORK / ("results/paper/extra/latency_cpu.csv" if CPU else "results/paper/extra/latency.csv"), index=False)
    pd.set_option("display.width", 200); print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
