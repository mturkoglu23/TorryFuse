"""Table 11: summary of three repeated CPU latency runs of analysis/latency_paper.py --cpu.

Reads results/paper/extra/latency_cpu_run<i>.csv (i = 1..3; copy latency_cpu.csv to these names after each run) and
writes per component the median, minimum and maximum of the three CPU latencies, and the overall minimum / maximum of
the vote fitting time per fold.
(Added for the release: in the original project this summary was assembled interactively.)
Output: results/paper/extra/latency_cpu_summary.csv
Usage: python analysis/latency_summary.py [--runs 1 2 3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import WORK  # noqa: E402


def summarise(runs: list[pd.DataFrame]) -> pd.DataFrame:
    d = pd.concat([r.assign(run=i) for i, r in enumerate(runs)])
    g = d.groupby("component", sort=False)
    return pd.DataFrame({"params_M": g.params_M.first(), "GMACs": g.GMACs.first(),
                         "cpu_ms_median_of_3": g.cpu_ms_bs1.median(), "cpu_ms_min": g.cpu_ms_bs1.min(),
                         "cpu_ms_max": g.cpu_ms_bs1.max(), "fit_s_min": g.fit_s_min.min(),
                         "fit_s_max": g.fit_s_max.max()}).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", type=int, default=[1, 2, 3])
    a = ap.parse_args()
    o = WORK / "results/paper/extra"
    t = summarise([pd.read_csv(o / f"latency_cpu_run{i}.csv") for i in a.runs])
    t.to_csv(o / "latency_cpu_summary.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
