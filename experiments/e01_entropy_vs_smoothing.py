"""E01. How do DC and DR react to smoothing of a Gaussian random field?

Gaussian random fields 128 x 128, smoothing width sigma in {0.5, 1, 2, 3.5, 6},
30 realisations each. For both constructions: number of H1 bars, persistence entropy,
longest bar and total persistence (mean and standard deviation).
Output: results/e01_entropy_vs_smoothing/summary.csv
"""
import csv
import pathlib

import numpy as np

from dcdr import dc_diagram, dr_diagrams, pd_stats
from dcdr.fields import grf, spectral_gamma

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "e01_entropy_vs_smoothing"
N, SIGMAS, N_REAL, SEED = 128, [0.5, 1.0, 2.0, 3.5, 6.0], 30, 42
KEYS = ["count", "entropy", "max_pers", "total"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sigma in SIGMAS:
        dr, dc, gammas = [], [], []
        for r in range(N_REAL):
            f = grf(N, sigma, seed=SEED + int(sigma * 100) + r)
            gammas.append(spectral_gamma(f))
            dr.append(pd_stats(dr_diagrams(f, rescale=True)[1]))
            dc.append(pd_stats(dc_diagram(f)))
        row = {"sigma": sigma, "gamma": round(float(np.nanmean(gammas)), 6)}
        for side, lst in [("rips", dr), ("cub", dc)]:
            for k in KEYS:
                row[f"{side}_{k}"] = round(float(np.mean([s[k] for s in lst])), 6)
            for k in KEYS:
                row[f"{side}_{k}_std"] = round(float(np.std([s[k] for s in lst])), 6)
        rows.append(row)
        print(f"sigma={sigma}: H_DC={row['cub_entropy']:.3f}  H_DR={row['rips_entropy']:.3f}")
    fields = (["sigma", "gamma"] + [f"rips_{k}" for k in KEYS] + [f"rips_{k}_std" for k in KEYS]
              + [f"cub_{k}" for k in KEYS] + [f"cub_{k}_std" for k in KEYS])
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
