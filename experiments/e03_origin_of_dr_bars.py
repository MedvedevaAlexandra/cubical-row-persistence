"""E03. Where do the H1 bars of DR come from on stationary fields?

Fields of 128 rows and W columns, smoothed by sigma_x across rows and sigma_y along
rows; 20 realisations per cell. For each realisation, DR is computed three times on
the same rows:
  est   - from the row correlations estimated from the image (what DR computes);
  true  - from the exact correlation exp(-(i-j)^2 / (4 sigma_x^2));
  model - exact correlation plus independent noise of the size of the estimation error.
Second part: a noisy travelling wave, whose exact correlation cos(2 pi (i-j)/L)/(1+eta^2)
is not monotone in |i - j|.
Output: results/e03_origin_of_dr_bars/summary.csv (means over realisations)
"""
import pathlib

import numpy as np

from dcdr import dr_diagrams_from_correlation
from dcdr.baselines import row_correlation
from dcdr.fields import noisy_travelling_wave, separable_field

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "e03_origin_of_dr_bars"
M, SIGMA_X, SIGMA_Y, WIDTHS, N_REAL = 128, [0.5, 1.0, 2.0, 4.0], [0.5, 2.0, 6.0], [128, 512, 2048], 20


def stats(dgm):
    p = dgm[:, 1] - dgm[:, 0]
    p = p[p > 1e-10]
    if len(p) == 0:
        return 0, 0.0, 0.0, 0.0
    q = p / p.sum()
    return len(p), float(-(q * np.log(q)).sum()), float(p.max()), float(p.sum())


def noisy_model(c_true, s, rng):
    e = np.triu(rng.normal(0, s, c_true.shape), 1)
    c = c_true + (e + e.T)
    np.fill_diagonal(c, 1)
    return c


def evaluate(c_est, c_true, s, rng):
    out = {}
    for tag, c in [("est", c_est), ("true", c_true), ("model", noisy_model(c_true, s, rng))]:
        d = dr_diagrams_from_correlation(c)
        out[tag] = stats(d[0]) + stats(d[1])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lag = np.subtract.outer(np.arange(M), np.arange(M))
    cols = [f"{t}_{k}" for t in ("est", "true", "model") for k in ("H0n", "H0e", "H0max", "H0tot", "H1n", "H1e", "H1max", "H1tot")]
    lines = ["case,sigma_x,sigma_y,W,noise_std," + ",".join(cols) + "\n"]

    def report(case, a, b, w, acc):
        m = np.array(acc).mean(0)
        lines.append(f"{case},{a},{b},{w}," + ",".join(f"{v:.4f}" for v in m) + "\n")
        print(f"{case:<8} {a:>5} {b:>5} {w:>5}  H1 bars: est {m[5]:6.1f}  true {m[13]:3.0f}")

    for sx in SIGMA_X:
        c_true = np.exp(-lag ** 2 / (4 * sx ** 2))
        for sy in SIGMA_Y:
            for w in WIDTHS:
                acc = []
                for _ in range(N_REAL):
                    c_est = row_correlation(separable_field(M, w, sx, sy, rng))
                    i, j = np.triu_indices(M, 1)
                    far = (j - i) > 6 * sx
                    s = float((c_est - c_true)[i[far], j[far]].std())
                    r = evaluate(c_est, c_true, s, rng)
                    acc.append([s] + [v for t in ("est", "true", "model") for v in r[t]])
                report("grf", sx, sy, w, acc)

    eta = 1.0
    for period in [16, 32]:
        c_true = np.cos(2 * np.pi * lag / period) / (1 + eta ** 2)
        np.fill_diagonal(c_true, 1)
        for sy in SIGMA_Y:
            for w in WIDTHS:
                acc = []
                for _ in range(N_REAL):
                    c_est = row_correlation(noisy_travelling_wave(M, w, period, sy, eta, rng))
                    i, j = np.triu_indices(M, 1)
                    s = float((c_est - c_true)[i, j].std())
                    r = evaluate(c_est, c_true, s, rng)
                    acc.append([s] + [v for t in ("est", "true", "model") for v in r[t]])
                report(f"per_L{period}", period, sy, w, acc)
    (OUT / "summary.csv").write_text("".join(lines))


if __name__ == "__main__":
    main()
