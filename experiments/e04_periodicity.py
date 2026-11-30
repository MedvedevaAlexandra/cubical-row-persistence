"""E04. DR on periodic and quasi-periodic patterns.

Part A: longest H1 bars and longest H2 bar of DR (on rows and on columns) and the
longest H1 bar of DC for standing waves, travelling waves, sums of two waves with
incommensurable periods, and an aperiodic field; periods L in {8, 16, 32}, noise
0..2, 5 realisations each.
Part B: classification of travelling / two-wave / aperiodic images (40 each, L random
in [10, 24]) at noise 0.5..3 with: vertical ACF (lags 0..64); DR (two longest H1
bars, longest H2 bar); ACF + DR; DC (number of H1 bars, entropy, longest, total).
Part C (controls on the same images): a period-invariant ACF summary (highest ACF
value after the first zero and its lag) and the share of variance in the first two
and four principal components of the image.
Output: results/e04_periodicity/{sweep,classification,controls}.csv
"""
import pathlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dcdr import dc_diagram, dr_diagrams, pd_stats, top_bars
from dcdr.baselines import acf_return, svd_energy, vertical_acf
from dcdr.fields import add_noise, wave

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "e04_periodicity"
N = 128


def dr_features(f):
    d = dr_diagrams(f, maxdim=2)
    return top_bars(d[1], 2) + top_bars(d[2], 1)


def accuracy(x, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    accs = [cross_val_score(clf, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=r)).mean() for r in range(5)]
    return np.mean(accs), np.std(accs)


def part_a():
    lines = ["kind,L,noise,rows_h1_1,rows_h1_2,rows_h2_1,cols_h1_1,cols_h2_1,dc_max_pers\n"]
    rng = np.random.default_rng(0)
    for kind in ["standing", "travelling", "quasi", "aperiodic"]:
        for period in [8, 16, 32]:
            for noise in [0.0, 0.5, 1.0, 2.0]:
                acc = []
                for _ in range(5):
                    f = add_noise(wave(period, rng, kind, N), noise, rng)
                    a, b = dr_features(f), dr_features(f.T)
                    acc.append([a[0], a[1], a[2], b[0], b[2], pd_stats(dc_diagram(f))["max_pers"]])
                m = np.mean(acc, 0)
                lines.append(f"{kind},{period},{noise}," + ",".join(f"{v:.5f}" for v in m) + "\n")
        print("part A:", kind)
    (OUT / "sweep.csv").write_text("".join(lines))


def part_bc(n_per_class=40):
    rows = ["noise,features,acc_mean,acc_std\n"]
    ctrl = ["noise,features,acc_mean,acc_std\n"]
    for noise in [0.5, 1.0, 2.0, 3.0]:
        rng = np.random.default_rng(int(noise * 10))
        feats = {k: [] for k in ("acf", "dr", "dc", "ret", "svd")}
        y = []
        for c, kind in enumerate(["travelling", "quasi", "aperiodic"]):
            for _ in range(n_per_class):
                f = add_noise(wave(rng.uniform(10, 24), rng, kind, N), noise, rng)
                feats["acf"].append(vertical_acf(f, max_lag=N // 2))
                feats["dr"].append(dr_features(f))
                s = pd_stats(dc_diagram(f))
                feats["dc"].append([s["count"], s["entropy"], s["max_pers"], s["total"]])
                feats["ret"].append(acf_return(f, N // 2))
                feats["svd"].append(svd_energy(f))
                y.append(c)
        y = np.array(y)
        x = {k: np.array(v) for k, v in feats.items()}
        for name, xx in {"ACF": x["acf"], "DR": x["dr"], "ACF+DR": np.hstack([x["acf"], x["dr"]]), "DC": x["dc"]}.items():
            m, s = accuracy(xx, y)
            rows.append(f"{noise},{name},{m:.4f},{s:.4f}\n")
        for name, xx in {"ACF return": x["ret"], "SVD energy": x["svd"]}.items():
            m, s = accuracy(xx, y)
            ctrl.append(f"{noise},{name},{m:.4f},{s:.4f}\n")
        print("part B/C: noise", noise)
    (OUT / "classification.csv").write_text("".join(rows))
    (OUT / "controls.csv").write_text("".join(ctrl))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    part_a()
    part_bc()
