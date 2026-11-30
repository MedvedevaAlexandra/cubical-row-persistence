"""E02. On stationary fields, does DR add anything to the autocorrelation function?

Two classification tasks, 4 classes x 30 images of 128 x 128, overlapping parameter
bins plus noise: Gaussian random fields by smoothing width, Voronoi grain maps by
number of grains. Feature sets: vertical ACF (lags 0..32); DR (number of H1 bars,
entropy, longest bar, total persistence); ACF + DR; DC (same four numbers).
Logistic regression, 5-fold cross-validation repeated 5 times.
Output: results/e02_dr_vs_acf/classification.csv
"""
import pathlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dcdr import dc_diagram, dr_diagrams, pd_stats
from dcdr.baselines import vertical_acf
from dcdr.fields import grf, voronoi_distance_map

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "e02_dr_vs_acf"
N, N_PER_CLASS = 128, 30
KEYS = ["count", "entropy", "max_pers", "total"]


def dataset(kind):
    rng = np.random.default_rng(0)
    imgs, y = [], []
    if kind == "grf_sigma":
        for c, (lo, hi) in enumerate([(0.8, 1.6), (1.4, 2.6), (2.4, 4.0), (3.6, 6.0)]):
            for k in range(N_PER_CLASS):
                f = grf(N, rng.uniform(lo, hi), seed=1000 * c + k)
                imgs.append(f + 0.3 * rng.standard_normal(f.shape))
                y.append(c)
    else:
        for c, (lo, hi) in enumerate([(8, 16), (14, 28), (24, 48), (40, 80)]):
            for k in range(N_PER_CLASS):
                f = voronoi_distance_map(int(rng.integers(lo, hi)), seed=1000 * c + k, n=N)
                imgs.append(f + 0.02 * f.std() * rng.standard_normal(f.shape))
                y.append(c)
    return imgs, np.array(y)


def stats(dgm):
    s = pd_stats(dgm)
    return [s[k] for k in KEYS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["dataset,features,acc_mean,acc_std\n"]
    for kind in ["grf_sigma", "voronoi_grains"]:
        imgs, y = dataset(kind)
        acf = np.array([vertical_acf(f) for f in imgs])
        dr = np.array([stats(dr_diagrams(f, rescale=True)[1]) for f in imgs])
        dc = np.array([stats(dc_diagram(f)) for f in imgs])
        for name, x in {"ACF": acf, "DR": dr, "ACF+DR": np.hstack([acf, dr]), "DC": dc}.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            accs = [cross_val_score(clf, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=r)).mean()
                    for r in range(5)]
            lines.append(f"{kind},{name},{np.mean(accs):.4f},{np.std(accs):.4f}\n")
            print(f"{kind:<15} {name:<7} {np.mean(accs):.3f}")
    (OUT / "classification.csv").write_text("".join(lines))


if __name__ == "__main__":
    main()
