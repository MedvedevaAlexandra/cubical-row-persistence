"""E05. Do DC and DR change when the image is transposed?

DC is invariant under transposition by construction; DR compares rows and becomes a
comparison of columns. Persistence entropy of the H1 diagram for M and M^T:
  - Gaussian random fields (isotropic), sigma in {0.5, 2, 6}, 10 realisations;
  - SEM images (fibres, grains, bumps): bottom 10 % (scale bar) cut off, image
    resized to 128 x 128 with anti-aliasing;
  - control: the same SEM images as a native-resolution 128 x 128 centre crop, plus
    the vertical and horizontal correlation length from the ACF (lag where it drops
    below 1/e).
The SEM images are not part of the repository; put them in data/sem/ to run the SEM part.
Output: results/e05_transposition/{grf,sem,sem_native_crop}.csv
"""
import pathlib

import numpy as np
import pandas as pd
from PIL import Image
from skimage import color, io, transform

from dcdr import dc_diagram, dr_diagrams, pd_stats
from dcdr.baselines import vertical_acf
from dcdr.fields import grf

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e05_transposition"
SEM = ROOT / "data" / "sem"
N, SEED, N_REAL, SIGMAS = 128, 42, 10, [0.5, 2.0, 6.0]
SEM_FILES = ["1D-30X.jpg", "2D-30X.jpg", "2D convex-30X-1.jpg"]


def entropies(img):
    return dict(H_DC_M=pd_stats(dc_diagram(img))["entropy"], H_DC_T=pd_stats(dc_diagram(img.T))["entropy"],
                H_DR_M=pd_stats(dr_diagrams(img, rescale=True)[1])["entropy"],
                H_DR_T=pd_stats(dr_diagrams(img.T, rescale=True)[1])["entropy"])


def load_resized(path):
    img = io.imread(path)
    img = color.rgb2gray(img) if img.ndim == 3 else img.astype(float) / 255.0
    img = img[: int(img.shape[0] * 0.9), :]
    return transform.resize(img, (N, N), anti_aliasing=True)


def load_crop(path):
    img = np.asarray(Image.open(path).convert("L"), float)
    img = img[: int(img.shape[0] * 0.9)]
    r0, c0 = (img.shape[0] - N) // 2, (img.shape[1] - N) // 2
    return img[r0:r0 + N, c0:c0 + N]


def corr_length(f):
    a = vertical_acf(f, max_lag=N // 2 - 1)
    return int(np.argmax(a < np.exp(-1))) if (a < np.exp(-1)).any() else N // 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sigma in SIGMAS:
        e = [entropies(grf(N, sigma, seed=SEED + r)) for r in range(N_REAL)]
        d_dc = [abs(x["H_DC_M"] - x["H_DC_T"]) for x in e]
        d_dr = [abs(x["H_DR_M"] - x["H_DR_T"]) for x in e]
        rows.append(dict(label=f"GRF σ={sigma}", H_DC_M=np.mean([x["H_DC_M"] for x in e]),
                         H_DC_T=np.mean([x["H_DC_T"] for x in e]), delta_DC=np.mean(d_dc), delta_DC_std=np.std(d_dc),
                         H_DR_M=np.mean([x["H_DR_M"] for x in e]), H_DR_T=np.mean([x["H_DR_T"] for x in e]),
                         delta_DR=np.mean(d_dr), delta_DR_std=np.std(d_dr)))
    pd.DataFrame(rows).to_csv(OUT / "grf.csv", index=False)
    print(pd.DataFrame(rows)[["label", "delta_DC", "delta_DR"]])

    if not all((SEM / f).exists() for f in SEM_FILES):
        print("SEM images not found in data/sem/; SEM part skipped")
        return
    sem, crop = [], []
    for name in SEM_FILES:
        x = entropies(load_resized(SEM / name))
        sem.append(dict(label=name, H_DC_M=x["H_DC_M"], H_DC_T=x["H_DC_T"], delta_DC=abs(x["H_DC_M"] - x["H_DC_T"]),
                        H_DR_M=x["H_DR_M"], H_DR_T=x["H_DR_T"], delta_DR=abs(x["H_DR_M"] - x["H_DR_T"])))
        f = load_crop(SEM / name)
        x = entropies(f)
        crop.append(dict(label=name, delta_DC=abs(x["H_DC_M"] - x["H_DC_T"]), delta_DR=abs(x["H_DR_M"] - x["H_DR_T"]),
                         corr_len_vertical=corr_length(f), corr_len_horizontal=corr_length(f.T)))
    pd.DataFrame(sem).to_csv(OUT / "sem.csv", index=False)
    pd.DataFrame(crop).to_csv(OUT / "sem_native_crop.csv", index=False)
    print(pd.DataFrame(sem)[["label", "delta_DC", "delta_DR"]])
    print(pd.DataFrame(crop))


if __name__ == "__main__":
    main()
