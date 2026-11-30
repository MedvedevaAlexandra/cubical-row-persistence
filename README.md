# Cubical vs. row-correlation persistent homology of surface images

This repository compares two ways to compute persistent homology of an image and asks
which kinds of images each of them is suited to. A two-page summary is in
[`report/project-summary.pdf`](report/project-summary.pdf).

## Origin of the question

An existing analysis pipeline for atomic force microscopy images of surfaces
(Zhukov et al., *ACS Appl. Eng. Mater.* 1 (2023), 2084–2091) passed the height map to a
Vietoris–Rips complex as if it were a distance matrix. A height matrix is not symmetric,
and GUDHI reads only its lower triangle, so the barcode depended on how the image was
stored: transposing or rotating a map changed it. This project replaces that step with two
well-defined constructions and compares them.

## The two constructions

For an image `f` on an `N × N` grid:

- **DC** — the cubical sublevel-set filtration of `f`. Pixels are the top-dimensional cells
  and carry the values of `f`; edges and vertices get the minimum of the adjacent pixels
  (T-construction, `gudhi.CubicalComplex(top_dimensional_cells=...)`; on the T and V
  constructions see Bleile et al.).
- **DR** — the Vietoris–Rips filtration on the rows of `f`. Each row is centred and
  normalised to a unit vector `z_i`; the distance between rows `i` and `j` is the chord
  `‖z_i − z_j‖ = √(2 − 2ρ_ij)`, where `ρ_ij` is their Pearson correlation.

Both are implemented in [`src/dcdr/constructions.py`](src/dcdr/constructions.py).

## What follows from the definitions

| Transformation of the image | DC | DR |
|---|---|---|
| rotation, reflection, transposition | invariant | changes (rows become columns) |
| permutation of the rows | changes | invariant |
| one permutation of the columns applied to all rows | changes | invariant |
| row `r_i ↦ a_i r_i + b_i`, `a_i > 0` | changes | invariant |
| strictly increasing recalibration `g ∘ f` | bars map to `(g(b), g(d))`; count kept, entropy changes | changes |

In particular, **DR does not see the order of the rows**: it depends only on the set of
normalised row profiles.

**No H1 for decaying correlations.** If the distance between rows depends only on `|i − j|`
and does not decrease with it, then at every threshold the Rips graph joins exactly the
rows with `|i − j| ≤ k`. Vertex 1 is simplicial (its neighbours form a clique), so the
clique complex collapses vertex by vertex to a point, and DR has no classes in dimension
≥ 1. This applies to the exact row correlations of a Gaussian random field,
`exp(−(i − j)² / (4σ_x²))`.

All statements in this section are checked in [`tests/test_symmetries.py`](tests/test_symmetries.py).

## Experiments and results

| Experiment | Question | Result |
|---|---|---|
| [`e01`](experiments/e01_entropy_vs_smoothing.py) | How do DC and DR react to smoothing of a Gaussian random field? | Both entropies are linear in `log σ`, slopes −2.11 (DC) and −1.78 (DR). The DC slope follows the number of critical points of the field (Kac–Rice), the DR slope the number of noise bars (e03). |
| [`e02`](experiments/e02_dr_vs_acf.py) | On stationary fields, does DR add anything to the autocorrelation function (ACF)? | No. Classifying fields by smoothing width: ACF 0.81, DR 0.83, ACF + DR 0.81, DC 0.77. Classifying Voronoi grain maps by the number of grains: DC 0.71, ACF 0.65, DR 0.57. |
| [`e03`](experiments/e03_origin_of_dr_bars.py) | Where do the H1 bars of DR come from on stationary fields? | From the sampling error of the estimated correlations: with the exact correlations the H1 diagram is empty in all 36 settings, while the estimated ones give 135–394 bars at `σ_x = 0.5` and 11–14 at `σ_x = 4`. A travelling wave has exactly one H1 bar even with exact correlations. |
| [`e04`](experiments/e04_periodicity.py) | What does DR see in periodic and quasi-periodic patterns? | A travelling wave gives one long H1 bar (0.93–1.54 without noise), two waves with incommensurable periods give a torus (two H1 bars and one H2 bar), a standing wave gives nothing. Classifying the three wave types: DR 1.00, ACF 0.86, DC 0.66 at noise 0.5; DR 0.44, ACF 0.80, DC 0.45 at noise 3. |
| [`e05`](experiments/e05_transposition.py) | Do DC and DR change when the image is transposed? | DC never changes. The DR entropy changes by 2.26 on an SEM image of fibres, by 0.08–0.49 on granular and bumpy images, and by 0.04–0.26 on isotropic random fields. |

![Figure](report/figure.png)

*(a) Change of DR entropy under transposition (DC: exactly 0 for every image).
(b) Longest H1 bar of DR for four synthetic patterns, mean over periods 8, 16, 32.*

## Conclusion

The two methods are complementary. DC suits images whose information lies in the shape of
the relief, such as grains, pores and blob-like structures, and it is insensitive to
orientation. DR suits images with oriented or periodic structure, such as fibres, stripes
and ripples; on random isotropic textures its H1 classes are only sampling noise.

## Limitations and open questions

- **DR versus simpler baselines.** The orientation detected by DR is also visible in the ACF:
  on the fibre image the correlation length is 2 pixels vertically and 21 horizontally
  (e05, native-resolution crop). The three wave types of e04 also differ in the rank of the
  image, and the share of variance in the first two and four principal components separates
  them perfectly at every noise level (e04, part C). These results show what DR responds to,
  not an advantage over every baseline.
- **Persistence entropy is close to the logarithm of the number of bars**, so the entropy
  laws of e01 are mostly laws for bar counts.
- **Real images.** Only a few SEM images were used. A test on real AFM and SEM images with
  phase-randomised surrogates is in progress; its first version failed a control on
  windowed travelling waves and is not included here.
- **3D.** Experiments on synthetic 3D grain structures (DR on slices along each axis finds
  the axis of elongated grains) are not yet included: their generator wraps the volume at
  its faces and will be corrected first.
- Open: do real surfaces have row-profile sets with non-trivial topology, and can a DR bar
  be tested against the noise level predicted by e03?

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest                                  # properties of DC and DR, about 1 min
uv run python experiments/e01_entropy_vs_smoothing.py   # seconds
uv run python experiments/e02_dr_vs_acf.py              # seconds
uv run python experiments/e03_origin_of_dr_bars.py      # about 1 min
uv run python experiments/e04_periodicity.py            # about 1.5 min
uv run python experiments/e05_transposition.py          # seconds; SEM part needs data/sem/
```

Results are written to `results/<experiment>/`. All randomness is seeded; the saved tables
in `results/` are reproduced exactly with the pinned versions in `pyproject.toml`. The SEM
images are not distributed with the repository.

## References

- M. V. Zhukov et al. AFM-topological data analysis of brass after ultrasonic surface
  modification. *ACS Appl. Eng. Mater.* 1(8) (2023), 2084–2091.
- C. J. Tralie, J. A. Perea. (Quasi)periodicity quantification in video data, using
  topology. *SIAM J. Imaging Sci.* 11(2) (2018).
- B. Bleile, A. Garin, T. Heiss, K. Maggs, V. Robins. The persistent homology of dual
  digital image constructions. arXiv:2102.11397 (2021).
