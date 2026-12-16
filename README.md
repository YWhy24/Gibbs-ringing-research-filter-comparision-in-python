# data-challenge

## Gibbs ringing in Fourier reconstruction

Python port of Yue Wang's [Filter-Fourier-comparison at 9888952](https://github.com/YWhy24/Filter-Fourier-comparison/tree/9888952960e334cc9ba24cdc42e35a2e22d08308).
Investigate the trade-off between ringing and blur in a 400-sample rectangular pulse. No MATLAB, external datasets or display server required.

### Run locally

From the repository directory with Python 3.12 on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run.py all --quick
.\.venv\Scripts\python.exe run.py all
```

On macOS/Linux use `python3` and `.venv/bin/python`. Use `--out another_folder` to preserve previous runs. The default destination is `results/`. Quick mode samples five truncations but keeps each filter's full parameter grid. Full mode sweeps 199 truncations. Repeated runs replace same-named results.

### Finding the MATLAB experiments

| Original file or group | Python entry point | Output |
|---|---|---|
| first_section_plot | `python run.py first` | Pulse, edge zoom, beta and PPI comparison, raw and normalized metrics for 150 Gaussian widths |
| second_section_plot | `python run.py second` | Sigma preferred by the inlier count and PPI at each cutoff |
| plot_section_3 | `python run.py third` | Filter gains at truncation 120, including both Butterworth searches |
| parameter_explanation_* | `python run.py gaussian` or any study below | Inlier curves, fixed settings and selected parameters where applicable |
| FFTandTruncation, G_filter, laplace1d, beta_calculation, metrics_calculation, metrics_normalization | [gibbs.py](gibbs.py) | Numerical functions |
| createfigure | [run.py](run.py) function `createfigure(x, curves)` | Pass a dictionary of named curves, including externally supplied series |

[studies.py](studies.py) provides seven parameter studies.

| Argument | Search or fixed comparison |
|---|---|
| blackman_parzen | Blackman and Parzen |
| hamming | Symmetric Hamming |
| tukey | Ratios 1 and 0.5 |
| gaussian | Sigma 1–150 vs 60 and 30 |
| kaiser | Beta 1–650 vs 50 and 150 |
| exponential | Alpha 1–151, power 1–20 vs (32, 8) |
| butterworth | Cutoff 0.01–0.99 in steps of 0.01, order 1–20 vs (0.28, 2) and (0.14, 4) |

Each study writes PNG and CSV instead of saving the entire MATLAB workspace. The original 18-series plotting helper only labels supplied data. This port computes the filters present in the scripts, not all 17 methods discussed in the paper.

### Reuse the metric

```python
from gibbs import g_filter, l0_epsilon, truncate
from studies import S, X, MAG_EPS

y = g_filter(truncate(S, 60), 30)
print(l0_epsilon(X, y, MAG_EPS, magnitude=True))
```

Higher is better. Count samples with absolute error strictly below epsilon. The magnitude option compares absolute values first. Inputs can be batched along leading axes. The experiments use the analytic spectrum 80 sinc(4f) and remove the same number of bins from each end. The frequency column is (200 − threshold) / 20 Hz.

The original scripts use several conventions. First uses the absolute median of the truncated reconstruction error, with complex ordering by magnitude and phase. Second uses median absolute error from the full reconstruction. Parameter studies compare magnitudes except exponential, which uses complex differences. Third uses complex differences for Kaiser and magnitudes for the other searches. Gaussian ties use the median parameter and re-evaluate it. Other grid searches use the first maximum. Second retains only the selected widths, with the first PPI maximum in a tie.

### Reconstructed functions and limitations

See Wang & Healy, [Automated filter selection for suppression of Gibbs ringing artefacts in MRI](https://doi.org/10.1016/j.mri.2022.07.007) ([author manuscript](https://researchrepository.ucd.ie/server/api/core/bitstreams/0db7a893-1dca-4210-b8f9-b2b228a610a3/content)), and [Image Quality Assessment for Gibbs Ringing Reduction](https://doi.org/10.3390/a16020096).

Three helpers were absent from the source repository.

- `correlationcalc` implements Equation 8 using centered vectors. Complex inputs use the real part of the Hermitian inner product. Constant vectors return NaN.
- `hfen_calc` defaults to the sum of squared Laplacian-of-Gaussian error magnitudes in Equation 9. Pass `squared=False` for the L2 norm described in the text. Gaussian width 1.5 samples and reflected boundaries are configurable assumptions.
- `butterworth` substitutes a zero-phase digital Butterworth magnitude for MyButter. Cutoff is a fraction of Nyquist. The original implementation is unknown.

Spectral entropy uses a normalized one-sided periodogram as an approximation to MATLAB pentropy. This differs from the later paper's histogram experiment. PSR omits numerically zero baseline bins and exports real and imaginary parts separately. Beta retains the denominator in the MATLAB code. The scripts use the original endpoint normalization except energy uses magnitude squared consistently. Figures are redrawn with Matplotlib.

Tested in Python 3.12 with NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Tests check analytical cases and a scalar Gaussian sweep. Numerical parity with the original MATLAB runtime has not been verified.

Distributed under the [original GNU GPL v3 license](LICENSE).
