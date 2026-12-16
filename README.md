# Gibbs ringing in Fourier reconstruction

How much smoothing removes the ripples near a sharp edge without blurring the edge itself? These Python experiments compare filters on a rectangular pulse with a known ground truth. They implement the one-dimensional studies in [Yue Wang’s MATLAB repository](https://github.com/YWhy24/Filter-Fourier-comparison/tree/9888952960e334cc9ba24cdc42e35a2e22d08308) using NumPy, SciPy and Matplotlib.

![Fourier reconstruction of a rectangular pulse, a close-up of the ringing at the falling edge, and two panels showing how the metrics vary with Gaussian width](figures/first.png)

**Reading the figure.** The blue curve overshoots just before the falling edge. A narrower Gaussian in the frequency domain suppresses more high frequencies, which reduces ringing but spreads the transition. In the lower-right panel, the blue curve counts samples within tolerance. Here, widths from 50 through 56 bins tie at 386 out of 400 samples.

[Research papers](#research-papers) · [Metric](#how-the-metric-works) · [Experiment figures](#experiment-figures) · [Run locally](#run-locally)

## Research papers

1. Yue Wang and John J. Healy (2022). [Automated filter selection for suppression of Gibbs ringing artefacts in MRI](https://doi.org/10.1016/j.mri.2022.07.007). *Magnetic Resonance Imaging*, **93**, 3–10. [Open manuscript](https://researchrepository.ucd.ie/server/api/core/bitstreams/0db7a893-1dca-4210-b8f9-b2b228a610a3/content). The authors evaluated 12 existing metrics and proposed an inlier count for selecting filter parameters and comparing 17 smoothing filters.
2. Yue Wang and John J. Healy (2023). [Image Quality Assessment for Gibbs Ringing Reduction](https://doi.org/10.3390/a16020096). *Algorithms*, **16**(2), 96. This follow-up compares the metric with measures including SSIM and MS-SSIM and investigates how the choice of image region affects evaluation.

## How the metric works

Wang and Healy proposed using $\ell^0_\epsilon$ to answer a simple question about a reconstruction. **How many samples agree with the reference to within a chosen tolerance?**

For a reference signal $x$, a reconstruction $r$ and tolerance $\epsilon > 0$, the score is

$$
\ell^0_\epsilon(x,r) = \sum_{n=1}^{N} \mathbf{1}\!\left( |x_n-r_n| < \epsilon \right).
$$

Each sample contributes one if its absolute error is strictly below the threshold and zero otherwise. For example, with $\epsilon=0.01$, errors of 0.002, 0.009, 0.010 and 0.040 give a score of **2 out of 4**. An error exactly at the threshold does not count.

A weak filter can leave many small oscillations above tolerance. A strong filter can push samples near the edge outside tolerance by blurring the transition. Sweeping the filter width and maximizing the count can reveal a balance between these effects.

**For a fair comparison**, keep the reference, signal scale, evaluation region, error convention and tolerance fixed. A larger count is better for the same number of samples. Divide by $N$ to report a fraction. The score requires a reference and does not distinguish a small miss from a large one, so inspect the edge profile as well. In magnitude mode, the error is $\bigl||x_n|-|r_n|\bigr|$.

### Worked example at 7 Hz

The Gaussian parameter study removes 60 bins at each end of the analytic spectrum. It fixes the tolerance at the median absolute magnitude error of the full Fourier reconstruction, approximately 0.00115624. The 150 candidate widths are measured in frequency bins.

```python
import numpy as np
from gibbs import g_filter, l0_epsilon, truncate
from studies import MAG_EPS, S, SIGMAS, X

spectrum = truncate(S, 60)
candidates = g_filter(spectrum, SIGMAS)
scores = l0_epsilon(X, candidates, MAG_EPS, magnitude=True)
sigma = np.median(SIGMAS[scores == scores.max()])

for width in (30, sigma, 60):
    y = g_filter(spectrum, width)
    count = l0_epsilon(X, y, MAG_EPS, magnitude=True)
    print(f"sigma={width:g}  {count}/{len(X)}  ({count/len(X):.1%})")
```

| Gaussian width | Within tolerance | Fraction |
|---|---:|---:|
| 30 bins | 374 / 400 | 93.5% |
| **53 bins** (median of tied widths) | **386 / 400** | **96.5%** |
| 60 bins | 382 / 400 | 95.5% |

The code evaluates the median width again because the median of tied candidates can fall between grid points. The opening figure uses a different tolerance, approximately 0.00100229, as in the original first experiment.

## Experiment figures

These figures come from the full Python run. Each panel can be regenerated with `python run.py` followed by the study name. See [Run locally](#run-locally) for setup.

### Does the best Gaussian width change with the cutoff?

![Gaussian inlier counts for the grid search and fixed widths of 60 and 30 bins across 199 cutoffs](figures/gaussian.png)

The **search** curve repeats the width selection at each cutoff. The other curves hold the width fixed. The table above describes one vertical slice at 7 Hz.

![Widths selected by the inlier count and PPI across cutoff frequencies](figures/second.png)

The `second` experiment compares the widths selected by two criteria. At 7 Hz, the inlier count selects 53 bins and PPI selects 44. This experiment measures the error before taking the magnitude of the reconstruction.

### What frequencies do the filters retain?

![Frequency responses of Hamming, Parzen, Kaiser, Gaussian, exponential and two Butterworth settings, with cutoff markers at plus and minus 4 Hz](figures/third.png)

The `third` experiment plots filter gain at a 4 Hz cutoff. The vertical lines mark the truncation boundaries. The legend gives the selected parameters (cutoff then order for Butterworth, alpha then power for exponential).

### Additional parameter studies

Expand a study to see the inlier counts across all 199 cutoffs.

<details>
<summary>Kaiser</summary>

![Grid search over beta compared with beta 50 and 150](figures/kaiser.png)

</details>

<details>
<summary>Exponential</summary>

![Joint search over alpha and power compared with alpha 32 and power 8](figures/exponential.png)

</details>

<details>
<summary>Butterworth</summary>

![Joint search over cutoff and order compared with two fixed designs](figures/butterworth.png)

</details>

<details>
<summary>Blackman and Parzen</summary>

![Blackman and Parzen window scores across cutoff frequencies](figures/blackman_parzen.png)

</details>

<details>
<summary>Tukey</summary>

![Tukey taper ratios 1 and 0.5](figures/tukey.png)

</details>

<details>
<summary>Hamming</summary>

![Symmetric Hamming window scores across cutoff frequencies](figures/hamming.png)

</details>

## Run locally

No MATLAB license, external dataset or graphical display is required.

From the repository directory with Python 3.12 on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run.py all --quick
.\.venv\Scripts\python.exe run.py all
```

On macOS/Linux use `python3` and `.venv/bin/python`. Use `--out another_folder` to preserve previous runs. The default destination is `results/`. Quick mode samples five truncations but keeps each filter's full parameter grid. Full mode sweeps 199 truncations. Repeated runs replace same-named results.

## Finding the MATLAB experiments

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

## Implementation notes

The experiments use the analytic spectrum $80\,\mathrm{sinc}(4f)$ and remove the same number of bins from each end. The frequency column is (200 − threshold) / 20 Hz. The metric accepts batches along leading axes and counts along the last axis.

The original scripts use several conventions. First uses the absolute median of the truncated reconstruction error, with complex ordering by magnitude and phase. Second uses median absolute error from the full reconstruction. Parameter studies compare magnitudes except exponential, which uses complex differences. Third uses complex differences for Kaiser and magnitudes for the other searches. Gaussian ties use the median parameter and re-evaluate it. Other grid searches use the first maximum. Second retains only the selected widths, with the first PPI maximum in a tie.

### Reconstructed functions and limitations

Three helpers were absent from the source repository.

- `correlationcalc` implements Equation 8 using centered vectors. Complex inputs use the real part of the Hermitian inner product. Constant vectors return NaN.
- `hfen_calc` defaults to the sum of squared Laplacian-of-Gaussian error magnitudes in Equation 9. Pass `squared=False` for the L2 norm described in the text. Gaussian width 1.5 samples and reflected boundaries are configurable assumptions.
- `butterworth` substitutes a zero-phase digital Butterworth magnitude for MyButter. Cutoff is a fraction of Nyquist. The original implementation is unknown.

Spectral entropy uses a normalized one-sided periodogram as an approximation to MATLAB pentropy. This differs from the later paper's histogram experiment. PSR omits numerically zero baseline bins and exports real and imaginary parts separately. Beta retains the denominator in the MATLAB code. The scripts use the original endpoint normalization except energy uses magnitude squared consistently. Figures are redrawn with Matplotlib.

Tested in Python 3.12 with NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Tests check analytical cases and a scalar Gaussian sweep. Numerical parity with the original MATLAB runtime has not been verified.

Distributed under the [original GNU GPL v3 license](LICENSE).
