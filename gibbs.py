"""Centred Fourier reconstruction and metrics for one-dimensional signals."""
import numpy as np
from scipy.ndimage import gaussian_laplace
from scipy.signal import periodogram
from scipy.stats import entropy


def truncate(spectrum, threshold):
    """Remove threshold bins at each end of a centred spectrum."""
    out = np.array(spectrum, copy=True)
    if not 0 <= threshold <= out.shape[-1] // 2:
        raise ValueError("Invalid truncation")
    if threshold:
        out[..., :threshold] = out[..., -threshold:] = 0
    return out


def fft_and_truncation(signal, threshold):
    return truncate(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(signal))), threshold)


def reconstruct(spectrum):
    """Accept individual spectra or rows of spectra."""
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(spectrum, axes=-1)), axes=-1)


def gaussian(n, sigma):
    sigma = np.asarray(sigma)
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    return np.exp(-0.5 * ((np.arange(n) - n // 2) / sigma[..., None]) ** 2)


def g_filter(spectrum, sigma):
    return reconstruct(spectrum * gaussian(len(spectrum), sigma))


def l0_epsilon(reference, estimate, epsilon, *, magnitude=False):
    """Count strict inliers along the last axis. Larger is better."""
    x, y = np.asarray(reference), np.asarray(estimate)
    if x.shape[-1] != y.shape[-1] or epsilon < 0:
        raise ValueError("Check signal lengths and epsilon")
    if magnitude:
        x, y = abs(x), abs(y)
    return np.count_nonzero(abs(x - y) < epsilon, axis=-1)


def laplace1d(x):
    return np.pad(np.diff(x, n=2), (1, 1))


def beta_calculation(x, y):
    """Keep the original non-Pearson denominator."""
    a, b = abs(laplace1d(x)), abs(laplace1d(y))
    product = (a - a.mean()) * (b - b.mean())
    norm = np.linalg.norm(product)
    return product.sum() / norm if norm else np.nan


def ppi(y, baseline):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / np.mean(abs(y) / abs(baseline), axis=-1)


NAMES = ("mse", "variance", "psnr", "entropy", "beta", "error_variance",
         "max_error", "snr", "energy", "correlation", "ppi", "hfen", "psr")


def hfen_calc(y, x, sigma=1.5, *, squared=True, mode="reflect"):
    """Wang & Healy (2022), Eq. 9. Use squared=False for the L2 norm."""
    error = np.asarray(x, dtype=complex) - y
    log = gaussian_laplace(error, sigma=sigma, mode=mode)
    energy = np.sum(abs(log)**2)
    return energy if squared else np.sqrt(energy)


def correlationcalc(x, y):
    """Eq. 8, extended to complex samples by a real Hermitian product."""
    a, b = x - np.mean(x), y - np.mean(y)
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return np.vdot(a, b).real / scale if scale else np.nan


def metrics_calculation(x, y, baseline):
    """Return all 13 columns in the original order. See README for substitutions."""
    error = abs(y - x)
    mse = np.mean(error**2)
    power = periodogram(abs(y), detrend=False)[1]
    a, b = np.fft.fft(y), np.fft.fft(baseline)
    valid = abs(b) > np.finfo(float).eps * len(b) * abs(b).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        psr = np.sqrt((a[valid] / b[valid])**2).mean() if valid.any() else np.nan
        return np.array([
            mse, np.var(y, ddof=1), 10*np.log10(abs(y).max()**2 / mse),
            entropy(power) / np.log(len(power)), beta_calculation(x, y),
            np.var(error, ddof=1), error.max(), 10*np.log10(np.mean(abs(x)**2) / mse),
            np.sum(abs(y)**2), correlationcalc(x, y), ppi(y, baseline),
            hfen_calc(y, x), psr,
        ])


def metrics_normalization(x, spectrum, rows):
    baseline = reconstruct(spectrum)
    unfiltered = metrics_calculation(x, baseline, baseline)
    dc = metrics_calculation(x, g_filter(spectrum, 1e-5), baseline)
    low, high = unfiltered.copy(), dc.copy()
    reverse = [2, 3, 4, 8, 12]
    low[reverse], high[reverse] = dc[reverse], unfiltered[reverse]
    low[4], high[12] = 0, 1
    low[9:11], high[9:11] = 0, 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rows - low) / (high - low)
