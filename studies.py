"""The seven parameter studies and the section 3 response comparison."""
from itertools import product

import numpy as np
from scipy.signal import windows

from gibbs import gaussian, l0_epsilon, reconstruct, truncate

N = 400
F = (np.arange(N) - N // 2) / 20
X = np.zeros(N)
X[160:240] = 1
S = 80 * np.sinc(4 * F)
FULL = reconstruct(S)
EPS = np.median(abs(X - FULL))
MAG_EPS = np.median(abs(X - abs(FULL)))
SIGMAS = np.arange(1, 151)
GROUPS = ("blackman_parzen", "hamming", "tukey", "gaussian", "kaiser",
          "exponential", "butterworth")


def butterworth(order, cutoff):
    """Zero-phase digital Butterworth magnitude, cutoff relative to Nyquist."""
    ratio = np.tan(np.pi * abs(F) / 20) / np.tan(np.pi * cutoff / 2)
    # Nyquist is an exact zero. Avoid raising tan(pi/2) to a high power.
    gain = np.zeros_like(F)
    gain[1:] = 1 / np.hypot(1, ratio[1:]**order)
    return gain


def bank(name, section3=False):
    """Return parameter tuples, window matrix, and fixed baselines."""
    if name == "gaussian":
        return [(s,) for s in SIGMAS], gaussian(N, SIGMAS), {
            "sigma60": gaussian(N, 60), "sigma30": gaussian(N, 30)}
    if name == "kaiser":
        params = [(b,) for b in range(1, 651)]
        return params, np.array([windows.kaiser(N, b) for b, in params]), {
            "beta50": windows.kaiser(N, 50), "beta150": windows.kaiser(N, 150)}
    if name == "exponential":
        params = list(product(range(1, 152), range(1, 21)))
        freq = abs(F) / 10
        return params, np.array([np.exp(-a * freq**p) for a, p in params]), {
            "alpha32_power8": np.exp(-32 * freq**8)}
    if name == "butterworth":
        params = list(product(np.arange(1, 100)/100, range(1, 11 if section3 else 21)))
        return params, np.array([butterworth(o, c) for c, o in params]), {
            "order2_028": butterworth(2, .28), "order4_014": butterworth(4, .14)}
    fixed = {
        "blackman_parzen": {"blackman": windows.blackman(N), "parzen": windows.parzen(N)},
        "hamming": {"hamming": windows.hamming(N)},
        "tukey": {"r1": windows.tukey(N, 1), "r05": windows.tukey(N, .5)},
    }
    return [], None, fixed[name]


def scores(spectrum, weights, eps, magnitude):
    y = reconstruct(spectrum * weights)
    return l0_epsilon(X, y, eps, magnitude=magnitude)


def optimize(name, spectrum, params, weights, eps, magnitude):
    counts = scores(spectrum, weights, eps, magnitude)
    i = np.argmax(counts)
    if name == "gaussian":
        sigma = np.median(SIGMAS[counts == counts[i]])
        w = gaussian(N, sigma)
        return (sigma,), w, scores(spectrum, w, eps, magnitude)
    return params[i], weights[i], counts[i]


def study(name, thresholds):
    params, weights, fixed = bank(name)
    magnitude = name != "exponential"
    eps = MAG_EPS if magnitude else EPS
    keys = {"gaussian": ("sigma",), "kaiser": ("beta",),
            "exponential": ("alpha", "power"), "butterworth": ("cutoff", "order")}
    for t in thresholds:
        spec = truncate(S, t)
        row = {"frequency": (200-t)/20, "threshold": t, "epsilon": eps}
        if params:
            best, _, count = optimize(name, spec, params, weights, eps, magnitude)
            row.update(zip(keys[name], best))
            row["search"] = count
        for label, w in fixed.items():
            row[label] = scores(spec, w, eps, magnitude)
        yield row


def section3():
    spec = truncate(S, 120)
    curves = {"Hamming": windows.hamming(N), "Parzen": windows.parzen(N)}
    for name in ("kaiser", "gaussian", "exponential", "butterworth"):
        params, weights, _ = bank(name, section3=True)
        best, w, _ = optimize(name, spec, params, weights, EPS, name != "kaiser")
        label = name.title() + " " + ", ".join(map(str, best))
        curves[label] = w
    orders = [(i,) for i in range(1, 11)]
    weights = np.array([butterworth(i, .207) for i, in orders])
    (order,), w, _ = optimize("butterworth", spec, orders, weights, EPS, True)
    curves[f"Butterworth 0.207, {order}"] = w
    return curves
