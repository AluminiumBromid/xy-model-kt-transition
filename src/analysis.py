"""Shared functions for Task 2 and 3: load the data, encode the input, estimate T_KT."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from code3 import T_KT, energy, mean_magnetization, vortex_density, vortex_field
from paths import DATA

LS = [16, 32, 64]
INPUTS = ['spins', 'w']


def load(L, split):
    """Angles θ, temperature, label (1 = high T) and chain index of each snapshot."""
    d = np.load(DATA / f'xy_L{L}_{split}.npz')
    return d['theta'], d['T'], d['y'], d['chain']


def encode(theta, inp):
    """Input of shape (N, channels, L, L).

    'spins' gives the two channels (cos θ, sin θ), because θ and θ + 2π are the same spin.
    'w' gives the vortex field with one channel.
    """
    if inp == 'spins':
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return vortex_field(theta)[:, None]


def observables(theta):
    """|m|, E / L² and the vortex density of each snapshot."""
    z = np.exp(1j*theta)
    return {'m': mean_magnetization(z), 'E': energy(z) / theta.shape[-1]**2, 'rho': vortex_density(theta)}


def chain_fractions(pred, chain, n_T):
    """Fraction classified "high T" for each chain, as a matrix (temperature, chain); chains are sorted by T."""
    return (np.bincount(chain, weights=pred) / np.bincount(chain)).reshape(n_T, -1)


def sigmoid(T, Tc, width):
    return 1 / (1 + np.exp(-(T - Tc) / width))


def fit_TKT(Ts, frac):
    """Temperature where a sigmoid fitted to frac(T) crosses 1/2; NaN if the fit does not converge."""
    try:
        (Tc, _), _ = curve_fit(sigmoid, Ts, frac, p0=(T_KT, 0.05), bounds=([Ts[0], 1e-3], [Ts[-1], 2]))
        return Tc
    except RuntimeError:
        return np.nan


def estimate_TKT(Ts, frac, n_boot=200, seed=0):
    """T_KT and its error. Error: bootstrap that resamples the chains of each temperature with replacement."""
    rng = np.random.default_rng(seed)
    n_chains = frac.shape[1]
    boot = [fit_TKT(Ts, np.take_along_axis(frac, rng.integers(0, n_chains, frac.shape), axis=1).mean(axis=1))
            for _ in range(n_boot)]
    return fit_TKT(Ts, frac.mean(axis=1)), np.nanstd(boot)


def evaluate(pred, y, T, chain):
    """Fraction "high T" for each chain, and a dict with test accuracy, T_KT and its error."""
    Ts = np.unique(T)
    frac = chain_fractions(pred, chain, len(Ts))
    Tc, dTc = estimate_TKT(Ts, frac)
    return frac, dict(accuracy=np.mean(pred == y), TKT=Tc, dTKT=dTc)


def report(row):
    """Print one result row."""
    print(f"L = {row['L']:2d}  {row['input']:5s} {row['model']:6s}  accuracy {row['accuracy']:.3f}  "
          f"T_KT = {row['TKT']:.3f} ± {row['dTKT']:.3f}", flush=True)


def plot_fraction(ax, Ts, frac, **kwargs):
    """Mean fraction "high T" against T, with the standard error over the chains."""
    error = frac.std(axis=1, ddof=1) / np.sqrt(frac.shape[1])
    ax.errorbar(Ts, frac.mean(axis=1), yerr=error, marker='o', capsize=2, **kwargs)


def within_T_correlation(f, x, T):
    """Spearman correlation between model output f and observable x at each fixed temperature."""
    return np.array([spearmanr(f[T == t], x[T == t])[0] if np.ptp(f[T == t]) > 0 and np.ptp(x[T == t]) > 0
                     else np.nan for t in np.unique(T)])


def plot_correlations(ax, f, obs, T, title):
    """Within-T correlation of f with |m|, E and the vortex density."""
    for name, label in [('m', '|m|'), ('E', 'E'), ('rho', 'vortex density')]:
        ax.plot(np.unique(T), within_T_correlation(f, obs[name], T), marker='o', label=label)
    ax.axhline(0, color='gray', lw=1)
    ax.axvline(T_KT, color='black', ls='--')
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel('T')
    ax.set_title(title)
