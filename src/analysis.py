"""Gemeinsame Funktionen für Task 2 und 3: Daten laden, Eingabe kodieren, T_KT schätzen."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from code3 import energy, mean_magnetization, vortex_density, vorticity
from paths import DATA

T_KT = 0.893
LS = [16, 32, 64]
INPUTS = ['spins', 'w']


def load(L, split):
    """Snapshots θ, Temperatur, Label (1 = hohe T) und Ketten-Index jedes Snapshots."""
    d = np.load(DATA / f'xy_L{L}_{split}.npz')
    return d['theta'], d['T'], d['y'], d['chain']


def encode(theta, inp):
    """(N, Kanäle, L, L): spins -> (cos θ, sin θ), weil θ und θ + 2π derselbe Spin sind; w -> Vortex-Feld."""
    if inp == 'spins':
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return np.rint(vorticity(theta) / (2*np.pi))[:, None]


def observables(theta):
    z = np.exp(1j*theta)
    return {'m': mean_magnetization(z), 'E': energy(z) / theta.shape[-1]**2, 'rho': vortex_density(theta)}


def chain_fractions(pred, chain, n_T):
    """Anteil "hohe T" pro Kette als Matrix (Temperatur, Kette); die Ketten sind nach T sortiert."""
    return (np.bincount(chain, weights=pred) / np.bincount(chain)).reshape(n_T, -1)


def sigmoid(T, Tc, width):
    return 1 / (1 + np.exp(-(T - Tc) / width))


def fit_TKT(Ts, frac):
    """Temperatur, bei der die angepasste Sigmoide 1/2 kreuzt."""
    try:
        (Tc, _), _ = curve_fit(sigmoid, Ts, frac, p0=(T_KT, 0.05), bounds=([Ts[0], 1e-3], [Ts[-1], 2]))
        return Tc
    except RuntimeError:   # Fit konvergiert nicht
        return np.nan


def estimate_TKT(Ts, frac, n_boot=200, seed=0):
    """T_KT und sein Fehler (Bootstrap: Ketten pro Temperatur mit Zurücklegen neu ziehen)."""
    rng = np.random.default_rng(seed)
    n_T, n_chains = frac.shape
    boot = [fit_TKT(Ts, np.take_along_axis(frac, rng.integers(0, n_chains, frac.shape), axis=1).mean(axis=1))
            for _ in range(n_boot)]
    return fit_TKT(Ts, frac.mean(axis=1)), np.nanstd(boot)


def evaluate(pred, y, T, chain):
    """Anteil "hohe T" pro Kette, Test-Genauigkeit und geschätztes T_KT."""
    Ts = np.unique(T)
    frac = chain_fractions(pred, chain, len(Ts))
    Tc, dTc = estimate_TKT(Ts, frac)
    return frac, dict(accuracy=np.mean(pred == y), TKT=Tc, dTKT=dTc)


def report(row):
    print(f"L = {row['L']:2d}  {row['input']:5s} {row['model']:6s}  accuracy {row['accuracy']:.3f}  "
          f"T_KT = {row['TKT']:.3f} ± {row['dTKT']:.3f}", flush=True)


def plot_fraction(ax, Ts, frac, **kwargs):
    error = frac.std(axis=1, ddof=1) / np.sqrt(frac.shape[1])
    ax.errorbar(Ts, frac.mean(axis=1), yerr=error, marker='o', capsize=2, **kwargs)


def within_T_correlation(f, x, T):
    """Spearman-Korrelation zwischen Modell-Ausgabe f und Observable x bei jeder festen Temperatur."""
    return np.array([spearmanr(f[T == t], x[T == t])[0] if np.ptp(f[T == t]) > 0 and np.ptp(x[T == t]) > 0
                     else np.nan for t in np.unique(T)])


def plot_correlations(ax, f, obs, T, title):
    for name, label in [('m', '|m|'), ('E', 'E'), ('rho', 'vortex density')]:
        ax.plot(np.unique(T), within_T_correlation(f, obs[name], T), marker='o', label=label)
    ax.axhline(0, color='gray', lw=1)
    ax.axvline(T_KT, color='black', ls='--')
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel('T')
    ax.set_title(title)
