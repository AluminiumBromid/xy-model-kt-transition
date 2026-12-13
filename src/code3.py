"""Task 1: Metropolis simulation of the 2D XY model.

  python src/code3.py           -> figures/task1_*.png (simulation for L = 16, 32, 64)
  python src/code3.py dataset   -> data/xy_L*_{train,test}.npz (dataset for Task 2 and 3)

Spins are stored as complex numbers z = exp(iθ). All lattice functions act on the last two axes,
so one array of shape (grids, L, L) holds all temperatures and chains at once.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import matplotlib.pyplot as plt

from paths import DATA, FIGS, STYLE

T_KT = 0.893


def energy(z):
    """Total energy E = -Σ_<ij> cos(θ_i - θ_j) of each grid."""
    z_nb = [np.roll(z, -1, axis=-1), np.roll(z, -1, axis=-2)]
    return np.sum(-np.real(np.conj(sum(z_nb)) * z), axis=(-2, -1))


def mean_magnetization(z):
    """|m| = |mean of all spins| of each grid."""
    return np.abs(z.mean(axis=(-2, -1)))


def wrap_angle(x):
    """Map an angle into the interval [-π, π]."""
    return x - 2*np.pi*np.round(x/(2*np.pi))


def vorticity(theta):
    """Sum of the wrapped angle differences around each plaquette: 0, +2π (vortex) or -2π (antivortex).

    The plaquette is walked counterclockwise as imshow draws it (row 0 at the top).
    """
    plaquette = [theta, np.roll(theta, -1, axis=-2), np.roll(theta, (-1, -1), axis=(-2, -1)),
                 np.roll(theta, -1, axis=-1), theta]
    return sum(wrap_angle(np.diff(plaquette, axis=0)))


def vortex_field(theta):
    """w = +1 for a vortex, -1 for an antivortex and 0 otherwise, for each plaquette."""
    return np.rint(vorticity(theta) / (2*np.pi))


def vortex_density(theta):
    """Fraction of plaquettes with a vortex or an antivortex."""
    return np.mean(vortex_field(theta) != 0, axis=(-2, -1))


def energy_change(z, z_prop, mask):
    """Energy change of each site in mask if its spin changes to z_prop (its neighbours stay the same)."""
    z_nb = [np.roll(z, 1, axis=-1), np.roll(z, -1, axis=-1), np.roll(z, 1, axis=-2), np.roll(z, -1, axis=-2)]
    return -np.real(np.conj(sum(z_nb)[..., mask]) * (z_prop - z[..., mask]))


def half_sweep(z, beta, delta, mask, n, rng):
    """One Metropolis update of all n sites in mask; no two of them are neighbours."""
    size = z.shape[:-2] + (n,)
    delta = np.asarray(delta)[..., None]
    beta = np.asarray(beta)[..., None]
    z_prop = z[..., mask] * np.exp(1j * rng.uniform(-delta, delta, size))
    z_prop /= np.abs(z_prop)
    deltaE = energy_change(z, z_prop, mask)
    accept = rng.random(size) < np.exp(-beta * deltaE)
    z[..., mask] = np.where(accept, z_prop, z[..., mask])
    return z, accept, np.where(accept, deltaE, 0).sum(axis=-1)


def sweep(z, beta, delta, mask, n, rng):
    """One sweep: first the black sites of the checkerboard, then the white sites.

    Returns the new spins, the acceptance rate and the energy change of each grid.
    """
    accept = np.zeros(z.shape)
    deltaE = 0
    for m in (mask, ~mask):
        z, accept[..., m], dE = half_sweep(z, beta, delta, m, n, rng)
        deltaE += dE
    return z, accept.mean(axis=(-2, -1)), deltaE


def simulate(L, Ts, n_equil, n_meas, n_skip, rng, save_snaps=False):
    """One Markov chain for each temperature in Ts, all in one array.

    Each chain starts with all spins aligned in a random direction. During the first n_equil sweeps
    (burn-in) the step size Δ adapts to an acceptance rate of 1/2; after that Δ stays fixed, as detailed
    balance requires. Then E, |m| and the vortex density are measured every n_skip sweeps, n_meas times.

    Returns a dict: 'z' final spins (grids, L, L), 'delta' step sizes (grids,), 'E_t' E / L² after each
    sweep (sweeps + 1, grids), 'E', 'm', 'rho' measurements (n_meas, grids) and 'snaps' the measured
    angles θ (n_meas, grids, L, L), empty unless save_snaps is True.
    """
    shape = (L, L)
    mask = np.fromfunction(lambda i, j: (i + j) % 2 == 0, shape)
    n = np.count_nonzero(mask)
    nT = len(Ts)
    theta0 = rng.uniform(0, 2*np.pi, nT)
    z = np.exp(1j*theta0)[:, None, None] * np.ones((nT,) + shape)
    delta = np.ones(nT)
    E_t = [energy(z)]
    E, m, rho = [], [], []
    snaps = []
    for t in range(n_equil + n_meas*n_skip):
        z, rate, deltaE = sweep(z, 1/Ts, delta, mask, n, rng)
        if t < n_equil:
            delta = np.minimum(np.pi, delta * np.exp(rate - 0.5))
        E_t.append(E_t[-1] + deltaE)
        if t >= n_equil and (t - n_equil + 1) % n_skip == 0:
            E.append(E_t[-1] / (L*L))
            m.append(mean_magnetization(z))
            rho.append(vortex_density(np.angle(z)))
            if save_snaps:
                snaps.append(np.angle(z).astype(np.float32))
    return {'z': z, 'delta': delta, 'E_t': np.asarray(E_t) / (L*L), 'E': np.asarray(E), 'm': np.asarray(m),
            'rho': np.asarray(rho), 'snaps': np.asarray(snaps) if save_snaps else np.empty((0, nT, L, L), np.float32)}


GRID_AXIS = {'z': 0, 'delta': 0, 'E_t': 1, 'E': 1, 'm': 1, 'rho': 1, 'snaps': 1}


def run_job(L, Ts, seed, n_equil, n_meas, n_skip, save_snaps=False):
    """simulate() with its own random generator; a top-level function, so that a worker process can run it."""
    return simulate(L, Ts, n_equil, n_meas, n_skip, np.random.default_rng(seed), save_snaps)


def run_parallel(Ls, Ts, n_equil, n_meas, n_skip, n_chunks, save_snaps=False):
    """Split Ts into n_chunks, simulate all chunks for all L in parallel and join the chunks again.

    GRID_AXIS gives the axis of each result that runs over the grids, i.e. the axis to join along.
    """
    chunks = np.array_split(Ts, n_chunks)
    jobs = [(L, k) for L in Ls for k in range(n_chunks)]
    seeds = np.random.SeedSequence().spawn(len(jobs))
    parts = {L: [None]*n_chunks for L in Ls}
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        futures = {ex.submit(run_job, L, chunks[k], seed, n_equil, n_meas, n_skip, save_snaps): (L, k)
                   for (L, k), seed in zip(jobs, seeds)}
        for i, f in enumerate(as_completed(futures), 1):
            L, k = futures[f]
            parts[L][k] = f.result()
            print(f'[{i}/{len(jobs)}] L={L}, chunk {k} done ({time.time()-t0:.1f} s)', flush=True)
    return {L: {key: np.concatenate([p[key] for p in parts[L]], axis=axis) for key, axis in GRID_AXIS.items()}
            for L in Ls}


def save_dataset(path, result, Ts_chain, rng, **params):
    """Save all snapshots of one L with labels y = (T > T_KT) and the chain index of each snapshot.

    Each snapshot gets a random global rotation θ -> θ + φ. This is an exact symmetry, so the physics stays
    the same, but the direction of a chain can no longer be a feature for the classifier.
    """
    snaps = result['snaps']
    n_meas, nT = snaps.shape[:2]
    theta = snaps.reshape(n_meas*nT, *snaps.shape[2:])
    phi = rng.uniform(0, 2*np.pi, len(theta)).astype(np.float32)
    theta = np.angle(np.exp(1j*(theta + phi[:, None, None]))).astype(np.float32)
    T = np.tile(Ts_chain, n_meas)
    chain = np.tile(np.arange(nT), n_meas)
    y = (T > T_KT).astype(np.int8)
    np.savez_compressed(path, theta=theta, T=T, y=y, chain=chain, Ts=np.unique(Ts_chain), T_KT=T_KT,
                        delta=result['delta'], **params)


def make_dataset():
    """Training set (10 snapshots per chain) and test set (5 per chain, separate runs) for Task 2 and 3."""
    Ls = [16, 32, 64]
    Ts = np.round(np.linspace(0.3, 1.5, 41), 3)
    R = 10
    Ts_chain = np.repeat(Ts, R)
    n_equil, n_skip, n_chunks = 1000, 30, 12
    rot_rng = np.random.default_rng()
    for name, n_meas in [('train', 10), ('test', 5)]:
        t0 = time.time()
        results = run_parallel(Ls, Ts_chain, n_equil, n_meas, n_skip, n_chunks, save_snaps=True)
        for L in Ls:
            path = DATA / f'xy_L{L}_{name}.npz'
            save_dataset(path, results[L], Ts_chain, rot_rng, L=L, n_equil=n_equil, n_skip=n_skip, R=R)
            print(f'{path.name}: {len(Ts)} T × {R} chains × {n_meas} snapshots of {L}×{L}', flush=True)
        print(f'{name}: {time.time()-t0:.1f} s')


def plot_config(theta, ax, title):
    """Draw one configuration: colour = spin angle, green dots = vortices, yellow dots = antivortices."""
    w = vortex_field(theta)
    ax.imshow(theta % (2*np.pi), cmap='twilight', vmin=0, vmax=2*np.pi, interpolation='nearest')
    for sign, color in [(+1, '#3BD16F'), (-1, '#F2C230')]:
        i, j = np.nonzero(w == sign)
        ax.scatter(j + 0.5, i + 0.5, s=60, c=color, edgecolors='black', linewidths=0.8)
    ax.set_title(f'{title}   ({(w == 1).sum()} vortices, {(w == -1).sum()} antivortices)')
    ax.axis('off')


def task1_figures():
    """Equilibration, E, |m| and vortex density against T, and three snapshots; R chains for each T."""
    Ls = [16, 32, 64]
    Ts = np.linspace(0.3, 1.5, 25)
    R = 10
    n_equil, n_meas, n_skip, n_chunks = 1000, 100, 10, 10
    results = run_parallel(Ls, np.repeat(Ts, R), n_equil, n_meas, n_skip, n_chunks)
    plt.style.use(STYLE)

    L = Ls[-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    for k in range(0, len(Ts), 4):
        ax.plot(results[L]['E_t'][:, k*R], lw=1, color=plt.cm.viridis(k / len(Ts)), label=f'T = {Ts[k]:.2f}')
    ax.axvline(n_equil, color='black', ls='--')
    ax.set_xlabel('sweep')
    ax.set_ylabel('energy per spin  E / L²')
    ax.set_title(f'equilibration, L = {L}')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    fig.savefig(FIGS / 'task1_equilibration.png')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    labels = {'E': 'energy per spin  E / L²', 'm': 'magnetization  |m|', 'rho': 'vortex density'}
    for L in Ls:
        for ax, key in zip(axes, labels):
            chain_means = results[L][key].mean(axis=0).reshape(len(Ts), R)
            ax.errorbar(Ts, chain_means.mean(axis=1), yerr=chain_means.std(axis=1) / np.sqrt(R), marker='o',
                        capsize=2, label=f'L = {L}')
    for ax, label in zip(axes, labels.values()):
        ax.axvline(T_KT, color='black', ls='--')
        ax.set_xlabel('T')
        ax.set_ylabel(label)
    axes[1].legend()
    fig.savefig(FIGS / 'task1_observables.png')

    L = 32
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, T in zip(axes, [0.6, T_KT, 1.3]):
        k = np.argmin(np.abs(Ts - T))
        plot_config(np.angle(results[L]['z'][k*R]), ax, f'T = {Ts[k]:.2f}')
    fig.savefig(FIGS / 'task1_snapshots.png')


if __name__ == '__main__':
    if 'dataset' in sys.argv:
        make_dataset()
    else:
        task1_figures()
