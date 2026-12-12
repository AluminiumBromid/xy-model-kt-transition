import numpy as np
import random as rand
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import sys
from paths import DATA

def plot_config(theta, ax=None, title=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    L = theta.shape[0]
    im = ax.imshow(theta % (2*np.pi), cmap='twilight', vmin=0, vmax=2*np.pi, interpolation='nearest')
    w = np.rint(vorticity(theta) / (2*np.pi)).astype(int)
    for sign, color, name in [(+1, 'lime', 'w = +1'), (-1, 'gold', 'w = -1')]:
        i, j = np.nonzero(w == sign)
        ax.scatter(j + 0.5, i + 0.5, s=25, c=color, edgecolors='black', linewidths=0.5, label=f'{name} ({len(i)})')
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(L - 0.5, -0.5)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[0, np.pi, 2*np.pi])
    cbar.ax.set_yticklabels(['0', 'π', '2π'])
    cbar.set_label('θ')
    ax.legend(loc='upper right', fontsize=8)
    if title:
        ax.set_title(title)
    return ax

def energy(z):
    z_nb = [np.roll(z, -1, axis=-1), np.roll(z, -1, axis=-2)]
    return np.sum(-np.real(np.conj(sum(z_nb)) * z), axis=(-2, -1))

def s(x):
    return x - 2*np.pi*np.round(x/(2*np.pi))

def vorticity(theta):
    # TL -> BL -> BR -> TR: gegen den Uhrzeigersinn auf dem Bildschirm (Zeile 0 oben, wie imshow),
    # damit w = +1 ein Vortex im Sinne des PDFs ist
    plaquette = [theta, np.roll(theta, -1, axis=-2), np.roll(theta, (-1,-1), axis=(-2,-1)),
                 np.roll(theta, -1, axis=-1), theta]
    return sum(s(np.diff(plaquette, axis=0)))

def mean_magnetization(z):
    return np.abs(z.mean(axis=(-2, -1)))

def energy_change(z, z_prop, mask):
    z_nb = [np.roll(z, 1, axis=-1), np.roll(z, -1, axis=-1), np.roll(z, 1, axis=-2), np.roll(z, -1, axis=-2)]
    return -np.real(np.conj(sum(z_nb)[..., mask]) * (z_prop - z[..., mask]))

def half_sweep(z, beta, delta, mask, n, rng):
    size = z.shape[:-2] + (n,)
    delta = np.asarray(delta)[..., None]
    beta = np.asarray(beta)[..., None]
    z_prop = z[..., mask] * np.exp(1j * rng.uniform(-delta, delta, size))
    z_prop /= np.abs(z_prop)
    deltaE = energy_change(z, z_prop, mask)
    accept = rng.random(size) < np.exp(-beta * deltaE)
    z[..., mask] = np.where(accept, z_prop, z[..., mask])
    return z, accept, np.where(accept, deltaE, 0).sum(axis=-1)

def sweep(arr, beta, delta, mask, n, rng):
    accept = np.zeros(arr.shape)
    deltaE = 0
    for m in (mask, ~mask):
        arr, accept[..., m], dE = half_sweep(arr, beta, delta, m, n, rng)
        deltaE = deltaE + dE
    return arr, accept.mean(axis=(-2, -1)), deltaE

def vortex_density(theta):
    w = np.rint(vorticity(theta) / (2*np.pi))
    return np.mean(w != 0, axis=(-2, -1))

def simulate(L, Ts, n_equil, n_meas, n_skip, rng, save_snaps=False):
    shape = (L,L)
    mask = np.fromfunction(lambda i,j: (i+j)%2 == 0, shape)
    n = np.count_nonzero(mask)
    nT = len(Ts)
    theta0 = rng.uniform(0, 2*np.pi, nT)
    arr = np.exp(1j*theta0)[:, None, None] * np.ones((nT,) + shape)
    delta = np.ones(nT)
    E_t = [energy(arr)]
    E, m, rho = [], [], []
    snaps = []
    for t in range(n_equil + n_meas*n_skip):
        arr, rate, deltaE = sweep(arr, 1/Ts, delta, mask, n, rng)
        if t < n_equil:
            # Δ nur während Burn-in anpassen, danach fix (detailed balance)
            delta = np.minimum(np.pi, delta * np.exp(rate - 0.5))
        E_t.append(E_t[-1]+deltaE)
        if t >= n_equil and (t - n_equil + 1) % n_skip == 0:
            E.append(E_t[-1] / (L*L))
            m.append(mean_magnetization(arr))
            rho.append(vortex_density(np.angle(arr)))
            if save_snaps:
                snaps.append(np.angle(arr).astype(np.float32))
    snaps = np.asarray(snaps) if save_snaps else np.empty((0, nT, L, L), np.float32)
    return arr, delta, np.asarray(E_t) / (L*L), np.asarray(E), np.asarray(m), np.asarray(rho), snaps

def run_job(L, Ts, seed, n_equil, n_meas, n_skip, save_snaps=False):
    return simulate(L, Ts, n_equil, n_meas, n_skip, np.random.default_rng(seed), save_snaps)

def join_chunks(parts):
    # arr, delta: Achse 0 | E_t, E, m, rho: Achse -1 | snaps: Achse 1
    T_axis = (0, 0, -1, -1, -1, -1, 1)
    return tuple(np.concatenate(x, axis=a) for a, x in zip(T_axis, zip(*parts)))

def run_parallel(Ls, Ts, n_equil, n_meas, n_skip, n_chunks, save_snaps=False):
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
            print(f'[{i}/{len(jobs)}] L={L}, chunk {k} fertig ({time.time()-t0:.1f} s)', flush=True)
    return {L: join_chunks(parts[L]) for L in Ls}

def save_dataset(path, results_L, Ts_chain, T_KT, rng=None, **params):
    # Ts_chain: Temperatur jeder Kette (np.repeat(Ts, R) -> R unabhängige Ketten pro T)
    # rng gegeben: jeder Snapshot wird global um ein zufälliges φ gedreht (θ -> θ + φ, exakte Symmetrie),
    # damit die Orientierung einer Kette kein Merkmal für den Klassifikator ist
    snaps = results_L[6]
    n_meas, nT = snaps.shape[:2]
    theta = snaps.reshape(n_meas*nT, *snaps.shape[2:])
    if rng is not None:
        phi = rng.uniform(0, 2*np.pi, len(theta)).astype(np.float32)
        theta = np.angle(np.exp(1j*(theta + phi[:, None, None]))).astype(np.float32)
    T = np.tile(Ts_chain, n_meas)
    chain = np.tile(np.arange(nT), n_meas)
    y = (T > T_KT).astype(np.int8)
    np.savez_compressed(path, theta=theta, T=T, y=y, chain=chain, Ts=np.unique(Ts_chain), T_KT=T_KT,
                        delta=results_L[1], rotated=rng is not None, **params)

if __name__ == '__main__':
    T_KT = 0.893

    if len(sys.argv) > 1 and sys.argv[1] == 'dataset':
        Ls = [16, 32, 64]
        Ts = np.round(np.linspace(0.3, 1.5, 41), 3)
        R = 10                          # unabhängige Ketten pro Temperatur
        Ts_chain = np.repeat(Ts, R)
        n_equil, n_skip, n_chunks = 1000, 30, 12
        rot_rng = np.random.default_rng()
        for name, n_meas in [('train', 10), ('test', 5)]:
            t0 = time.time()
            results = run_parallel(Ls, Ts_chain, n_equil, n_meas, n_skip, n_chunks, save_snaps=True)
            for L in Ls:
                path = DATA / f'xy_L{L}_{name}.npz'
                save_dataset(path, results[L], Ts_chain, T_KT, rng=rot_rng,
                             L=L, n_equil=n_equil, n_skip=n_skip, R=R)
                snaps = results[L][6]
                m_snap = np.abs(np.exp(1j*snaps).mean(axis=(-2, -1)))
                print(f'{path.name}: theta {snaps.shape[0]*snaps.shape[1]}×{L}×{L} '
                      f'({len(Ts)} T × {R} Ketten × {n_meas}), '
                      f'high-T Anteil {np.mean(Ts > T_KT):.2f}, '
                      f'max|m_snap - m| = {np.abs(m_snap - results[L][4]).max():.1e}')
            print(f'{name}: {time.time()-t0:.1f} s')
        sys.exit()

    Ls = [32, 64, 128]
    Ts = np.linspace(0.3, 1.5, 25)
    n_equil, n_meas, n_skip, n_chunks = 1000, 200, 10, 4
    results = run_parallel(Ls, Ts, n_equil, n_meas, n_skip, n_chunks)

    # (1) Energie gegen Sweeps (größtes L)
    L = Ls[-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    E_t = results[L][2]
    for k in range(0, len(Ts), 4):
        ax.plot(E_t[:, k], lw=0.8, label=f'T = {Ts[k]:.2f}')
    ax.axvline(n_equil, color='k', ls='--', lw=0.8)
    ax.set_xlabel('Sweep'); ax.set_ylabel('E / L²'); ax.set_title(f'Equilibrierung, L = {L}')
    ax.legend(fontsize=7)
    fig.tight_layout()

    # (2) Observablen gegen T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    labels = ['⟨E⟩ / L²', '⟨m⟩', 'Vortex-Dichte']
    for L in Ls:
        for ax, obs in zip(axes, results[L][3:6]):
            ax.errorbar(Ts, obs.mean(axis=0), yerr=obs.std(axis=0)/np.sqrt(n_meas),
                        marker='o', ms=3, capsize=2, label=f'L = {L}')
    for ax, lab in zip(axes, labels):
        ax.axvline(T_KT, color='k', ls='--', lw=0.8)
        ax.set_xlabel('T'); ax.set_ylabel(lab); ax.legend()
    fig.tight_layout()

    # (3) Snapshots
    L = Ls[0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, T in zip(axes, [0.6, T_KT, 1.3]):
        k = np.argmin(np.abs(Ts - T))
        plot_config(np.angle(results[L][0][k]), ax=ax, title=f'L = {L}, T = {Ts[k]:.2f}')
    fig.tight_layout()
    plt.show()
