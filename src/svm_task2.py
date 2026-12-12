import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from scipy.stats import spearmanr
from scipy.optimize import curve_fit
import argparse
import time
from code3 import vorticity, energy
from paths import DATA, FIGS

KERNELS = {
    'linear': dict(kernel='linear'),
    'poly2': dict(kernel='poly', degree=2),
    'rbf': dict(kernel='rbf', gamma='scale'),
}

def load(L, name):
    d = np.load(DATA / f'xy_L{L}_{name}.npz')
    return d['theta'], d['T'], d['y'], d['chain'], d['Ts'], float(d['T_KT'])

def sigmoid(T, Tc, w):
    return 1 / (1 + np.exp(-(T - Tc) / w))

def fit_Tc(Ts, frac):
    try:
        (Tc, w), _ = curve_fit(sigmoid, Ts, frac, p0=(0.9, 0.05), bounds=([Ts[0], 1e-3], [Ts[-1], 2]))
        return Tc, w
    except RuntimeError:
        return np.nan, np.nan

def bootstrap_Tc(Ts, T_te, chain_te, pred, n_boot, rng):
    # Anteil "hohe T" pro Kette -> Matrix (nT, R); Bootstrap: Ketten pro T mit Zurücklegen ziehen
    pc = np.array([[pred[chain_te == c].mean() for c in np.unique(chain_te[T_te == T])] for T in Ts])
    R = pc.shape[1]
    Tcs = []
    for _ in range(n_boot):
        idx = rng.integers(0, R, pc.shape)
        Tcs.append(fit_Tc(Ts, np.take_along_axis(pc, idx, axis=1).mean(axis=1))[0])
    Tcs = np.asarray(Tcs)
    return np.nanstd(Tcs), pc.std(axis=1, ddof=1) / np.sqrt(R)

def encode(theta, inp):
    if inp == 'spins':
        # cos θ, sin θ respektiert θ ≡ θ + 2π
        return np.concatenate([np.cos(theta), np.sin(theta)], axis=-1).reshape(len(theta), -1)
    if inp == 'w':
        return np.rint(vorticity(theta) / (2*np.pi)).reshape(len(theta), -1)
    raise ValueError(inp)

def crossings(Ts, frac):
    # lineare Interpolation an allen Stellen, wo frac die 1/2 von unten kreuzt
    out = []
    for k in range(len(Ts) - 1):
        a, b = frac[k] - 0.5, frac[k+1] - 0.5
        if a < 0 <= b:
            out.append(Ts[k] + (Ts[k+1] - Ts[k]) * (-a) / (b - a))
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--L', type=int, nargs='+', default=[16, 32])
    p.add_argument('--input', choices=['spins', 'w'], default='spins')
    p.add_argument('--ntrain', type=int, default=0, help='Trainingsset unterabtasten (0 = alles)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--nboot', type=int, default=200)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(1, len(args.L), figsize=(6*len(args.L), 4.5), squeeze=False)
    for ax, L in zip(axes[0], args.L):
        th_tr, T_tr, y_tr, _, Ts, T_KT = load(L, 'train')
        th_te, T_te, y_te, chain_te, _, _ = load(L, 'test')
        if args.ntrain and args.ntrain < len(y_tr):
            idx = rng.choice(len(y_tr), args.ntrain, replace=False)
            th_tr, T_tr, y_tr = th_tr[idx], T_tr[idx], y_tr[idx]
        X_tr, X_te = encode(th_tr, args.input), encode(th_te, args.input)
        z_te = np.exp(1j*th_te)
        m_te = np.abs(z_te.mean(axis=(-2, -1)))
        E_te = energy(z_te) / L**2
        print(f'\n=== L = {L}, input = {args.input}, train {X_tr.shape}, test {X_te.shape} ===')

        for name, kw in KERNELS.items():
            t0 = time.time()
            clf = SVC(**kw).fit(X_tr, y_tr)
            t_fit = time.time() - t0
            acc_tr = clf.score(X_tr, y_tr)
            acc_te = clf.score(X_te, y_te)
            pred = clf.predict(X_te)
            frac = np.array([pred[T_te == T].mean() for T in Ts])
            cr = crossings(Ts, frac)
            Tc, width = fit_Tc(Ts, frac)
            dTc, dfrac = bootstrap_Tc(Ts, T_te, chain_te, pred, args.nboot, rng)
            f = clf.decision_function(X_te)
            r_m = spearmanr(f, m_te)[0]
            r_E = spearmanr(f, E_te)[0]
            cr_str = ', '.join(f'{c:.3f}' for c in cr) if cr else 'keine'
            print(f'{name:7s} fit {t_fit:6.1f} s | acc train {acc_tr:.3f} test {acc_te:.3f} | '
                  f'n_SV {clf.n_support_.sum():5d} | Kreuzung(en): {cr_str} | '
                  f'Sigmoid T_KT = {Tc:.3f} ± {dTc:.3f} (Breite {width:.3f}) | '
                  f'Spearman(f, m) {r_m:+.2f}, (f, E) {r_E:+.2f}')
            ax.errorbar(Ts, frac, yerr=dfrac, marker='o', ms=3, capsize=2,
                        label=f'{name} (acc {acc_te:.2f}, T_c {Tc:.3f}±{dTc:.3f})')

        ax.axhline(0.5, color='gray', lw=0.8)
        ax.axvline(T_KT, color='k', ls='--', lw=0.8, label=f'T_KT = {T_KT}')
        ax.set_xlabel('T'); ax.set_ylabel('Anteil "hohe T"')
        ax.set_title(f'L = {L}, Input: {args.input}')
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIGS / f'svm_{args.input}_L{"-".join(map(str, args.L))}.png'
    fig.savefig(out, dpi=130)
    print(f'\nPlot: {out}')

if __name__ == '__main__':
    main()
