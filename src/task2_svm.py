"""Task 2: SVMs with linear, polynomial and RBF kernel.

  python src/task2_svm.py        -> results/task2_*, figures/task2_*.png
  python src/task2_svm.py plot   -> only draw the figures again

C and gamma in PARAMS come from task2_tune.py. gamma is a multiple of scikit-learn's gamma='scale',
so the same value works for every L.
"""
import json
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

from analysis import INPUTS, LS, T_KT, encode, evaluate, load, observables, plot_correlations, plot_fraction, report
from paths import FIGS, RESULTS, STYLE

PARAMS = {
    'spins': {'linear': dict(C=1), 'poly': dict(C=1, gamma=1), 'rbf': dict(C=1, gamma=3)},
    'w': {'linear': dict(C=1), 'poly': dict(C=10, gamma=10), 'rbf': dict(C=0.1, gamma=3)},
}


def make_svm(kernel, X, C, gamma=1):
    """SVC with gamma as a multiple of gamma='scale' = 1 / (n_features · X.var())."""
    return SVC(kernel=kernel, degree=2, C=C, gamma=gamma / (X.shape[1] * X.var()))


def features(theta, inp):
    """encode() flattened to one row per snapshot."""
    return encode(theta, inp).reshape(len(theta), -1)


ROT_PHI = np.linspace(0, 2*np.pi, 73)
ROT_T = (0.3, 0.6, 0.9, 1.2, 1.5)
ROT_KERNELS = ('linear', 'rbf')


def rotation_test(svm, theta, T):
    """SVM output when all spins of one configuration turn by the same angle φ, for each φ in ROT_PHI."""
    picks = [np.flatnonzero(np.isclose(T, t))[0] for t in ROT_T]
    return np.array([svm.decision_function(features(theta[i] + ROT_PHI[:, None, None], 'spins')) for i in picks])


def fit():
    """Train all SVMs, evaluate them on the test set and save the results.

    As a control, a linear SVM also gets only one rotation-invariant number (|m|, E or the vortex density).
    """
    results, summary = {}, []
    for L in LS:
        th_tr, _, y_tr, _ = load(L, 'train')
        th_te, T_te, y_te, ch_te = load(L, 'test')
        for inp in INPUTS:
            X_tr, X_te = features(th_tr, inp), features(th_te, inp)
            for kernel, params in PARAMS[inp].items():
                start = time.perf_counter()
                svm = make_svm(kernel, X_tr, **params).fit(X_tr, y_tr)
                seconds = time.perf_counter() - start
                frac, scores = evaluate(svm.predict(X_te), y_te, T_te, ch_te)
                summary.append(dict(L=L, input=inp, model=kernel, seconds=seconds, **scores))
                results[f'{L}_{inp}_{kernel}_f'] = svm.decision_function(X_te)
                results[f'{L}_{inp}_{kernel}_frac'] = frac
                report(summary[-1])
                if (L, inp) == (32, 'spins') and kernel in ROT_KERNELS:
                    results[f'rot_{kernel}'] = rotation_test(svm, th_te, T_te)
                    results[f'rot_{kernel}_b'] = svm.intercept_

        obs_tr, obs_te = observables(th_tr), observables(th_te)
        for name in obs_tr:
            mean, std = obs_tr[name].mean(), obs_tr[name].std()
            svm = SVC(kernel='linear').fit((obs_tr[name][:, None] - mean) / std, y_tr)
            frac, scores = evaluate(svm.predict((obs_te[name][:, None] - mean) / std), y_te, T_te, ch_te)
            summary.append(dict(L=L, input=name, model='linear', **scores))
            results[f'{L}_{name}_linear_frac'] = frac
            report(summary[-1])

    np.savez_compressed(RESULTS / 'task2_results.npz', **results)
    with open(RESULTS / 'task2_summary.json', 'w') as file:
        json.dump(summary, file, indent=1)


def plot():
    """Draw the Task 2 figures from the saved results."""
    r = np.load(RESULTS / 'task2_results.npz')
    with open(RESULTS / 'task2_summary.json') as file:
        acc = {(s['L'], s['input'], s['model']): s['accuracy'] for s in json.load(file)}
    th_te, T_te, *_ = load(64, 'test')
    Ts = np.unique(T_te)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, inp, title in zip(axes, INPUTS, ['input: spins (cos θ, sin θ)', 'input: vortex configuration w']):
        for kernel in PARAMS[inp]:
            plot_fraction(ax, Ts, r[f'64_{inp}_{kernel}_frac'], label=f'{kernel} ({acc[64, inp, kernel]:.2f})')
        ax.axhline(0.5, color='gray', lw=1)
        ax.axvline(T_KT, color='black', ls='--')
        ax.set_xlabel('T')
        ax.set_ylabel('fraction classified "high T"')
        ax.set_title(title)
        ax.legend(loc='upper left', title='kernel (test accuracy)')
    fig.savefig(FIGS / 'task2_kernels_L64.png')

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    for ax, kernel in zip(axes, ROT_KERNELS):
        for T, f in zip(ROT_T, r[f'rot_{kernel}']):
            ax.plot(ROT_PHI, f, label=f'T = {T}')
        bottom, top = ax.get_ylim()
        top *= 1.4
        ax.axhspan(0, top, color='#D9662B', alpha=0.08)
        ax.text(0.1, 0.9 * top, 'classified "high T"', color='#D9662B', va='top')
        ax.set_ylim(bottom, top)
        ax.axhline(0, color='black', lw=1)
        ax.set_xticks([0, np.pi, 2*np.pi], ['0', 'π', '2π'])
        ax.set_xlabel('global rotation φ of the same configuration')
        ax.set_ylabel('SVM output f(θ + φ)')
        ax.set_title(f'{kernel} SVM on spins (L = 32)')
    b_line = axes[0].axhline(r['rot_linear_b'][0], color='black', ls='--', label='intercept b')
    axes[0].legend(handles=[b_line], loc='lower right')
    axes[1].set_ylim(bottom=1.6 * axes[1].get_ylim()[0])
    axes[1].legend(ncol=3, loc='lower center')
    for name, label in [('m', '|m|'), ('E', 'E / L²'), ('rho', 'vortex density'), ('spins', 'all spins')]:
        plot_fraction(axes[2], Ts, r[f'32_{name}_linear_frac'], label=f'{label} ({acc[32, name, "linear"]:.2f})')
    axes[2].axhline(0.5, color='gray', lw=1)
    axes[2].axvline(T_KT, color='black', ls='--')
    axes[2].set_xlabel('T')
    axes[2].set_ylabel('fraction classified "high T"')
    axes[2].set_title('linear SVM on one rotation-invariant number')
    axes[2].legend(loc='lower right', title='input (test accuracy)')
    fig.savefig(FIGS / 'task2_linear_fails.png')

    obs = observables(th_te)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    points = axes[0].scatter(obs['m'], r['64_spins_rbf_f'], c=T_te, cmap='coolwarm', s=6)
    axes[0].axhline(0, color='black', lw=1)
    axes[0].set_xlabel('magnetization |m|')
    axes[0].set_ylabel('SVM decision function')
    axes[0].set_title('RBF on spins: output vs |m|')
    fig.colorbar(points, ax=axes[0], label='T')
    plot_correlations(axes[1], r['64_spins_rbf_f'], obs, T_te, 'RBF on spins')
    plot_correlations(axes[2], r['64_w_rbf_f'], obs, T_te, 'RBF on vortex configuration w')
    axes[1].set_ylabel('rank correlation at fixed T')
    axes[2].legend(loc='lower right')
    fig.savefig(FIGS / 'task2_svm_learns_L64.png')


if __name__ == '__main__':
    plt.style.use(STYLE)
    if 'plot' not in sys.argv:
        fit()
    plot()
