"""Abbildungen für die Präsentation (Task 4), englisch beschriftet, aus den gespeicherten Ergebnissen.

  python src/slide_figures.py  -> figures/slides/*.png
Braucht data/xy_L*_{train,test}.npz, results/task2_results.npz, results/task2_summary.json,
results/task3_results.npz, results/task3_summary.json.
"""
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from code3 import vorticity
from svm_task2 import load
from task2_analysis import observables, within_T_corr, T_KT
from paths import RESULTS, SLIDE_FIGS

OUT = SLIDE_FIGS
BG = '#FFFFFF'
INK = '#14213D'
SOFT = '#4A5568'
BLUE, ORANGE, TEAL, GRAY, LIGHT = '#2E6FAB', '#D9662B', '#2A9D8F', '#4A5568', '#A0AAB8'
LS = [16, 32, 64]
LCOL = {16: '#9DB9D8', 32: '#4F86BF', 64: '#14365E'}

plt.rcParams.update({
    'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15, 'legend.fontsize': 12,
    'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
    'axes.edgecolor': SOFT, 'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
})

def tkt_line(ax):
    ax.axvline(T_KT, color=INK, ls='--', lw=1)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f'{name}.png', dpi=150)
    plt.close(fig)
    print(f'figures/slides/{name}.png')

r2 = np.load(RESULTS / 'task2_results.npz')
r3 = np.load(RESULTS / 'task3_results.npz')
s2 = {(s['L'], s['input'], s['kernel']): s for s in json.load(open(RESULTS / 'task2_summary.json'))}
s3 = json.load(open(RESULTS / 'task3_summary.json'))
Ts = r2['Ts']

def nn_agg(L, inp, m, key):
    v = np.array([s[key] for s in s3 if (s['L'], s['input'], s['model']) == (L, inp, m)])
    return v.mean(), v.std()

# ---------------------------------------------------------------- 1) Snapshots
th, T, *_ = load(32, 'test')
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
for a, Tw in zip(ax, [0.6, 0.9, 1.29]):
    i = np.flatnonzero(np.isclose(T, Tw))[0]
    a.imshow(th[i] % (2*np.pi), cmap='twilight', vmin=0, vmax=2*np.pi, interpolation='nearest')
    w = np.rint(vorticity(th[i]) / (2*np.pi)).astype(int)
    for sign, col in [(+1, '#3BD16F'), (-1, '#F2C230')]:
        y, x = np.nonzero(w == sign)
        a.scatter(x + 0.5, y + 0.5, s=60, c=col, edgecolors=INK, linewidths=0.8)
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(f'T = {Tw:.2f}   ({(w == 1).sum()} vortices, {(w == -1).sum()} antivortices)', fontsize=14)
save(fig, 'snapshots')

# ---------------------------------------------------------------- 2) Task 1 observables aus den Datensätzen
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for L in LS:
    obs_T = {k: [] for k in ['E', 'm', 'rho']}
    per_chain = {k: {} for k in obs_T}
    for name in ['train', 'test']:
        th, T, y, ch, _, _ = load(L, name)
        o = observables(th)
        for k in obs_T:
            for c in np.unique(ch):
                sel = ch == c
                per_chain[k][(name, c)] = (T[sel][0], o[k][sel].mean())
    for a, k, lab in zip(ax, ['E', 'm', 'rho'], ['energy per spin  E / L²', 'magnetization  |m|', 'vortex density']):
        vals = np.array(list(per_chain[k].values()))
        mu = np.array([vals[vals[:, 0] == t, 1].mean() for t in Ts])
        err = np.array([vals[vals[:, 0] == t, 1].std(ddof=1) / np.sqrt((vals[:, 0] == t).sum()) for t in Ts])
        a.errorbar(Ts, mu, yerr=err, marker='o', ms=4, lw=1.5, capsize=2, color=LCOL[L], label=f'L = {L}')
        a.set_xlabel('T'); a.set_ylabel(lab)
for a in ax:
    tkt_line(a)
ax[1].legend()
save(fig, 'task1_observables')

# ---------------------------------------------------------------- 3) SVM-Kerne bei L = 64
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
for a, inp, title in zip(ax, ['spins', 'w'], ['input: spins (cos θ, sin θ)', 'input: vortex configuration w']):
    for k, col, lab in [('linear', LIGHT, 'linear'), ('poly2', BLUE, 'polynomial'), ('rbf', ORANGE, 'RBF')]:
        s = s2[(64, inp, k)]
        a.errorbar(Ts, r2[f'64_{inp}_{k}_frac'], yerr=r2[f'64_{inp}_{k}_dfrac'], marker='o', ms=4, lw=1.8,
                   capsize=2, color=col, label=f'{lab} ({s["acc_test"]:.2f})')
    a.axhline(0.5, color=LIGHT, lw=1); tkt_line(a)
    a.set_ylim(-0.03, 1.03); a.set_xlabel('T'); a.set_ylabel('fraction classified "high T"'); a.set_title(title)
    a.legend(loc='upper left', title='kernel (test accuracy)', title_fontsize=12)
save(fig, 'svm_kernels_L64')

# ---------------------------------------------------------------- 4) Warum linear scheitert
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
cols = ['#14365E', '#4F86BF', ORANGE, TEAL, '#9AA5B1']
for i, Tr in enumerate(r2['rot_T']):
    ax[0].plot(r2['rot_phi'], r2['rot_f'][i], lw=2, color=cols[i], label=f'T = {Tr:.1f}')
ax[0].axhline(r2['rot_b'][0], color=INK, ls='--', lw=1.2, label='intercept b')
ax[0].set_xlabel('global rotation φ of the same configuration'); ax[0].set_ylabel('linear SVM output f(θ + φ)')
ax[0].set_xticks([0, np.pi, 2*np.pi], ['0', 'π', '2π'])
ax[0].set_title('linear SVM on spins (L = 32): output is a cosine in φ'); ax[0].legend(ncol=2, fontsize=11)
for k, col, lab in [('m', BLUE, '|m|'), ('E', ORANGE, 'E / L²'), ('rho', TEAL, 'vortex density')]:
    s = s2[(32, f'inv_{k}', 'linear')]
    ax[1].plot(Ts, r2[f'32_inv_{k}_frac'], marker='o', ms=4, lw=1.8, color=col,
               label=f'{lab} ({s["acc_test"]:.2f})')
ax[1].plot(Ts, r2['32_spins_linear_frac'], marker='o', ms=4, lw=1.2, color=LIGHT,
           label=f'all spins ({s2[(32, "spins", "linear")]["acc_test"]:.2f})')
ax[1].axhline(0.5, color=LIGHT, lw=1); tkt_line(ax[1])
ax[1].set_xlabel('T'); ax[1].set_ylabel('fraction classified "high T"')
ax[1].set_title('linear SVM on ONE rotation-invariant number'); ax[1].legend(loc='lower right', fontsize=11, title='input (test accuracy)', title_fontsize=11)
save(fig, 'linear_fails')

# ---------------------------------------------------------------- 5) Was lernt die SVM / das Netz (Korrelation bei festem T, L = 64)
th64, T64, *_ = load(64, 'test')
o64 = observables(th64)

def corr_panel(a, f, title):
    for k, col, lab in [('m', BLUE, '|m|'), ('E', ORANGE, 'E'), ('rho', TEAL, 'vortex density')]:
        a.plot(Ts, within_T_corr(f, o64[k], T64, Ts), marker='o', ms=4, lw=1.8, color=col, label=lab)
    a.axhline(0, color=LIGHT, lw=1); tkt_line(a)
    a.set_ylim(-1.05, 1.05); a.set_xlabel('T'); a.set_title(title)

fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
f = r2['64_spins_rbf_f']
sc = ax[0].scatter(o64['m'], f, c=T64, cmap='coolwarm', s=6)
ax[0].axhline(0, color=INK, lw=0.8)
ax[0].set_xlabel('magnetization |m|'); ax[0].set_ylabel('SVM decision function'); ax[0].set_title('RBF on spins: output vs |m|')
plt.colorbar(sc, ax=ax[0], label='T')
corr_panel(ax[1], f, 'RBF on spins'); ax[1].set_ylabel('rank correlation at fixed T')
corr_panel(ax[2], r2['64_w_rbf_f'], 'RBF on vortex configuration w')
ax[2].legend(loc='lower right')
save(fig, 'svm_learns_L64')

fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
corr_panel(ax[0], r3['64_spins_fc_0_f'], 'fully connected, spins')
corr_panel(ax[1], r3['64_spins_cnn_0_f'], 'CNN, spins')
corr_panel(ax[2], r3['64_w_cnn_0_f'], 'CNN, vortex configuration w')
ax[0].set_ylabel('rank correlation at fixed T'); ax[1].legend(loc='lower right')
save(fig, 'nn_learns_L64')

# ---------------------------------------------------------------- 6) T_KT gegen L, alle Modelle
fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
series = [('SVM RBF', 'svm', 'rbf', GRAY), ('SVM poly', 'svm', 'poly2', LIGHT),
          ('FC net', 'nn', 'fc', BLUE), ('CNN', 'nn', 'cnn', ORANGE)]
for a, inp, title in zip(ax, ['spins', 'w'], ['input: spins', 'input: vortex configuration w']):
    for i, (lab, kind, k, col) in enumerate(series):
        if kind == 'svm':
            Tc = [s2[(L, inp, k)]['Tc'] for L in LS]; dT = [s2[(L, inp, k)]['dTc'] for L in LS]
        else:
            Tc = [nn_agg(L, inp, k, 'Tc')[0] for L in LS]; dT = [nn_agg(L, inp, k, 'Tc')[1] for L in LS]
        xs = np.array(LS) * (1 + 0.03*(i - 1.5))
        a.errorbar(xs, Tc, yerr=dT, marker='o', ms=7, lw=2, capsize=3, color=col, label=lab)
    a.axhline(T_KT, color=INK, ls='--', lw=1, label='T_KT = 0.893')
    a.set_xscale('log', base=2); a.set_xticks(LS, LS); a.set_xlabel('L')
    a.set_ylabel('estimated T_KT'); a.set_title(title); a.set_ylim(0.86, 1.15)
ax[0].legend(loc='upper right', ncol=2, fontsize=11)
save(fig, 'tkt_vs_L')
