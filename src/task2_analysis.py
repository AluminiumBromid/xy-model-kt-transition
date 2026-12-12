"""Task 2: SVM-Analyse komplett.

Stufen (python src/task2_analysis.py <stage>):
  tune  - C, gamma, coef0 per GroupKFold-CV (Gruppen = Ketten) bei L = 32 -> results/task2_params.json
  fit   - alle Kerne × Inputs × L mit den getunten Parametern -> results/task2_results.npz, results/task2_summary.json
  plot  - Abbildungen (linear_fails, decision_vs_obs_*, TKT_vs_L)
  all   - alles nacheinander
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, GroupKFold
from scipy.stats import spearmanr
import argparse
import json
import time
from code3 import vorticity, energy
from svm_task2 import load, encode, fit_Tc, bootstrap_Tc, crossings, sigmoid
from paths import RESULTS, FIGS

LS = [16, 32, 64]
INPUTS = ['spins', 'w']
KERNELS = ['linear', 'poly2', 'rbf']
T_KT = 0.893
L_TUNE = 32

def gamma_scale(X):
    # wie sklearn gamma='scale'; Parameter werden als Vielfache davon gespeichert -> übertragbar auf andere L
    return 1.0 / (X.shape[1] * X.var())

def build(kernel, p, g):
    if kernel == 'linear':
        return SVC(kernel='linear', C=p.get('C', 1.0))
    if kernel == 'poly2':
        return SVC(kernel='poly', degree=2, C=p['C'], coef0=p['coef0'], gamma=p['gamma_fac']*g)
    return SVC(kernel='rbf', C=p['C'], gamma=p['gamma_fac']*g)

def observables(theta):
    z = np.exp(1j*theta)
    L = theta.shape[-1]
    w = np.rint(vorticity(theta) / (2*np.pi))
    return dict(m=np.abs(z.mean(axis=(-2, -1))), E=energy(z)/L**2, rho=np.mean(w != 0, axis=(-2, -1)))

# ------------------------------------------------------------------ tune
def tune():
    th, T, y, chain, Ts, _ = load(L_TUNE, 'train')
    params = {}
    for inp in INPUTS:
        X = encode(th, inp)
        g = gamma_scale(X)
        grids = {
            'poly2': (SVC(kernel='poly', degree=2),
                      {'C': [0.1, 1, 10, 100], 'coef0': [0, 1], 'gamma': [g*f for f in (0.1, 1, 10)]}),
            'rbf': (SVC(kernel='rbf'),
                    {'C': [0.1, 1, 10, 100], 'gamma': [g*f for f in (0.1, 0.3, 1, 3)]}),
        }
        params[inp] = {'linear': {'C': 1.0}}
        for k, (est, grid) in grids.items():
            t0 = time.time()
            gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=3), n_jobs=-1).fit(X, y, groups=chain)
            b = gs.best_params_
            p = {'C': b['C'], 'gamma_fac': float(b['gamma'] / g), 'cv_acc': float(gs.best_score_)}
            if k == 'poly2':
                p['coef0'] = b['coef0']
            # CV-Genauigkeit der sklearn-Defaults zum Vergleich
            res = gs.cv_results_
            for i, pr in enumerate(res['params']):
                if pr['C'] == 1 and np.isclose(pr['gamma'], g) and pr.get('coef0', 0) == 0:
                    p['cv_acc_default'] = res['mean_test_score'][i]
            params[inp][k] = p
            print(f'tune {inp:5s} {k:6s}: {p}  ({time.time()-t0:.0f} s)', flush=True)
    json.dump(params, open(RESULTS / 'task2_params.json', 'w'), indent=2, default=float)

# ------------------------------------------------------------------ fit
def fit(nboot=200, seed=0):
    params = json.load(open(RESULTS / 'task2_params.json'))
    rng = np.random.default_rng(seed)
    res, summary = {}, []
    for L in LS:
        th_tr, T_tr, y_tr, _, Ts, _ = load(L, 'train')
        th_te, T_te, y_te, ch_te, _, _ = load(L, 'test')
        res[f'{L}_T'] = T_te
        for inp in INPUTS:
            X_tr, X_te = encode(th_tr, inp), encode(th_te, inp)
            g = gamma_scale(X_tr)
            for k in KERNELS:
                t0 = time.time()
                clf = build(k, params[inp][k], g).fit(X_tr, y_tr)
                t_fit = time.time() - t0
                pred = clf.predict(X_te)
                frac = np.array([pred[T_te == T].mean() for T in Ts])
                Tc, width = fit_Tc(Ts, frac)
                dTc, dfrac = bootstrap_Tc(Ts, T_te, ch_te, pred, nboot, rng)
                key = f'{L}_{inp}_{k}'
                res[key + '_f'] = clf.decision_function(X_te)
                res[key + '_frac'] = frac
                res[key + '_dfrac'] = dfrac
                s = dict(L=L, input=inp, kernel=k, acc_train=clf.score(X_tr, y_tr), acc_test=(pred == y_te).mean(),
                         Tc=Tc, dTc=dTc, width=width, crossings=crossings(Ts, frac), t_fit=t_fit,
                         n_sv=int(clf.n_support_.sum()))
                summary.append(s)
                print(f"L={L:2d} {inp:5s} {k:6s} acc {s['acc_test']:.3f} (train {s['acc_train']:.3f}) "
                      f"T_KT {Tc:.3f}±{dTc:.3f} w {width:.3f} | fit {t_fit:.1f} s", flush=True)

                if L == L_TUNE and inp == 'spins' and k == 'linear':
                    # Rotationstest: f(θ + φ) für einige Test-Konfigurationen
                    phis = np.linspace(0, 2*np.pi, 73)
                    picks = [np.flatnonzero(T_te == Ts[np.argmin(np.abs(Ts - T))])[0] for T in (0.3, 0.6, 0.9, 1.2, 1.5)]
                    res['rot_phi'] = phis
                    res['rot_T'] = T_te[picks]
                    res['rot_f'] = np.array([clf.decision_function(encode(th_te[i] + phis[:, None, None], 'spins'))
                                             for i in picks])
                    res['rot_b'] = clf.intercept_

        # lineare SVM auf rotationsinvarianten Größen (je eine Größe als einziges Merkmal)
        o_tr, o_te = observables(th_tr), observables(th_te)
        for name in ['m', 'E', 'rho']:
            mu, sd = o_tr[name].mean(), o_tr[name].std()
            clf = SVC(kernel='linear').fit(((o_tr[name] - mu) / sd)[:, None], y_tr)
            pred = clf.predict(((o_te[name] - mu) / sd)[:, None])
            frac = np.array([pred[T_te == T].mean() for T in Ts])
            Tc, width = fit_Tc(Ts, frac)
            dTc, _ = bootstrap_Tc(Ts, T_te, ch_te, pred, nboot, rng)
            res[f'{L}_inv_{name}_frac'] = frac
            summary.append(dict(L=L, input=f'inv_{name}', kernel='linear', acc_test=(pred == y_te).mean(),
                                Tc=Tc, dTc=dTc, width=width))
            print(f'L={L:2d} linear auf {name:3s}: acc {(pred == y_te).mean():.3f} T_KT {Tc:.3f}±{dTc:.3f}', flush=True)
    res['Ts'] = Ts
    np.savez_compressed(RESULTS / 'task2_results.npz', **res)
    json.dump(summary, open(RESULTS / 'task2_summary.json', 'w'), indent=2, default=float)

# ------------------------------------------------------------------ plot
def within_T_corr(f, x, T, Ts):
    out = []
    for t in Ts:
        i = T == t
        out.append(spearmanr(f[i], x[i])[0] if np.std(f[i]) > 0 and np.std(x[i]) > 0 else np.nan)
    return np.array(out)

def plot():
    r = np.load(RESULTS / 'task2_results.npz')
    summary = json.load(open(RESULTS / 'task2_summary.json'))
    S = {(s['L'], s['input'], s['kernel']): s for s in summary}
    Ts = r['Ts']
    colors = {16: 'C0', 32: 'C1', 64: 'C2'}

    # 1) Warum linear scheitert
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for L in LS:
        for inp, ls in [('spins', '-'), ('w', ':')]:
            ax[0].plot(Ts, r[f'{L}_{inp}_linear_frac'], ls, marker='o', ms=3, color=colors[L],
                       label=f'L={L}, {inp} (acc {S[(L, inp, "linear")]["acc_test"]:.2f})')
    ax[0].set_title('Lineare SVM auf Spins / w')
    for i, T in enumerate(r['rot_T']):
        ax[1].plot(r['rot_phi'], r['rot_f'][i], label=f'T = {T:.2f}')
    ax[1].axhline(r['rot_b'][0], color='k', ls='--', lw=1, label='Achsenabschnitt b')
    ax[1].set_xlabel('globale Drehung φ'); ax[1].set_ylabel('f(θ + φ)')
    ax[1].set_title(f'Lineare SVM, L={L_TUNE}: f(θ+φ) = |A| cos(φ+α) + b')
    ax[1].legend(fontsize=7)
    L = L_TUNE
    for name, lab in [('m', '|m|'), ('E', 'E/L²'), ('rho', 'Vortex-Dichte')]:
        s = S[(L, f'inv_{name}', 'linear')]
        ax[2].plot(Ts, r[f'{L}_inv_{name}_frac'], marker='o', ms=3,
                   label=f'{lab}: acc {s["acc_test"]:.2f}, T_c {s["Tc"]:.3f}±{s["dTc"]:.3f}')
    ax[2].set_title(f'Lineare SVM auf einer invarianten Größe, L={L}')
    for a in (ax[0], ax[2]):
        a.axhline(0.5, color='gray', lw=0.8); a.axvline(T_KT, color='k', ls='--', lw=0.8)
        a.set_xlabel('T'); a.set_ylabel('Anteil "hohe T"'); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGS / 'task2_linear_fails.png', dpi=130); plt.close(fig)

    # 2) Entscheidungsfunktion gegen m, E, Vortex-Dichte
    for L in LS:
        th_te, T_te, *_ = load(L, 'test')
        o = observables(th_te)
        fig, ax = plt.subplots(4, 4, figsize=(20, 17))
        for row, (inp, k) in enumerate([('spins', 'poly2'), ('spins', 'rbf'), ('w', 'poly2'), ('w', 'rbf')]):
            f = r[f'{L}_{inp}_{k}_f']
            s = S[(L, inp, k)]
            for col, (name, lab) in enumerate([('m', '|m|'), ('E', 'E / L²'), ('rho', 'Vortex-Dichte')]):
                a = ax[row, col]
                sc = a.scatter(o[name], f, c=T_te, cmap='coolwarm', s=4)
                a.axhline(0, color='k', lw=0.6)
                a.set_xlabel(lab); a.set_ylabel('Entscheidungsfunktion f')
                a.set_title(f'{inp}, {k}: Spearman {spearmanr(f, o[name])[0]:+.2f}')
            plt.colorbar(sc, ax=ax[row, 2], label='T')
            a = ax[row, 3]
            for name, lab in [('m', '|m|'), ('E', 'E'), ('rho', 'Vortex-Dichte')]:
                a.plot(Ts, within_T_corr(f, o[name], T_te, Ts), marker='o', ms=3, label=lab)
            a.axhline(0, color='k', lw=0.6); a.axvline(T_KT, color='k', ls='--', lw=0.8)
            a.set_ylim(-1.05, 1.05); a.set_xlabel('T'); a.set_ylabel('Spearman bei festem T')
            a.set_title(f'{inp}, {k} (acc {s["acc_test"]:.2f}): Korrelation bei festem T')
            a.legend(fontsize=8)
        fig.suptitle(f'L = {L}', fontsize=14)
        fig.tight_layout(); fig.savefig(FIGS / f'task2_decision_vs_obs_L{L}.png', dpi=110); plt.close(fig)

    # 3) T_KT und Genauigkeit gegen L
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = 1 / np.log(np.array(LS))**2
    for inp, mk in [('spins', 'o'), ('w', 's')]:
        for k, c in [('poly2', 'C1'), ('rbf', 'C2')]:
            Tc = np.array([S[(L, inp, k)]['Tc'] for L in LS])
            dTc = np.array([S[(L, inp, k)]['dTc'] for L in LS])
            acc = [S[(L, inp, k)]['acc_test'] for L in LS]
            ax[0].errorbar(x, Tc, yerr=dTc, marker=mk, color=c, capsize=3, ls='none', label=f'{inp}, {k}')
            # KT-Skalierung T(L) = T_inf + a / (ln L)²
            cfit = np.polyfit(x, Tc, 1, w=1/np.maximum(dTc, 1e-3))
            xx = np.linspace(0, x.max()*1.05, 50)
            ax[0].plot(xx, np.polyval(cfit, xx), color=c, lw=0.8, ls='-' if inp == 'spins' else ':')
            print(f'{inp:5s} {k:6s}: T_KT(L→∞) ≈ {cfit[1]:.3f} (aus 3 Punkten, a/(ln L)²-Fit)')
            ax[1].plot(LS, acc, marker=mk, color=c, ls='-' if inp == 'spins' else ':', label=f'{inp}, {k}')
        ax[1].plot(LS, [S[(L, inp, 'linear')]['acc_test'] for L in LS], marker=mk, color='C0',
                   ls='-' if inp == 'spins' else ':', label=f'{inp}, linear')
    ax[0].axhline(T_KT, color='k', ls='--', lw=0.8, label='T_KT = 0.893')
    ax[0].set_xlabel('1 / (ln L)²'); ax[0].set_ylabel('geschätztes T_KT')
    for xi, L in zip(x, LS):
        ax[0].annotate(f'L={L}', (xi, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, -12),
                       textcoords='offset points', ha='center', fontsize=8)
    ax[0].annotate('L=∞', (0, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, -12),
                   textcoords='offset points', ha='center', fontsize=8)
    ax[0].set_title('T_KT gegen L, Linien: Fit T(L) = T_∞ + a/(ln L)²')
    ax[0].legend(fontsize=8)
    ax[1].axhline(0.5, color='gray', lw=0.8)
    ax[1].set_xscale('log', base=2); ax[1].set_xticks(LS, LS)
    ax[1].set_xlabel('L'); ax[1].set_ylabel('Test-Genauigkeit'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / 'task2_TKT_vs_L.png', dpi=130); plt.close(fig)
    print('Abbildungen in figures/: task2_linear_fails.png, task2_decision_vs_obs_L{16,32,64}.png, task2_TKT_vs_L.png')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['tune', 'fit', 'plot', 'all'])
    a = p.parse_args()
    if a.stage in ('tune', 'all'):
        tune()
    if a.stage in ('fit', 'all'):
        fit()
    if a.stage in ('plot', 'all'):
        plot()
