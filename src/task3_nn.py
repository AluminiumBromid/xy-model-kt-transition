"""Task 3: neuronale Netze (PyTorch) auf denselben Daten wie die SVM.

  python src/task3_nn.py train [--L 16 32 64] [--seeds 3]  -> results/task3_results.npz, results/task3_summary.json
  python src/task3_nn.py plot                               -> figures/task3_*.png (Vergleich mit results/task2_results.npz)

Modelle: fc  = voll verbunden (Flatten -> 64 -> 1)
         cnn = 2 Faltungsschichten mit periodischem Rand, globales Mittel, kleiner Kopf
Inputs:  spins = (cos θ, sin θ) als 2 Kanäle, w = Vortex-Konfiguration als 1 Kanal
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import argparse
import json
import time
from code3 import vorticity
from svm_task2 import load, fit_Tc, bootstrap_Tc, crossings
from task2_analysis import observables, within_T_corr, T_KT
from paths import RESULTS, FIGS

LS = [16, 32, 64]
INPUTS = ['spins', 'w']
MODELS = ['fc', 'cnn']
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

def to_tensor(theta, inp):
    if inp == 'spins':
        x = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    else:
        x = np.rint(vorticity(theta) / (2*np.pi))[:, None]
    return torch.tensor(x, dtype=torch.float32)

class FC(nn.Module):
    def __init__(self, c, L, h=64, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(c*L*L, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

class CNN(nn.Module):
    # periodischer Rand + globales Mittel: translationsinvariant und für jedes L gleich viele Parameter
    def __init__(self, c, ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, ch, 3, padding=1, padding_mode='circular'), nn.ReLU(),
            nn.Conv2d(ch, 2*ch, 3, padding=1, padding_mode='circular'), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(2*ch, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def rotate(x, gen):
    # globale Spin-Drehung θ -> θ + φ pro Sample (exakte Symmetrie, Datenaugmentation)
    phi = torch.rand(x.shape[0], 1, 1, device=x.device, generator=gen) * 2*np.pi
    c, s = x[:, 0], x[:, 1]
    return torch.stack([c*torch.cos(phi) - s*torch.sin(phi), s*torch.cos(phi) + c*torch.sin(phi)], dim=1)

@torch.no_grad()
def logits(model, x, bs=1024):
    model.eval()
    return torch.cat([model(x[i:i+bs]) for i in range(0, len(x), bs)])

def train_one(model, x_tr, y_tr, x_va, y_va, inp, seed, max_epochs=150, patience=20, bs=128, lr=1e-3, wd=1e-4):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, wait, epoch = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=DEV, generator=gen)
        for i in range(0, len(perm), bs):
            idx = perm[i:i+bs]
            xb = x_tr[idx]
            if inp == 'spins':
                xb = rotate(xb, gen)
            opt.zero_grad()
            lossf(model(xb), y_tr[idx]).backward()
            opt.step()
        va = lossf(logits(model, x_va), y_va).item()
        if va < best - 1e-4:
            best, wait = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return epoch

def train(Ls, n_seeds, nboot=200):
    res, summary = {}, []
    rng = np.random.default_rng(0)
    for L in Ls:
        th_tr, T_tr, y_tr, ch_tr, Ts, _ = load(L, 'train')
        th_te, T_te, y_te, ch_te, _, _ = load(L, 'test')
        res[f'{L}_T'] = T_te
        res['Ts'] = Ts
        for inp in INPUTS:
            X_tr, X_te = to_tensor(th_tr, inp).to(DEV), to_tensor(th_te, inp).to(DEV)
            Y_tr = torch.tensor(y_tr, dtype=torch.float32, device=DEV)
            for mname in MODELS:
                for seed in range(n_seeds):
                    torch.manual_seed(seed)
                    # Validierung: 20 % der Ketten (nicht der Snapshots) -> keine Korrelation zwischen tr/va
                    chains = np.unique(ch_tr)
                    va_chains = np.random.default_rng(seed).choice(chains, len(chains)//5, replace=False)
                    va = torch.tensor(np.isin(ch_tr, va_chains), device=DEV)
                    c = X_tr.shape[1]
                    model = (FC(c, L) if mname == 'fc' else CNN(c)).to(DEV)
                    if DEV == 'cuda':
                        torch.cuda.synchronize()
                    t0 = time.time()
                    epochs = train_one(model, X_tr[~va], Y_tr[~va], X_tr[va], Y_tr[va], inp, seed)
                    if DEV == 'cuda':
                        torch.cuda.synchronize()
                    t_train = time.time() - t0
                    f = logits(model, X_te).cpu().numpy()
                    pred = (f > 0).astype(int)
                    frac = np.array([pred[T_te == T].mean() for T in Ts])
                    Tc, width = fit_Tc(Ts, frac)
                    dTc, dfrac = bootstrap_Tc(Ts, T_te, ch_te, pred, nboot, rng)
                    acc_tr = ((logits(model, X_tr).cpu().numpy() > 0) == y_tr).mean()
                    key = f'{L}_{inp}_{mname}_{seed}'
                    res[key + '_f'] = f
                    res[key + '_frac'] = frac
                    res[key + '_dfrac'] = dfrac
                    s = dict(L=L, input=inp, model=mname, seed=seed, acc_train=acc_tr, acc_test=(pred == y_te).mean(),
                             Tc=Tc, dTc=dTc, width=width, crossings=crossings(Ts, frac), t_train=t_train,
                             epochs=epochs, n_params=sum(p.numel() for p in model.parameters()))
                    summary.append(s)
                    print(f"L={L:2d} {inp:5s} {mname:3s} seed {seed}: acc {s['acc_test']:.3f} (train {acc_tr:.3f}) "
                          f"T_KT {Tc:.3f}±{dTc:.3f} | {epochs} Epochen, {t_train:.1f} s, {s['n_params']} Parameter",
                          flush=True)
    np.savez_compressed(RESULTS / 'task3_results.npz', **res)
    json.dump(summary, open(RESULTS / 'task3_summary.json', 'w'), indent=2, default=float)

# ------------------------------------------------------------------ plot
def plot():
    r = np.load(RESULTS / 'task3_results.npz')
    r2 = np.load(RESULTS / 'task2_results.npz')
    summ = json.load(open(RESULTS / 'task3_summary.json'))
    svm = {(s['L'], s['input'], s['kernel']): s for s in json.load(open(RESULTS / 'task2_summary.json'))}
    Ts = r['Ts']
    Ls = sorted({s['L'] for s in summ})
    n_seeds = max(s['seed'] for s in summ) + 1

    def agg(L, inp, m, key):
        v = np.array([s[key] for s in summ if (s['L'], s['input'], s['model']) == (L, inp, m)])
        return v.mean(), v.std()

    # Tabelle
    print(f'{"L":>3} {"Input":6} {"Modell":7} {"acc":>13} {"T_KT (Seeds)":>15} {"Zeit/s":>7} {"Epochen":>7} {"Param.":>8}')
    for L in Ls:
        for inp in INPUTS:
            for m in MODELS:
                a, da = agg(L, inp, m, 'acc_test'); T, dT = agg(L, inp, m, 'Tc')
                t, _ = agg(L, inp, m, 't_train'); e, _ = agg(L, inp, m, 'epochs')
                n = [s['n_params'] for s in summ if (s['L'], s['input'], s['model']) == (L, inp, m)][0]
                print(f'{L:3d} {inp:6} {m:7} {a:.3f}±{da:.3f}   {T:.3f}±{dT:.3f}   {t:7.1f} {e:7.0f} {n:8d}')
            for k in ['poly2', 'rbf']:
                s = svm[(L, inp, k)]
                print(f'{L:3d} {inp:6} {"SVM-"+k:7} {s["acc_test"]:.3f}          {s["Tc"]:.3f}±{s["dTc"]:.3f}   '
                      f'{s["t_fit"]:7.1f}')

    # 1) Anteil "hohe T" gegen T, NN vs. SVM
    fig, ax = plt.subplots(len(Ls), 2, figsize=(13, 4*len(Ls)), squeeze=False)
    for i, L in enumerate(Ls):
        for j, inp in enumerate(INPUTS):
            a = ax[i, j]
            for m, c in [('fc', 'C0'), ('cnn', 'C3')]:
                acc, _ = agg(L, inp, m, 'acc_test'); T, dT = agg(L, inp, m, 'Tc')
                a.errorbar(Ts, r[f'{L}_{inp}_{m}_0_frac'], yerr=r[f'{L}_{inp}_{m}_0_dfrac'], marker='o', ms=3,
                           capsize=2, color=c, label=f'{m.upper()}: acc {acc:.3f}, T_c {T:.3f}±{dT:.3f}')
            s = svm[(L, inp, 'rbf')]
            a.plot(Ts, r2[f'{L}_{inp}_rbf_frac'], color='gray', ls='--',
                   label=f'SVM rbf: acc {s["acc_test"]:.3f}, T_c {s["Tc"]:.3f}')
            a.axhline(0.5, color='gray', lw=0.8); a.axvline(T_KT, color='k', ls='--', lw=0.8)
            a.set_title(f'L = {L}, Input: {inp}'); a.set_xlabel('T'); a.set_ylabel('Anteil "hohe T"')
            a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / 'task3_frac_vs_T.png', dpi=120); plt.close(fig)

    # 2) Was lernt das Netz? Netzausgabe gegen m, E, Vortex-Dichte (Seed 0)
    for L in Ls:
        th_te, T_te, *_ = load(L, 'test')
        o = observables(th_te)
        fig, ax = plt.subplots(4, 4, figsize=(20, 17))
        for row, (inp, m) in enumerate([(i, m) for i in INPUTS for m in MODELS]):
            f = r[f'{L}_{inp}_{m}_0_f']
            for col, (name, lab) in enumerate([('m', '|m|'), ('E', 'E / L²'), ('rho', 'Vortex-Dichte')]):
                a = ax[row, col]
                sc = a.scatter(o[name], f, c=T_te, cmap='coolwarm', s=4)
                a.axhline(0, color='k', lw=0.6)
                a.set_xlabel(lab); a.set_ylabel('Netzausgabe (Logit)')
                a.set_title(f'{inp}, {m.upper()}: Spearman {spearmanr(f, o[name])[0]:+.2f}')
            plt.colorbar(sc, ax=ax[row, 2], label='T')
            a = ax[row, 3]
            for name, lab in [('m', '|m|'), ('E', 'E'), ('rho', 'Vortex-Dichte')]:
                a.plot(Ts, within_T_corr(f, o[name], T_te, Ts), marker='o', ms=3, label=lab)
            a.axhline(0, color='k', lw=0.6); a.axvline(T_KT, color='k', ls='--', lw=0.8)
            a.set_ylim(-1.05, 1.05); a.set_xlabel('T'); a.set_ylabel('Spearman bei festem T')
            a.set_title(f'{inp}, {m.upper()}: Korrelation bei festem T'); a.legend(fontsize=8)
        fig.suptitle(f'L = {L} (Seed 0)', fontsize=14)
        fig.tight_layout(); fig.savefig(FIGS / f'task3_decision_vs_obs_L{L}.png', dpi=110); plt.close(fig)

    # 3) Vergleich mit SVM: T_KT, Genauigkeit, Trainingsaufwand gegen L
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
    styles = {('spins', 'fc'): ('C0', 'o', '-'), ('spins', 'cnn'): ('C3', 'o', '-'),
              ('w', 'fc'): ('C0', 's', ':'), ('w', 'cnn'): ('C3', 's', ':')}
    for (inp, m), (c, mk, ls) in styles.items():
        T = np.array([agg(L, inp, m, 'Tc') for L in Ls])
        acc = [agg(L, inp, m, 'acc_test')[0] for L in Ls]
        t = [agg(L, inp, m, 't_train')[0] for L in Ls]
        ax[0].errorbar(Ls, T[:, 0], yerr=T[:, 1], color=c, marker=mk, ls=ls, capsize=3, label=f'{inp}, {m.upper()}')
        ax[1].plot(Ls, acc, color=c, marker=mk, ls=ls, label=f'{inp}, {m.upper()}')
        ax[2].plot(Ls, t, color=c, marker=mk, ls=ls, label=f'{inp}, {m.upper()} (GPU)')
    for inp, mk, ls in [('spins', 'o', '-'), ('w', 's', ':')]:
        T = [svm[(L, inp, 'rbf')]['Tc'] for L in Ls]
        dT = [svm[(L, inp, 'rbf')]['dTc'] for L in Ls]
        ax[0].errorbar(Ls, T, yerr=dT, color='gray', marker=mk, ls=ls, capsize=3, label=f'{inp}, SVM rbf')
        ax[1].plot(Ls, [svm[(L, inp, 'rbf')]['acc_test'] for L in Ls], color='gray', marker=mk, ls=ls,
                   label=f'{inp}, SVM rbf')
        ax[2].plot(Ls, [svm[(L, inp, 'rbf')]['t_fit'] for L in Ls], color='gray', marker=mk, ls=ls,
                   label=f'{inp}, SVM rbf (CPU, 1 Kern)')
    ax[0].axhline(T_KT, color='k', ls='--', lw=0.8, label='T_KT = 0.893')
    ax[0].set_ylabel('geschätztes T_KT (Mittel ± Std über Seeds)')
    ax[1].set_ylabel('Test-Genauigkeit')
    ax[2].set_ylabel('Trainingszeit / s'); ax[2].set_yscale('log')
    for a in ax:
        a.set_xscale('log', base=2); a.set_xticks(Ls, Ls); a.set_xlabel('L'); a.legend(fontsize=7)
    fig.suptitle(f'NN ({n_seeds} Seeds) vs. SVM', fontsize=13)
    fig.tight_layout(); fig.savefig(FIGS / 'task3_compare_svm.png', dpi=130); plt.close(fig)
    print('Abbildungen in figures/: task3_frac_vs_T.png, task3_decision_vs_obs_L*.png, task3_compare_svm.png')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['train', 'plot', 'all'])
    p.add_argument('--L', type=int, nargs='+', default=LS)
    p.add_argument('--seeds', type=int, default=3)
    a = p.parse_args()
    print('Gerät:', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '')
    if a.stage in ('train', 'all'):
        train(a.L, a.seeds)
    if a.stage in ('plot', 'all'):
        plot()
