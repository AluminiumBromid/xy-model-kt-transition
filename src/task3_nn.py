"""Task 3: fully connected network (FC) and CNN in PyTorch, compared with the SVMs of Task 2.

  python src/task3_nn.py        -> results/task3_*, figures/task3_*.png
  python src/task3_nn.py plot   -> only draw the figures again
"""
import json
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

from analysis import INPUTS, LS, T_KT, encode, evaluate, load, observables, plot_correlations, report
from paths import FIGS, RESULTS, STYLE

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 20
BATCH_SIZE = 128


def fc_net(channels, L):
    """One hidden layer with 64 neurons; every site has its own weights."""
    return nn.Sequential(nn.Flatten(), nn.Linear(channels*L*L, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))


def cnn(channels):
    """Two 3 × 3 convolutions with periodic padding, as the lattice is periodic.

    The average over all sites makes the network independent of L.
    """
    conv = dict(kernel_size=3, padding=1, padding_mode='circular')
    return nn.Sequential(nn.Conv2d(channels, 16, **conv), nn.ReLU(), nn.Conv2d(16, 32, **conv), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))


def rotate_spins(x):
    """Turn all spins of each snapshot by the same random angle φ; this does not change the phase."""
    phi = 2*np.pi * torch.rand(len(x), 1, 1, device=x.device)
    cos, sin = x[:, 0], x[:, 1]
    return torch.stack([cos*torch.cos(phi) - sin*torch.sin(phi), sin*torch.cos(phi) + cos*torch.sin(phi)], dim=1)


def train(model, x, y, rotate):
    """Adam with binary cross-entropy for EPOCHS epochs; rotate the spins of each batch if rotate is True."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x), device=DEVICE).split(BATCH_SIZE):
            x_batch = rotate_spins(x[batch]) if rotate else x[batch]
            optimizer.zero_grad()
            loss_fn(model(x_batch).squeeze(1), y[batch]).backward()
            optimizer.step()


@torch.no_grad()
def output(model, x):
    """Model output (logit) for each snapshot; > 0 means "high T"."""
    model.eval()
    return torch.cat([model(batch) for batch in x.split(1024)]).squeeze(1).cpu().numpy()


def as_tensor(array):
    return torch.tensor(array, dtype=torch.float32, device=DEVICE)


def fit():
    """Train both networks on both inputs for each L (seed 0), evaluate them and save the results."""
    results, summary = {}, []
    for L in LS:
        th_tr, _, y_tr, _ = load(L, 'train')
        th_te, T_te, y_te, ch_te = load(L, 'test')
        for inp in INPUTS:
            x_tr, x_te = as_tensor(encode(th_tr, inp)), as_tensor(encode(th_te, inp))
            channels = x_tr.shape[1]
            for name in ['fc', 'cnn']:
                torch.manual_seed(0)
                model = (fc_net(channels, L) if name == 'fc' else cnn(channels)).to(DEVICE)
                start = time.perf_counter()
                train(model, x_tr, as_tensor(y_tr), rotate=inp == 'spins')
                f = output(model, x_te)
                seconds = time.perf_counter() - start
                frac, scores = evaluate(f > 0, y_te, T_te, ch_te)
                summary.append(dict(L=L, input=inp, model=name, seconds=seconds,
                                    parameters=sum(p.numel() for p in model.parameters()), **scores))
                results[f'{L}_{inp}_{name}_f'] = f
                results[f'{L}_{inp}_{name}_frac'] = frac
                report(summary[-1])

    np.savez_compressed(RESULTS / 'task3_results.npz', **results)
    with open(RESULTS / 'task3_summary.json', 'w') as file:
        json.dump(summary, file, indent=1)


def plot():
    """Draw the Task 3 figures from the saved results of Task 2 and 3."""
    r = np.load(RESULTS / 'task3_results.npz')
    th_te, T_te, *_ = load(64, 'test')
    obs = observables(th_te)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    plot_correlations(axes[0], r['64_spins_fc_f'], obs, T_te, 'fully connected, spins')
    plot_correlations(axes[1], r['64_spins_cnn_f'], obs, T_te, 'CNN, spins')
    plot_correlations(axes[2], r['64_w_cnn_f'], obs, T_te, 'CNN, vortex configuration w')
    axes[0].set_ylabel('rank correlation at fixed T')
    axes[1].legend(loc='lower right')
    fig.savefig(FIGS / 'task3_nn_learns_L64.png')

    summary = []
    for task in ['task2', 'task3']:
        with open(RESULTS / f'{task}_summary.json') as file:
            summary += json.load(file)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    models = [('rbf', 'SVM RBF'), ('poly', 'SVM poly'), ('fc', 'FC net'), ('cnn', 'CNN')]
    for ax, inp, title in zip(axes, INPUTS, ['input: spins', 'input: vortex configuration w']):
        for i, (model, label) in enumerate(models):
            rows = [s for L in LS for s in summary if (s['L'], s['input'], s['model']) == (L, inp, model)]
            shift = 1 + 0.03*(i - 1.5)
            ax.errorbar(np.array(LS) * shift, [s['TKT'] for s in rows], yerr=[s['dTKT'] for s in rows],
                        marker='o', ms=7, capsize=3, label=label)
        ax.axhline(T_KT, color='black', ls='--', label=f'T_KT = {T_KT}')
        ax.set_xscale('log', base=2)
        ax.set_xticks(LS, LS)
        ax.set_xlabel('L')
        ax.set_ylabel('estimated T_KT')
        ax.set_title(title)
    axes[0].legend(ncol=2)
    fig.savefig(FIGS / 'task3_tkt_vs_L.png')


if __name__ == '__main__':
    plt.style.use(STYLE)
    if 'plot' not in sys.argv:
        fit()
    plot()
