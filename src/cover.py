"""Task 4: Titelbild der Präsentation, eine L = 64 Konfiguration bei T = 1.02, auf 16:9 zugeschnitten.

  python src/cover.py   -> figures/cover.png
"""
import numpy as np
import matplotlib.pyplot as plt

from analysis import load
from code3 import vorticity
from paths import FIGS

theta, T, *_ = load(64, 'test')
i = np.flatnonzero(np.isclose(T, 1.02))[0]
theta = theta[i]
w = np.rint(vorticity(theta) / (2*np.pi))

fig = plt.figure(figsize=(19.2, 10.8))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(theta[:36] % (2*np.pi), cmap='twilight', vmin=0, vmax=2*np.pi, interpolation='nearest', aspect='auto',
          extent=(0, 64, 36, 0))
for sign, color in [(+1, '#3BD16F'), (-1, '#F2C230')]:
    y, x = np.nonzero(w[:36] == sign)
    ax.scatter(x + 1, y + 1, s=160, c=color, edgecolors='#14213D', linewidths=1.2)
ax.set_xlim(0, 64)
ax.set_ylim(36, 0)
ax.axis('off')
fig.savefig(FIGS / 'cover.png', dpi=100)
