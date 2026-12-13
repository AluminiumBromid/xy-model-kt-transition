"""Folders for data and results, relative to the repository (so a script can start from any folder)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
STYLE = Path(__file__).parent / 'figures.mplstyle'

for d in (DATA, RESULTS, FIGS):
    d.mkdir(exist_ok=True)
