"""Ordner für Daten und Ergebnisse, relativ zum Repo (egal, aus welchem Ordner ein Skript gestartet wird)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
STYLE = Path(__file__).parent / 'figures.mplstyle'

for d in (DATA, RESULTS, FIGS):
    d.mkdir(exist_ok=True)
