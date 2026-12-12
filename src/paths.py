"""Ordner für Daten und Ergebnisse, relativ zum Repo (egal, aus welchem Ordner ein Skript gestartet wird)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'              # xy_L*_{train,test}.npz (python src/code3.py dataset)
RESULTS = ROOT / 'results'        # Parameter, Zusammenfassungen (.json), Rohergebnisse (.npz)
FIGS = ROOT / 'figures'           # Abbildungen der Analyse-Skripte
SLIDE_FIGS = FIGS / 'slides'      # Abbildungen für die Präsentation

for d in (DATA, RESULTS, FIGS, SLIDE_FIGS):
    d.mkdir(parents=True, exist_ok=True)
