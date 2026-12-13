"""Task 2: C und gamma der SVM per Kreuzvalidierung bei L = 32 wählen (Ergebnis steht in task2_svm.PARAMS).

  python src/task2_tune.py

Die Folds trennen ganze Ketten (GroupKFold), weil Snapshots derselben Kette korreliert sind.
"""
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import SVC

from analysis import INPUTS, load
from task2_svm import features

GRID = {   # Kern: (Werte für C, Werte für gamma als Vielfaches von gamma='scale')
    'poly': ([0.1, 1, 10, 100], [0.1, 1, 10]),
    'rbf': ([0.1, 1, 10, 100], [0.1, 0.3, 1, 3]),
}

theta, _, y, chain = load(32, 'train')
for inp in INPUTS:
    X = features(theta, inp)
    scale = 1 / (X.shape[1] * X.var())
    for kernel, (Cs, gammas) in GRID.items():
        grid = {'C': Cs, 'gamma': [g * scale for g in gammas]}
        search = GridSearchCV(SVC(kernel=kernel, degree=2), grid, cv=GroupKFold(n_splits=3), n_jobs=-1)
        search.fit(X, y, groups=chain)
        best = search.best_params_
        print(f"{inp} {kernel}: C = {best['C']}, gamma = {best['gamma'] / scale:.1f} × scale, "
              f'CV accuracy {search.best_score_:.3f}', flush=True)
