"""Task 2: choose C and gamma of the SVMs by cross-validation at L = 32 (the result is in task2_svm.PARAMS).

  python src/task2_tune.py

The folds keep whole chains together (GroupKFold), because snapshots of the same chain are correlated.
GRID gives, for each kernel, the values of C and the values of gamma as a multiple of gamma='scale'.
"""
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import SVC

from analysis import INPUTS, load
from task2_svm import features

GRID = {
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
