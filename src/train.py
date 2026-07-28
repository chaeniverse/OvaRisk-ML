"""Hyperparameter tuning + refit/evaluation pipeline.

Uses REGISTRY (the model definitions) from model.py. The core logic is identical
to the original notebooks: 10-fold StratifiedKFold, per-fold AGE standardization,
loss = -mean(accuracy), tpe.suggest / max_evals=30, and standardizing test with
train statistics at refit time.

Differences from the original (behavior unchanged):
  - X_train_i / y_train_i, previously grabbed via globals()/exec, are passed as args.
    (Just pass the {i: DataFrame} dict returned by Dataset.load_dataset().)
  - The fmin objective's global dependency is injected via functools.partial.
  - AGE standardization copies the slice with .copy() (removes SettingWithCopyWarning,
    same result).
  - Hardcoded JSON output paths are unified into the out_dir argument.

Example
-------
    from Dataset import load_dataset
    from src.train import run_all

    X_train, X_test, y_train, y_test = load_dataset('hr')
    results = run_all('XGB', X_train, X_test, y_train, y_test,
                      out_dir='results/hr/hyperparameters/XGB')
"""

import os
import sys
import json
import pickle
import argparse
from functools import partial

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from hyperopt import fmin, tpe, Trials, STATUS_OK

# make sibling modules importable whether run as `python src/train.py` or imported.
# project root holds search_spaces.py; data/ holds Dataset.py; src/ holds model.py.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, _SRC, os.path.join(_ROOT, 'data')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from model import REGISTRY
except Exception:  # when imported as src.model
    from src.model import REGISTRY

try:  # default search spaces (search_spaces.py at project root)
    from search_spaces import SEARCH_SPACES
except Exception:  # otherwise pass search_space explicitly
    SEARCH_SPACES = {}


# ---------------------------------------------------------------------------
# common utilities
# ---------------------------------------------------------------------------
def _standardize_age(fit_df, *apply_dfs):
    """Standardize AGE of fit_df and apply_dfs using fit_df's mean/std (returns copies)."""
    mean = np.mean(fit_df['AGE'])
    std = np.std(fit_df['AGE'])
    out = []
    for df in (fit_df, *apply_dfs):
        df = df.copy()
        df['AGE'] = (df['AGE'] - mean) / std
        out.append(df)
    return out


def _objective(search_space, cv_estimator_fn, X_train, y_train):
    """Return the negative 10-fold CV mean accuracy as loss (for hyperopt fmin)."""
    y = np.ravel(y_train)
    skfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    accuracies = []
    for train_index, val_index in skfold.split(X_train, y):
        X_tr, X_val = X_train.iloc[train_index], X_train.iloc[val_index]
        y_tr, y_val = y[train_index], y[val_index]

        X_tr, X_val = _standardize_age(X_tr, X_val)

        model = cv_estimator_fn(search_space)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        accuracies.append(accuracy_score(y_val, y_pred))

    return {'loss': -np.mean(accuracies), 'status': STATUS_OK}


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def tune(name, X_train, y_train, search_space=None, max_evals=30):
    """Run hyperopt fmin on a single split and return the best (raw) hyperparameters."""
    if name not in REGISTRY:
        raise ValueError(f"name must be one of {list(REGISTRY)}, got {name!r}")
    if search_space is None:
        search_space = SEARCH_SPACES[name]

    cv_estimator_fn = REGISTRY[name][0]
    trials = Trials()
    best = fmin(
        fn=partial(_objective, cv_estimator_fn=cv_estimator_fn,
                   X_train=X_train, y_train=y_train),
        space=search_space,
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
    )
    return best


def fit_and_evaluate(name, best, X_train, y_train, X_test, y_test):
    """Refit on the full train set with best, then return test ROC-AUC / accuracy.

    Returns: dict(roc_auc, accuracy, model)
    """
    final_estimator_fn = REGISTRY[name][1]
    X_train_std, X_test_std = _standardize_age(X_train, X_test)

    model = final_estimator_fn(best)
    model.fit(X_train_std, np.ravel(y_train))

    y_pred = model.predict(X_test_std)
    y_pred_probs = model.predict_proba(X_test_std)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_probs)
    accuracy = accuracy_score(y_test, y_pred)
    return {'roc_auc': roc_auc, 'accuracy': accuracy, 'model': model}


def load_best(name, hp_dir, i):
    """Read the best-hyperparameter JSON ({name}_ho_{i}.json) from hp_dir as a dict."""
    with open(os.path.join(hp_dir, f'{name}_ho_{i}.json'), 'r') as f:
        return json.load(f)


def fit_and_save(name, best, X_train, y_train, model_path):
    """Refit on the full train set with best, pickle the fitted model to model_path, return it.

    Categorical values stored as indices in the JSON (LR solver, MLP activation) are
    decoded by REGISTRY's final estimator function automatically.
    """
    final_estimator_fn = REGISTRY[name][1]
    X_train_std, = _standardize_age(X_train)

    model = final_estimator_fn(best)
    model.fit(X_train_std, np.ravel(y_train))

    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    return model


def save_all(name, X_train, y_train, hp_dir, model_dir, n=30, verbose=True):
    """Read saved best JSONs, refit all 30 splits, and save each as a pkl.

    Parameters
    ----------
    name : 'LR' | 'RF' | 'XGB' | 'Catboost' | 'MLP'
    X_train, y_train : {i: DataFrame} dict (return value of Dataset.load_dataset)
    hp_dir   : folder of best-hyperparameter JSONs (same as run_all's out_dir)
    model_dir: folder to save fitted models (as fit_{name}_{i}.pkl)

    Returns
    -------
    {i: saved pkl path} dict
    """
    if name not in REGISTRY:
        raise ValueError(f"name must be one of {list(REGISTRY)}, got {name!r}")
    os.makedirs(model_dir, exist_ok=True)

    paths = {}
    for i in range(1, n + 1):
        if verbose:
            print(f'{i}th loop')
        best = load_best(name, hp_dir, i)
        model_path = os.path.join(model_dir, f'fit_{name}_{i}.pkl')
        fit_and_save(name, best, X_train[i], y_train[i], model_path)
        paths[i] = model_path
    return paths


def run_all(name, X_train, X_test, y_train, y_test,
            out_dir=None, search_space=None, max_evals=30, n=30, verbose=True,
            model_dir=None):
    """Over all 30 splits: tune -> save best -> refit/evaluate.

    Parameters
    ----------
    name : 'LR' | 'RF' | 'XGB' | 'Catboost' | 'MLP'
    X_train, X_test, y_train, y_test : {i: DataFrame} dict (return value of Dataset.load_dataset)
    out_dir : folder to save best-hyperparameter JSONs. If None, skip saving.
    search_space : if None, use configs.SEARCH_SPACES[name].

    Returns
    -------
    {i: {'best', 'roc_auc', 'accuracy'}} dict
    """
    if name not in REGISTRY:
        raise ValueError(f"name must be one of {list(REGISTRY)}, got {name!r}")
    save_postprocess_fn = REGISTRY[name][2]
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
    if model_dir is not None:
        os.makedirs(model_dir, exist_ok=True)

    results = {}
    for i in range(1, n + 1):
        if verbose:
            print(f'{i}th loop')

        best = tune(name, X_train[i], y_train[i],
                    search_space=search_space, max_evals=max_evals)

        if out_dir is not None:
            with open(os.path.join(out_dir, f'{name}_ho_{i}.json'), 'w') as f:
                json.dump(save_postprocess_fn(best), f)

        metrics = fit_and_evaluate(name, best,
                                   X_train[i], y_train[i],
                                   X_test[i], y_test[i])
        if verbose:
            print(f">>>> ROC_AUC score after hyperparameter tuning: {metrics['roc_auc']:.3f}")
            print(f">>>> accuracy after hyperparameter tuning: {metrics['accuracy']:.3f}")

        if model_dir is not None:
            model_path = os.path.join(model_dir, f'fit_{name}_{i}.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(metrics['model'], f)

        results[i] = {'best': best,
                      'roc_auc': metrics['roc_auc'],
                      'accuracy': metrics['accuracy']}
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Tune (Hyperopt TPE) + refit a model over 30 replications and save "
                    "best hyperparameters (JSON) and fitted models (pkl).")
    parser.add_argument('--model', required=True, choices=list(REGISTRY),
                        help="LR | RF | XGB | Catboost | MLP")
    parser.add_argument('--group', required=True, choices=['all', 'hr', 'nonhr'])
    parser.add_argument('--out-dir', default=None,
                        help="best-hyperparameter JSON folder "
                             "(default results/{group}/hyperparameters/{model})")
    parser.add_argument('--model-dir', default=None,
                        help="fitted-model pkl folder "
                             "(default results/{group}/model_pkl/{model})")
    parser.add_argument('--max-evals', type=int, default=30)
    parser.add_argument('--n', type=int, default=30, help="number of replications/splits")
    args = parser.parse_args()

    from Dataset import load_dataset  # data/ is on sys.path (see top of file)
    X_train, X_test, y_train, y_test = load_dataset(args.group, n=args.n)

    out_dir = args.out_dir or f'results/{args.group}/hyperparameters/{args.model}'
    model_dir = args.model_dir or f'results/{args.group}/model_pkl/{args.model}'

    run_all(args.model, X_train, X_test, y_train, y_test,
            out_dir=out_dir, model_dir=model_dir,
            max_evals=args.max_evals, n=args.n)
    print(f'done: hyperparameters -> {out_dir}, models -> {model_dir}')


if __name__ == '__main__':
    main()
