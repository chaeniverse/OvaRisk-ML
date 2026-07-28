"""Estimator definitions for the 5 models (LR, RF, XGB, Catboost, MLP).

Each model registers 3 functions in REGISTRY.
  - cv   : take a search_space and build a CV estimator (used during tuning)
  - final: take the best returned by fmin and build a refit estimator
  - save : post-process best before saving to JSON (hp.choice index -> int, etc.)

The train/tune/evaluate pipeline lives in train.py; this file only decides
"which model to build with which hyperparameters".
"""

import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Categoricals searched with hp.choice: fmin's best returns an index, not the value,
# so decode with the lists below at refit time.
_LR_SOLVERS = ['newton-cg', 'lbfgs', 'liblinear']
_MLP_ACTIVATIONS = ['logistic', 'tanh', 'relu']


# ---------------------------------------------------------------------------
# LR
# ---------------------------------------------------------------------------
def _lr_cv(s):
    return LogisticRegression(solver=s['solver'], max_iter=s['max_iter'],
                              random_state=42)


def _lr_final(best):
    return LogisticRegression(tol=1e-4,
                              solver=_LR_SOLVERS[int(best['solver'])],
                              max_iter=int(best['max_iter']),
                              random_state=42)


def _lr_save(best):
    best = dict(best)
    best['max_iter'] = int(best['max_iter'])
    best['solver'] = int(best['solver'])
    return best


# ---------------------------------------------------------------------------
# RF
# ---------------------------------------------------------------------------
def _rf_cv(s):
    return RandomForestClassifier(max_depth=int(s['max_depth']),
                                  min_samples_leaf=s['min_samples_leaf'],
                                  n_estimators=100, random_state=42)


def _rf_final(best):
    return RandomForestClassifier(max_depth=int(best['max_depth']),
                                  min_samples_leaf=best['min_samples_leaf'],
                                  n_estimators=100, random_state=42)


# ---------------------------------------------------------------------------
# XGB
# ---------------------------------------------------------------------------
def _xgb_cv(s):
    return xgb.XGBClassifier(max_depth=int(s['max_depth']),
                             learning_rate=s['learning_rate'],
                             n_estimators=100,
                             gamma=s['gamma'],
                             min_child_weight=s['min_child_weight'],
                             max_delta_step=s['max_delta_step'],
                             subsample=s['subsample'],
                             colsample_bytree=s['colsample_bytree'],
                             scale_pos_weight=s['scale_pos_weight'],
                             seed=42)


def _xgb_final(best):
    return xgb.XGBClassifier(max_depth=int(best['max_depth']),
                             learning_rate=best['learning_rate'],
                             n_estimators=100,
                             gamma=best['gamma'],
                             min_child_weight=best['min_child_weight'],
                             max_delta_step=best['max_delta_step'],
                             subsample=best['subsample'],
                             colsample_bytree=best['colsample_bytree'],
                             scale_pos_weight=best['scale_pos_weight'],
                             seed=42)


# ---------------------------------------------------------------------------
# Catboost
# ---------------------------------------------------------------------------
def _catboost_cv(s):
    return CatBoostClassifier(max_depth=int(s['max_depth']),
                              learning_rate=s['learning_rate'],
                              n_estimators=100,
                              min_child_samples=int(s['min_child_samples']),
                              subsample=s['subsample'],
                              colsample_bylevel=s['colsample_bylevel'],
                              scale_pos_weight=s['scale_pos_weight'],
                              random_seed=42, logging_level="Silent")


def _catboost_final(best):
    return CatBoostClassifier(max_depth=int(best['max_depth']),
                              learning_rate=best['learning_rate'],
                              n_estimators=100,
                              min_child_samples=int(best['min_child_samples']),
                              subsample=best['subsample'],
                              colsample_bylevel=best['colsample_bylevel'],
                              scale_pos_weight=best['scale_pos_weight'],
                              random_seed=42, logging_level="Silent")


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
def _mlp_cv(s):
    return MLPClassifier(hidden_layer_sizes=(128, 8),
                         alpha=s['alpha'], solver='adam',
                         activation=s['activation'],
                         max_iter=int(s['max_iter']),
                         tol=1e-4, random_state=42)


def _mlp_final(best):
    return MLPClassifier(hidden_layer_sizes=(128, 8),
                         alpha=best['alpha'], solver='adam',
                         activation=_MLP_ACTIVATIONS[int(best['activation'])],
                         max_iter=int(best['max_iter']),
                         tol=1e-4, random_state=42)


def _mlp_save(best):
    best = dict(best)
    best['activation'] = int(best['activation'])
    return best


# name -> (cv_estimator_fn, final_estimator_fn, save_postprocess_fn)
REGISTRY = {
    'LR':       (_lr_cv, _lr_final, _lr_save),
    'RF':       (_rf_cv, _rf_final, dict),
    'XGB':      (_xgb_cv, _xgb_final, dict),
    'Catboost': (_catboost_cv, _catboost_final, dict),
    'MLP':      (_mlp_cv, _mlp_final, _mlp_save),
}
