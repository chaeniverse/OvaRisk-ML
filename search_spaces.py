"""Per-model hyperopt hyperparameter search spaces.

Example
-------
    from configs.search_spaces import SEARCH_SPACES, get_search_space

    space = get_search_space('XGB')          # a single model
    for name, space in SEARCH_SPACES.items(): # iterate over all
        ...

Note
----
The values are live hyperopt (hp.*) / numpy objects, so they cannot be serialized
to JSON and are managed here as .py. To change a search space, edit only this file;
the model code references SEARCH_SPACES only.
"""

import numpy as np
from hyperopt import hp

SEARCH_SPACES = {
    'LR': {
        'solver': hp.choice('solver', ['newton-cg', 'lbfgs', 'liblinear']),
        'max_iter': hp.choice('max_iter', range(100, 1000)),
    },

    'RF': {
        'max_depth': hp.quniform('max_depth', 10, 1200, 10),
        'min_samples_leaf': hp.uniform('min_samples_leaf', 0, 0.5),
    },

    'XGB': {
        'max_depth': hp.quniform('max_depth', 1, 7, 1),
        'learning_rate': hp.quniform('learning_rate', 0.01, 0.1, 0.01),
        'gamma': hp.quniform('gamma', 0, 1, 0.1),
        'min_child_weight': hp.quniform('min_child_weight', 1, 4, 1),
        'max_delta_step': hp.quniform('max_delta_step', 5, 9, 1),
        'subsample': hp.quniform('subsample', 0.5, 1, 0.1),
        'colsample_bytree': hp.quniform('colsample_bytree', 0.5, 1, 0.1),
        'scale_pos_weight': hp.quniform('scale_pos_weight', 2, 6, 1),
    },

    'Catboost': {
        'max_depth': hp.quniform('max_depth', 1, 7, 1),
        'learning_rate': hp.quniform('learning_rate', 0.01, 0.1, 0.01),
        'min_child_samples': hp.quniform('min_child_samples', 10, 40, 10),
        'subsample': hp.quniform('subsample', 0.5, 1, 0.1),
        'colsample_bylevel': hp.quniform('colsample_bylevel', 0.4, 1, 0.1),
        'scale_pos_weight': hp.quniform('scale_pos_weight', 2, 6, 1),
    },

    'MLP': {
        'alpha': hp.lognormal('alpha', mu=np.log(1e-4), sigma=1),
        'max_iter': hp.quniform('max_iter', 400, 600, 10),
        'activation': hp.choice('activation', ['logistic', 'tanh', 'relu']),
    },
}


def get_search_space(model):
    """Return the search space for the given model name ('LR','RF','XGB','Catboost','MLP')."""
    if model not in SEARCH_SPACES:
        raise ValueError(
            f"model must be one of {list(SEARCH_SPACES)}, got {model!r}")
    return SEARCH_SPACES[model]
