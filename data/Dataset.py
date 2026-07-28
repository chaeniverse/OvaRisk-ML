"""Load the 30 train/test splits according to mode.

mode
----
'all'   : whole dataset. Drop only the FAMILY_HISTORY column and keep the rest.
'hr'    : high-risk group. Filter FAMILY_HISTORY == 1 + selected columns.
'nonhr' : non-high-risk group. Filter FAMILY_HISTORY == 0 + selected columns.

Returns
-------
X_train, X_test, y_train, y_test : each a {i: DataFrame} dict (i = 1..n).
    Access X_train[1], X_train[2] ... instead of the notebook's X_train_1, X_train_2 ...
"""

import pandas as pd

# per-mode FAMILY_HISTORY filter value + feature columns to use
_CONFIG = {
    'hr': dict(
        family_history=1,
        cols=['AGE', 'MP_OXC', 'FHXNG', 'BRCACC_1', 'BRCACC_2', 'BMIG'],
    ),
    'nonhr': dict(
        family_history=0,
        cols=['AGE', 'DMC', 'MP_OXC', 'PHX_CAC', 'DELI_OXC_2GROUP',
              'BRCACC_1', 'BRCACC_2', 'FHX_OXC'],
    ),
}


def load_dataset(mode='all', n=30, base='Data_Manuscript'):
    if mode not in ('all', 'hr', 'nonhr'):
        raise ValueError(f"mode must be 'all', 'hr' or 'nonhr', got {mode!r}")

    X_train, X_test, y_train, y_test = {}, {}, {}, {}

    for i in range(1, n + 1):
        Xtr = pd.read_csv(f'{base}/{mode}/X_train/X_train_{i}.csv')
        Xte = pd.read_csv(f'{base}/{mode}/X_test/X_test_{i}.csv')
        ytr = pd.read_csv(f'{base}/{mode}/y_train/y_train_{i}.csv')
        yte = pd.read_csv(f'{base}/{mode}/y_test/y_test_{i}.csv')

        # drop the first csv column (unnamed index)
        Xtr = Xtr.drop(Xtr.columns[0], axis=1)
        Xte = Xte.drop(Xte.columns[0], axis=1)
        ytr = ytr.drop(ytr.columns[0], axis=1)
        yte = yte.drop(yte.columns[0], axis=1)

        if mode == 'all':
            Xtr = Xtr.drop(['FAMILY_HISTORY'], axis=1)
            Xte = Xte.drop(['FAMILY_HISTORY'], axis=1)
        else:
            fam = _CONFIG[mode]['family_history']
            cols = _CONFIG[mode]['cols']

            Xtr = Xtr[Xtr['FAMILY_HISTORY'] == fam][cols]
            Xte = Xte[Xte['FAMILY_HISTORY'] == fam][cols]

            # select the same rows in y as X (by index after filtering)
            ytr = ytr.iloc[Xtr.index]
            yte = yte.iloc[Xte.index]

            for df in (Xtr, Xte, ytr, yte):
                df.reset_index(drop=True, inplace=True)

        X_train[i] = Xtr
        X_test[i] = Xte
        y_train[i] = ytr
        y_test[i] = yte

    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_dataset('all')
    print(f'loaded {len(X_train)} splits, X_train[1] shape = {X_train[1].shape}')
