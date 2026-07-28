import numpy as np
import pandas as pd

# feature columns + family-history filter value per risk group
_CONFIG = {
    'hr':    dict(cols=['AGE', 'MP_OXC', 'FHXNG', 'BRCACC_0', 'BRCACC_1', 'BMIG'],
                  family_history=1),
    'nonhr': dict(cols=['AGE', 'DMC', 'MP_OXC', 'PHX_CAC', 'DELI_OXC_2GROUP',
                        'BRCACC_0', 'BRCACC_1', 'FHX_OXC'],
                  family_history=0),
}


def _recode_brcacc(df):
    df['BRCACC'] = np.where((df['BRCACC_1'] == 1) & (df['BRCACC_2'] == 0), 1,
                    np.where((df['BRCACC_1'] == 0) & (df['BRCACC_2'] == 1), 2, 0))
    df.drop(columns=['BRCACC_1', 'BRCACC_2'], inplace=True)
    df['BRCACC'] = pd.Categorical(df['BRCACC'], categories=[2, 0, 1])
    return pd.get_dummies(df, columns=['BRCACC'], drop_first=True, dtype='int')


def load_iteration(i, group):
    if group not in _CONFIG:
        raise ValueError(f"group must be 'hr' or 'nonhr', got {group!r}")
    cols = _CONFIG[group]['cols']
    fam = _CONFIG[group]['family_history']

    base = f'Data_Manuscript/{group}'
    X_train = pd.read_csv(f'{base}/X_train/X_train_{i}.csv')
    X_test  = pd.read_csv(f'{base}/X_test/X_test_{i}.csv')
    y_train = pd.read_csv(f'{base}/y_train/y_train_{i}.csv')
    y_test  = pd.read_csv(f'{base}/y_test/y_test_{i}.csv')
    for df in (X_train, X_test, y_train, y_test):
        df.drop(df.columns[0], axis=1, inplace=True)

    X_train = _recode_brcacc(X_train)
    X_test = _recode_brcacc(X_test)

    X_train = X_train[X_train['FAMILY_HISTORY'] == fam][cols]
    X_test = X_test[X_test['FAMILY_HISTORY'] == fam][cols]
    y_train = y_train.iloc[X_train.index]
    y_test = y_test.iloc[X_test.index]

    # AGE standardization (train mean/std applied to both train and test)
    age_mean = np.mean(X_train['AGE'])
    age_std = np.std(X_train['AGE'])
    X_train['AGE'] = (X_train['AGE'] - age_mean) / age_std
    X_test['AGE'] = (X_test['AGE'] - age_mean) / age_std

    for df in (X_train, X_test, y_train, y_test):
        df.reset_index(drop=True, inplace=True)
    return X_train, X_test, y_train, y_test
