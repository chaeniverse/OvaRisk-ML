"""Load saved pkl models, evaluate the 5 models, and save CSV / ROC figures.

Consolidates the "model performance comparison" + "ROC curve" parts of the
original notebooks. Differences from the original (behavior unchanged):
  - X_train_i / fit_LR_i, previously grabbed via globals()/exec, are handled as dicts.
    (Uses the dict returned by Dataset.load_dataset() + fit_{name}_{i}.pkl saved by train.py.)
  - The 30-line metric loop repeated per model is unified into a single compute_metrics().
  - Hardcoded paths removed -> pkl_root / out_dir arguments.
  - Per-split raw metrics are saved as {name}_metrics.csv, and per-model mean±CI
    summaries as summary_metrics.csv in the results folder.

The core metric definitions (sensitivity/specificity/Youden/f1/gmean/Brier/calibration
slope) and AGE standardization (train statistics applied to test) are identical to
the original.

Example
-------
    python scripts/evaluate_models.py --group hr
    python scripts/evaluate_models.py --group all --pkl-root results/all/model_pkl
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # save to files only, no window
import matplotlib.pyplot as plt
import scipy.stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                             confusion_matrix, f1_score, brier_score_loss,
                             roc_curve, auc)
from imblearn.metrics import geometric_mean_score

# add project root and data/ to path so Dataset (moved into data/) can be imported
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, 'data')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from Dataset import load_dataset  # noqa: E402

MODELS = ['LR', 'RF', 'XGB', 'Catboost', 'MLP']

# metric names (= CSV columns) order. Same as the original print order.
METRIC_COLUMNS = ['Accuracy', 'Specificity', 'AUROC', 'AP',
                  'Sensitivity', 'f1', 'gmean', 'Brier', 'CalibSlope', 'Youden']

# ROC legend display names (XGB -> GBM, as in the original)
_DISPLAY_NAME = {'LR': 'LR', 'RF': 'RF', 'XGB': 'GBM',
                 'Catboost': 'Catboost', 'MLP': 'MLP'}


# ---------------------------------------------------------------------------
# statistics utilities
# ---------------------------------------------------------------------------
def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n - 1)
    return m, h


def calibration_slope(y_true, y_prob):
    lp = np.log(y_prob / (1 - y_prob)).reshape(-1, 1)
    cal = LogisticRegression(penalty=None, random_state=42)
    cal.fit(lp, np.asarray(y_true).ravel())
    return cal.coef_[0][0]


def _standardize_age(X_train, X_test):
    """Standardize AGE of train/test using train statistics (returns copies)."""
    mean = np.mean(X_train['AGE'])
    std = np.std(X_train['AGE'])
    Xtr, Xte = X_train.copy(), X_test.copy()
    Xtr['AGE'] = (Xtr['AGE'] - mean) / std
    Xte['AGE'] = (Xte['AGE'] - mean) / std
    return Xtr, Xte


# ---------------------------------------------------------------------------
# model loading / metric computation
# ---------------------------------------------------------------------------
def load_models(name, pkl_root, n=30):
    """Read pkl_root/{name}/fit_{name}_{i}.pkl and return a {i: model} dict."""
    models = {}
    for i in range(1, n + 1):
        path = os.path.join(pkl_root, name, f'fit_{name}_{i}.pkl')
        models[i] = pd.read_pickle(path)
    return models


def compute_metrics(name, models, X_train, X_test, y_test, n=30):
    """Return a DataFrame of performance metrics for each of the 30 splits (index=split 1..n)."""
    rows = []
    for i in range(1, n + 1):
        _, X_test_std = _standardize_age(X_train[i], X_test[i])
        y_true = np.ravel(y_test[i])

        model = models[i]
        y_pred_probs = model.predict_proba(X_test_std)[:, 1]
        y_pred = model.predict(X_test_std)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)

        rows.append({
            'Accuracy':    accuracy_score(y_true, y_pred),
            'Specificity': specificity,
            'AUROC':       roc_auc_score(y_true, y_pred_probs),
            'AP':          average_precision_score(y_true, y_pred_probs),
            'Sensitivity': sensitivity,
            'f1':          f1_score(y_true, y_pred, average='binary'),
            'gmean':       geometric_mean_score(y_true, y_pred),
            'Brier':       brier_score_loss(y_true, y_pred_probs),
            'CalibSlope':  calibration_slope(y_true, y_pred_probs),
            'Youden':      sensitivity + specificity - 1,
        })

    df = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    df.index = range(1, n + 1)
    df.index.name = 'split'
    return df


def summarize(metrics_df):
    """Return a dict summarizing mean±CI per metric (mean, ci half-width, 'm ± h' string)."""
    summary = {}
    for col in METRIC_COLUMNS:
        m, h = np.round(mean_confidence_interval(metrics_df[col].values), 3)
        summary[col] = {'mean': m, 'ci': h, 'text': f'{m} ± {h}'}
    return summary


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------
def mean_roc(name, models, X_train, X_test, y_test, n=30):
    """Interpolate per-split ROC curves and return the averaged (mean_fpr, mean_tpr, mean_auc, std_auc)."""
    tprs, aucs = [], []
    mean_fpr = np.linspace(0, 1, 100)
    for i in range(1, n + 1):
        _, X_test_std = _standardize_age(X_train[i], X_test[i])
        y_true = np.ravel(y_test[i])
        y_prob = models[i].predict_proba(X_test_std)[:, 1]

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    return mean_fpr, mean_tpr, auc(mean_fpr, mean_tpr), np.std(aucs)


def plot_roc_curves(roc_by_model, fig_path):
    """Plot each model's mean ROC on a single figure and save (.png / .pdf)."""
    plt.figure(figsize=(6, 6))
    for name, r in roc_by_model.items():
        plt.plot(r['mean_fpr'], r['mean_tpr'],
                 label='%s (AUC = %0.3f)' % (_DISPLAY_NAME.get(name, name), r['mean_auc']))
    plt.plot([0, 1], [0, 1], color='black', linestyle='--')
    plt.title('ROC curves')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')

    os.makedirs(os.path.dirname(fig_path) or '.', exist_ok=True)
    plt.savefig(fig_path + '.png', dpi=300, bbox_inches='tight')
    plt.savefig(fig_path + '.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(fig_path + '.tiff', format='tiff', dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', default='hr', choices=['all', 'hr', 'nonhr'],
                        help="data group (argument to Dataset.load_dataset)")
    parser.add_argument('--model', default=None, choices=MODELS,
                        help="evaluate a single model (shortcut for --models)")
    parser.add_argument('--models', nargs='+', default=MODELS,
                        help="list of models to evaluate (used when --model is omitted)")
    parser.add_argument('--pkl-root', default=None,
                        help="pkl root folder. Default results/{group}/model_pkl")
    parser.add_argument('--save_dir', '--out-dir', dest='save_dir', default=None,
                        help="output folder for results. Default results/{group}")
    parser.add_argument('--n', type=int, default=30, help="number of splits")
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    pkl_root = args.pkl_root or f'results/{args.group}/model_pkl'
    out_dir = args.save_dir or f'results/{args.group}'
    metrics_dir = os.path.join(out_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = load_dataset(args.group, n=args.n)

    summary_rows = {}
    roc_by_model = {}

    for name in models:
        print(f'=== {name} ===')
        models = load_models(name, pkl_root, n=args.n)

        # (1) per-split raw metric CSV
        metrics_df = compute_metrics(name, models, X_train, X_test, y_test, n=args.n)
        metrics_df.round(4).to_csv(os.path.join(metrics_dir, f'{name}_metrics.csv'))

        # (2) mean±CI summary
        summary = summarize(metrics_df)
        summary_rows[name] = {col: summary[col]['text'] for col in METRIC_COLUMNS}
        for col in METRIC_COLUMNS:
            print(f"{col:12s}: {summary[col]['text']}")

        # (3) ROC average
        mean_fpr, mean_tpr, mean_auc, std_auc = mean_roc(
            name, models, X_train, X_test, y_test, n=args.n)
        roc_by_model[name] = {'mean_fpr': mean_fpr, 'mean_tpr': mean_tpr,
                              'mean_auc': mean_auc, 'std_auc': std_auc}

    # per-model mean±CI summary CSV (rows=model, columns=metric)
    summary_df = pd.DataFrame.from_dict(summary_rows, orient='index',
                                        columns=METRIC_COLUMNS)
    summary_df.index.name = 'model'
    summary_df.to_csv(os.path.join(out_dir, 'summary_metrics.csv'))
    print(f'\nsaved: {os.path.join(out_dir, "summary_metrics.csv")}')

    # ROC mean-curve data CSV + figure
    roc_df = pd.DataFrame({'mean_fpr': next(iter(roc_by_model.values()))['mean_fpr']})
    for name, r in roc_by_model.items():
        roc_df[f'{name}_tpr'] = r['mean_tpr']
    roc_df.to_csv(os.path.join(out_dir, 'roc_curve_data.csv'), index=False)

    auc_df = pd.DataFrame(
        {name: {'mean_auc': round(r['mean_auc'], 4), 'std_auc': round(r['std_auc'], 4)}
         for name, r in roc_by_model.items()}).T
    auc_df.index.name = 'model'
    auc_df.to_csv(os.path.join(out_dir, 'roc_auc_summary.csv'))

    plot_roc_curves(roc_by_model, os.path.join(out_dir, 'figure', 'roc_curves'))
    print(f'saved: {os.path.join(out_dir, "figure", "roc_curves.png/.pdf/.tiff")}')


if __name__ == '__main__':
    main()
