"""Figure 4: OvaRisk-ML cumulative incidence (lifetime risk) curves + CanRisk band overlay.

Cleans up the cumulative-incidence-plot part of the original
"[25-09-12] lifetime risk and ci plot (with CanRisk).ipynb". The HR/non-HR
copy-pasted duplicates are unified into a group CONFIG + functions; the
computation logic is identical to the original.

Pipeline (per group):
  1) With the trained Catboost model, compute per-age (30-69) predicted probabilities
     for 3 risk-factor profiles
       - risky_yes  : all risk factors present (constant profile)
       - risky_no   : no risk factors present (constant profile)
       - risky_mean : mean prediction over all observations in the group
  2) prevalence adjustment: beta=(7332/2166)*prevalence, p' = beta*p/(beta*p - p + 1)
  3) cumulative incidence with female survival: IR=p'/3.5, lifetime = 1 - exp(-cumsum(IR*surv))
  4) overlay the min~max band across the 4 cases from the CanRisk result (mother age 63 xlsx)

Table-assembly-stage assumptions (intermediate artifacts exist):
  - group feature CSV (AGE + that group's feature columns; for risky_mean and AGE standardization)
  - trained Catboost pkl (output of train.py)
  - CanRisk result xlsx (output of canrisk_api.R; Case11~44 sheets)
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# female mortality probability for ages 30-69 (40 ages), original values as-is
WOMAN_MORTAL_PROB = np.array([
    0.00038, 0.00039, 0.0004, 0.00042, 0.00045, 0.00047, 0.00051, 0.00056,
    0.00061, 0.00067, 0.00073, 0.00078, 0.00082, 0.00087, 0.00093, 0.00101,
    0.0011, 0.00118, 0.00125, 0.00131, 0.00135, 0.00139, 0.00145, 0.00155,
    0.00168, 0.00183, 0.00196, 0.00205, 0.00212, 0.00224, 0.00244, 0.00268,
    0.00295, 0.00318, 0.00345, 0.00381, 0.00426, 0.00479, 0.00539, 0.00611])

AGES = list(range(30, 69 + 1))          # 40 ages
_COLORS = {'yes': '#ED0000FF', 'mean': '#42B540FF', 'none': '#00468BFF'}

# per group: feature list / risk-factor profiles / prevalence / CanRisk case ranges
_CONFIG = {
    'hr': {
        'features': ['AGE', 'MP_OXC', 'FHXNG', 'BRCACC_1', 'BRCACC_2', 'BMIG'],
        'risky_yes': {'MP_OXC': 0, 'FHXNG': 1, 'BRCACC_1': 1, 'BRCACC_2': 0, 'BMIG': 1},
        'risky_no':  {'MP_OXC': 0, 'FHXNG': 0, 'BRCACC_1': 0, 'BRCACC_2': 0, 'BMIG': 0},
        'prevalence': 0.02563333,
        'canrisk_all':  range(11, 15),   # Risk factor (All)
        'canrisk_none': range(21, 25),   # Risk factor (none)
    },
    'nonhr': {
        'features': ['AGE', 'DMC', 'MP_OXC', 'PHX_CAC', 'DELI_OXC_2GROUP',
                     'BRCACC_1', 'BRCACC_2', 'FHX_OXC'],
        'risky_yes': {'DMC': 1, 'MP_OXC': 1, 'PHX_CAC': 1, 'DELI_OXC_2GROUP': 0,
                      'BRCACC_1': 1, 'BRCACC_2': 0, 'FHX_OXC': 1},
        'risky_no':  {'DMC': 0, 'MP_OXC': 0, 'PHX_CAC': 0, 'DELI_OXC_2GROUP': 1,
                      'BRCACC_1': 0, 'BRCACC_2': 0, 'FHX_OXC': 0},
        'prevalence': 0.0009877776,
        'canrisk_all':  range(31, 35),
        'canrisk_none': range(41, 45),
    },
}


# ---------------------------------------------------------------------------
# prediction curves
# ---------------------------------------------------------------------------
def _predict_profile(model, features, profile, age_mean, age_std):
    """Per-age predicted probabilities for a single risk-factor profile (length 40)."""
    probs = []
    row = {c: profile.get(c, 0) for c in features}
    df = pd.DataFrame([row], columns=features)
    for age in AGES:
        df['AGE'] = (age - age_mean) / age_std
        probs.append(model.predict_proba(df)[:, 1][0])
    return probs


def _predict_mean(model, X_group, features, age_mean, age_std):
    """Mean prediction over all group observations (risky_mean): per-age mean probability (length 40)."""
    df = X_group[features].copy()
    probs = []
    for age in AGES:
        df['AGE'] = (age - age_mean) / age_std
        probs.append(model.predict_proba(df)[:, 1].mean())
    return probs


def predict_curves(model, X_group, group):
    """DataFrame (including Age) of the risky_yes / risky_no / risky_mean prediction curves."""
    cfg = _CONFIG[group]
    features = cfg['features']
    age_mean = np.mean(X_group['AGE'])
    age_std = np.std(X_group['AGE'])

    return pd.DataFrame({
        'Age': AGES,
        'risky_yes':  _predict_profile(model, features, cfg['risky_yes'], age_mean, age_std),
        'risky_no':   _predict_profile(model, features, cfg['risky_no'], age_mean, age_std),
        'risky_mean': _predict_mean(model, X_group, features, age_mean, age_std),
    })


# ---------------------------------------------------------------------------
# prevalence adjustment + cumulative incidence (lifetime)
# ---------------------------------------------------------------------------
def compute_lifetime(curves, prevalence):
    """Convert predicted probabilities to survival-adjusted cumulative incidence after prevalence adjustment."""
    beta = (7332 / 2166) * prevalence
    d = curves.copy()
    surv = 1 - WOMAN_MORTAL_PROB

    for key in ('risky_yes', 'risky_no', 'risky_mean'):
        p = d[key].to_numpy()
        p_cal = (beta * p) / (beta * p - p + 1)      # prevalence adjustment
        ir_surv = (p_cal / 3.5) * surv               # incidence rate * survival probability
        lifetime = 1 - np.exp(-np.cumsum(ir_surv))
        lifetime[0] = 0.0                            # start at 0 at age 30
        d[key.replace('risky', 'lifetime')] = lifetime
    return d


# ---------------------------------------------------------------------------
# CanRisk band
# ---------------------------------------------------------------------------
def canrisk_band(xlsx_path, cases):
    """Compute per-Age percent min~max band from the case sheets of the CanRisk result xlsx."""
    percents = None
    for k, i in enumerate(cases, start=1):
        case = pd.read_excel(xlsx_path, sheet_name=f'Case{i}').rename(
            columns={'dat.age': 'Age', 'dat..ovarian.cancer.risk..decimal': 'percent'})
        case = case[['Age', 'percent']]
        if percents is None:
            percents = case.rename(columns={'percent': f'percent_1'})
        else:
            percents[f'percent_{k}'] = case['percent'].values

    pcols = [c for c in percents.columns if c.startswith('percent_')]
    percents['percent_min'] = percents[pcols].min(axis=1)
    percents['percent_max'] = percents[pcols].max(axis=1)
    return percents


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
def plot_figure4(lifetime, band_all, band_none, out_path, title=None):
    """Plot the 3 cumulative-incidence curves + CanRisk band overlay and save tiff/pdf/png."""
    fig = plt.figure(figsize=(8, 6), facecolor='white')
    ax = fig.add_subplot()

    ax.plot(lifetime['Age'], lifetime['lifetime_yes'],  label='Risk factor (All)',  color=_COLORS['yes'])
    ax.plot(lifetime['Age'], lifetime['lifetime_mean'], label='Risk factor (mean)', color=_COLORS['mean'])
    ax.plot(lifetime['Age'], lifetime['lifetime_no'],   label='Risk factor (none)', color=_COLORS['none'])

    ax.axhspan(0.2, 0.6, facecolor="lightyellow", alpha=0.6)
    ax.axhspan(0.6, 1.0, facecolor="lightgray", alpha=0.6)

    if band_all is not None:
        ax.fill_between(band_all['Age'], band_all['percent_min'], band_all['percent_max'],
                        color=_COLORS['yes'], alpha=0.3, label='CanRisk (All)')
    if band_none is not None:
        ax.fill_between(band_none['Age'], band_none['percent_min'], band_none['percent_max'],
                        color=_COLORS['none'], alpha=0.3, label='CanRisk (none)')

    ax.set_xlim(30, 70)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Age (year)')
    ax.set_ylabel('Cumulative incidence (lifetime risk)')
    if title:
        ax.set_title(title)
    plt.legend(loc='best')
    plt.grid()

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    for ext in ('png', 'pdf', 'tiff'):
        plt.savefig(f'{out_path}.{ext}', format=ext, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run_group(group, group_csv, model_path, canrisk_xlsx=None,
              out_dir='results/figure4'):
    if group not in _CONFIG:
        raise ValueError(f"group must be 'hr' or 'nonhr', got {group!r}")

    X_group = pd.read_csv(group_csv)
    model = pd.read_pickle(model_path)

    curves = predict_curves(model, X_group, group)
    lifetime = compute_lifetime(curves, _CONFIG[group]['prevalence'])

    os.makedirs(out_dir, exist_ok=True)
    lifetime.round(6).to_csv(os.path.join(out_dir, f'lifetime_curve_{group}.csv'), index=False)

    band_all = band_none = None
    if canrisk_xlsx:
        band_all = canrisk_band(canrisk_xlsx, _CONFIG[group]['canrisk_all'])
        band_none = canrisk_band(canrisk_xlsx, _CONFIG[group]['canrisk_none'])

    out_path = os.path.join(out_dir, f'CumulativeIncidence_plot_{group}')
    plot_figure4(lifetime, band_all, band_none, out_path)
    print(f'saved: {out_path}.png/.pdf/.tiff  &  lifetime_curve_{group}.csv')
    return lifetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=['hr', 'nonhr'])
    parser.add_argument('--group-csv', required=True,
                        help="group feature CSV (AGE + that group's feature columns)")
    parser.add_argument('--model', required=True, help="path to the trained Catboost pkl")
    parser.add_argument('--canrisk-xlsx', default=None,
                        help="(optional) CanRisk result xlsx (Case11~44) -> band overlay")
    parser.add_argument('--out-dir', default='results/figure4')
    args = parser.parse_args()

    run_group(args.group, args.group_csv, args.model, args.canrisk_xlsx, args.out_dir)


if __name__ == '__main__':
    main()
