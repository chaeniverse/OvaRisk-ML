"""Assemble the S8 Table (OvaRisk-ML vs CanRisk lifetime-risk validation).

Integrates, in Python, the comparison/statistics part of the original
"[25-09-29] Sensitivity analysis.ipynb" + the Coefficient of Variation computation
from "[25-09-23] Sensit of CanRisk.R".

Assumptions (table-assembly stage): the intermediate artifacts below already exist.
  - CanRisk result xlsx : each Case<number> sheet has (dat.age, dat..ovarian.cancer.risk..decimal)
                          (output of CanRisk_pipeline in canrisk_api.R)
  - OvaRisk-ML lifetime CSV : Case, age50_proba, age60_proba, age70_proba, age80_proba
  - (optional, for CoV) mother-age sensitivity result xlsx files
                          250923_CanRisk_results_MotherAgeIs{60..66}.xlsx

Outputs:
  - per-age (50/60/70/80) Bland-Altman (mean diff + 95% LoA), Pearson r (95% CI) + p
  - (optional) per-age Coefficient of Variation < 5% proportion
  - S8-formatted string CSV

The core statistical definitions are identical to the original. With a=OvaRisk-ML,
b=CanRisk, diff=a-b.
"""

import os
import re
import glob
import argparse

import numpy as np
import pandas as pd
from scipy import stats

AGE_COLS = ["age50_proba", "age60_proba", "age70_proba", "age80_proba"]
AGES = [50, 60, 70, 80]


# ---------------------------------------------------------------------------
# load intermediate artifacts
# ---------------------------------------------------------------------------
def extract_canrisk_lifetime(xlsx_path):
    """Extract per-Case age50/60/70/80 lifetime from the CanRisk result xlsx (Case<n> sheets)."""
    xf = pd.ExcelFile(xlsx_path)
    case_sheets = sorted(
        ((int(m.group(1)), s) for s in xf.sheet_names
         if (m := re.match(r"^Case(\d+)$", str(s).strip(), flags=re.I))),
        key=lambda x: x[0])
    target = {50: "age50_proba", 60: "age60_proba", 70: "age70_proba", 80: "age80_proba"}

    rows = []
    for case_num, sheet in case_sheets:
        try:
            df = xf.parse(sheet, usecols=["dat.age", "dat..ovarian.cancer.risk..decimal"])
            if df.empty:
                raise ValueError("empty sheet")
            df = df.rename(columns={"dat.age": "Age",
                                    "dat..ovarian.cancer.risk..decimal": "Pred"})
            df["Age"] = pd.to_numeric(df["Age"], errors="coerce").round(0).astype("Int64")
            df["Pred"] = pd.to_numeric(df["Pred"], errors="coerce")
            rec = {"Case": case_num}
            for a, col in target.items():
                s = df.loc[df["Age"] == a, "Pred"]
                rec[col] = float(s.iloc[0]) if not s.empty else np.nan
            rows.append(rec)
        except Exception:
            rows.append({"Case": case_num, **{c: np.nan for c in target.values()}})

    return pd.DataFrame(rows).set_index("Case").sort_index()


def merge_ova_can(ova_csv, canrisk_xlsx):
    """Merge the OvaRisk-ML lifetime CSV with the CanRisk results on Case."""
    ova = pd.read_csv(ova_csv)
    can = extract_canrisk_lifetime(canrisk_xlsx).reset_index()
    df = can.merge(ova, on="Case", suffixes=("_can", "_ova"))
    return df.dropna(subset=["age50_proba_can"])


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def bland_altman(a, b):
    """Bias and 95% Limits of Agreement (bias ± 1.96·SD) of diff = a - b."""
    diffs = a - b
    bias = np.mean(diffs)
    s = np.std(diffs, ddof=1)
    return bias, bias - 1.96 * s, bias + 1.96 * s


def per_age_stats(df):
    """DataFrame of per-age Bland-Altman (pp) + Pearson r (95% CI) + p."""
    rows = []
    for age, col in zip(AGES, AGE_COLS):
        X = df[f"{col}_ova"].astype(float).to_numpy()   # OvaRisk-ML
        y = df[f"{col}_can"].astype(float).to_numpy()   # CanRisk

        res = stats.pearsonr(X, y)
        ci = res.confidence_interval(confidence_level=0.95)
        bias, lo, hi = bland_altman(X, y)

        rows.append({
            "age": age,
            "n": len(X),
            "mean_diff_pp": bias * 100,       # percentage points
            "loa_lower_pp": lo * 100,
            "loa_upper_pp": hi * 100,
            "pearson_r": res.statistic,
            "r_lower": ci.low,
            "r_upper": ci.high,
            "p_value": res.pvalue,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Coefficient of Variation (mother-age sensitivity) - ported from Sensit of CanRisk.R
# ---------------------------------------------------------------------------
def compute_cov(sensitivity_dir, case_ids=None,
                file_glob="250923_CanRisk_results_MotherAgeIs*.xlsx", cv_threshold=5.0):
    """Gather CanRisk results per mother age (per file) and compute per-age CV(%).

    For each Case (sheet), collect per-age risk from every file (mother-age variant),
    compute the coefficient of variation CV=SD/mean*100 per age row, and return the
    proportion of ages with CV<threshold.

    Returns: {case_id: {'n_ages','n_below','pct_below','cv_by_age': DataFrame}}
    """
    files = sorted(glob.glob(os.path.join(sensitivity_dir, file_glob)))
    if not files:
        raise FileNotFoundError(f"no sensitivity result xlsx: {sensitivity_dir}/{file_glob}")

    # if case_ids is unspecified, auto-collect from the Case sheets of the first file
    if case_ids is None:
        xf0 = pd.ExcelFile(files[0])
        case_ids = sorted(int(m.group(1)) for s in xf0.sheet_names
                          if (m := re.match(r"^Case(\d+)$", str(s).strip(), flags=re.I)))

    result = {}
    for case_id in case_ids:
        merged = None
        idx = 0
        for path in files:
            xf = pd.ExcelFile(path)
            sheet = f"Case{case_id}"
            if sheet not in xf.sheet_names:
                continue
            case = xf.parse(sheet).rename(columns={
                "dat.age": "Age",
                "dat..ovarian.cancer.risk..decimal": "percent"})[["Age", "percent"]]
            idx += 1
            case = case.rename(columns={"percent": f"percent_{idx}"})
            merged = case if merged is None else merged.merge(case, on="Age", how="outer")

        if merged is None or idx == 0:
            continue
        merged = merged.sort_values("Age").reset_index(drop=True)

        risk_cols = [c for c in merged.columns if re.match(r"^percent_\d+$", c)]
        vals = merged[risk_cols].to_numpy(dtype=float)
        m = np.nanmean(vals, axis=1)
        s = np.nanstd(vals, axis=1, ddof=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            cv = np.where((m == 0) | np.isnan(m), np.nan, s / m * 100)

        cv_df = pd.DataFrame({"Age": merged["Age"], "CV_percent": cv})
        n_ages = int(np.sum(~np.isnan(cv)))
        n_below = int(np.nansum(cv < cv_threshold))
        pct = 100 * n_below / n_ages if n_ages else np.nan
        result[case_id] = {"n_ages": n_ages, "n_below": n_below,
                           "pct_below": pct, "cv_by_age": cv_df}
    return result


# ---------------------------------------------------------------------------
# S8 formatting
# ---------------------------------------------------------------------------
def _fmt_signed_pct(x, nd=1):
    return f"{x:+.{nd}f}%"


def _fmt_p(p):
    if pd.isna(p):
        return "NA"
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip('0')


def format_s8(stats_df, n_total=None, cov_summary=None):
    """Format the per_age_stats result into an S8 paper-style string DataFrame.

    Bland-Altman : '+1.3% (-10.7%, +13.3%)'
    Pearson      : '0.42 (0.40-0.45)'
    """
    out = pd.DataFrame({
        "N": n_total if n_total is not None else "",
        "Age": stats_df["age"],
        "Bland_Altman": [f"{_fmt_signed_pct(m)} ({_fmt_signed_pct(l)}, {_fmt_signed_pct(u)})"
                         for m, l, u in zip(stats_df["mean_diff_pp"],
                                            stats_df["loa_lower_pp"],
                                            stats_df["loa_upper_pp"])],
        "Pearson_r": [f"{r:.2f} ({lo:.2f}-{hi:.2f})"
                      for r, lo, hi in zip(stats_df["pearson_r"],
                                           stats_df["r_lower"], stats_df["r_upper"])],
        "P_value": [_fmt_p(p) for p in stats_df["p_value"]],
    })
    if cov_summary is not None:
        # group-wide CoV: put 'n_below (pct%)' only on the first age row (original table format)
        cov_text = f"{cov_summary['n_below']} ({cov_summary['pct_below']:.1f}%)"
        out.insert(2, "Coefficient_of_Variation", "")
        out.loc[out.index[0], "Coefficient_of_Variation"] = cov_text
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run_group(group, ova_csv, canrisk_xlsx, sensitivity_dir=None, out_dir="results/canrisk"):
    df = merge_ova_can(ova_csv, canrisk_xlsx)
    stats_df = per_age_stats(df)

    os.makedirs(out_dir, exist_ok=True)
    stats_df.round(4).to_csv(os.path.join(out_dir, f"s8_stats_{group}.csv"), index=False)

    cov_summary = None
    if sensitivity_dir:
        cov = compute_cov(sensitivity_dir)
        if cov:  # summarize per group by averaging per-case CV over the age axis
            n_below = int(np.mean([v["n_below"] for v in cov.values()]))
            n_ages = int(np.mean([v["n_ages"] for v in cov.values()]))
            pct = 100 * n_below / n_ages if n_ages else np.nan
            cov_summary = {"n_below": n_below, "n_ages": n_ages, "pct_below": pct}

    table = format_s8(stats_df, n_total=len(df), cov_summary=cov_summary)
    table.to_csv(os.path.join(out_dir, f"S8_table_{group}.csv"), index=False)
    print(f"=== S8 ({group}), N={len(df)} ===")
    print(table.to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=['hr', 'nonhr'])
    parser.add_argument('--ova-csv', required=True,
                        help="OvaRisk-ML lifetime CSV (Case, age50_proba..age80_proba)")
    parser.add_argument('--canrisk-xlsx', required=True,
                        help="CanRisk result xlsx (Case<n> sheets)")
    parser.add_argument('--sensitivity-dir', default=None,
                        help="(optional) folder of mother-age sensitivity result xlsx -> CoV computation")
    parser.add_argument('--out-dir', default='results/canrisk')
    args = parser.parse_args()

    run_group(args.group, args.ova_csv, args.canrisk_xlsx,
              args.sensitivity_dir, args.out_dir)


if __name__ == '__main__':
    main()
