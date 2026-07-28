"""Generate the S9 Table (pedigree example for CanRisk) + write the CanRisk input xlsx.

Cleans up the pedigree-generation part of the original
"[25-09-29] Sensitivity analysis (with CanRisk).ipynb". Takes a preprocessed group
DataFrame (CanRisk_DB) and builds
  - Sheet1: individual variables  -> S9 Table (A)
  - Sheet2: pedigree              -> S9 Table (B)
then saves them as the xlsx (Sheet1/Sheet2) that canrisk_api.R reads.

Columns required in the input (CanRisk_DB):
  NO_C, MA_AGE, DELI_OXC_2GROUP, HORMONE_OX, BMI, HT, DEATHC,
  BRCA1GGC, BRCA2GGC, FAMILY_HISTORY
(output of the original notebook's preprocessing. This module only handles the
subsequent 'pedigree assembly' stage.)

Differences from the original (behavior unchanged): hardcoded paths/os.chdir removed
-> arguments; per-group copy-pasted code unified into functions. The computation logic
(oc_use pattern, BRCA transform, 3-generation stacking, etc.) is identical.
"""

import os
import argparse

import numpy as np
import pandas as pd

# final column order of the CanRisk pedigree table
_PED_COLUMNS = ['CaseID', 'FamID', 'Name', 'Target', 'IndivID', 'FathID', 'MothID',
                'Sex', 'MZtwin', 'Dead', 'Age', 'Yob', 'BC1', 'BC2', 'OC', 'PRO',
                'PAN', 'Ashkn', 'BRCA1', 'BRCA2', 'PALB2', 'ATM', 'CHEK2', 'BARD1',
                'RAD51D', 'RAD51C', 'BRIP1', 'ER:PR:HER2:CK14:CK56']

# oc_use (oral contraception) simulation pattern (differs per group, as in the original)
_OC_PATTERN = {
    'hr':    np.array(["N", "Y", "N", "Y", "N", "N", "N", "N"]),
    'nonhr': np.array(["N", "N", "Y", "Y", "N", "N", "Y", "Y"]),
}

# special NO_C list used to decide the BRCA test type (S/T prefix) (original special_ids)
_SPECIAL_IDS = {
    "1233", "1131", "19", "25", "51", "65", "223", "118", "148", "1221", "259",
    "311", "353", "419", "426", "528", "571", "577", "578", "582", "732", "1026",
    "1132", "1127", "1133", "1137", "1141", "1144", "1257", "1286",
}

# BR1/OC/PAN diagnosis-age pattern filled into hr Rep==2 (mother) rows
_HR_REP2_BASE = np.array([
    [0, 54, 0], [0, 37, 0], [0, 54, 0], [0, 0, 0],
    [37, 0, 0], [0, 54, 0], [0, 0, 63], [0, 0, 0],
], dtype=int)


# ---------------------------------------------------------------------------
# common
# ---------------------------------------------------------------------------
def _add_oc_use(group_df, group):
    """Fill the oc_use pattern via tiling and assign CaseID (1..n)."""
    df = group_df.reset_index(drop=True).copy()
    pattern = _OC_PATTERN[group]
    n = len(df)
    df["oc_use"] = np.tile(pattern, int(np.ceil(n / len(pattern))))[:n]
    df["oc_use"] = df["oc_use"].astype("category")
    df.insert(0, "CaseID", np.arange(1, n + 1))
    return df


def build_individual(group_df, group):
    """S9 Table (A): individual-variable table = CanRisk input Sheet1."""
    df = _add_oc_use(group_df, group)
    ind = df[['CaseID', 'MA_AGE', 'DELI_OXC_2GROUP', 'oc_use', 'HORMONE_OX', 'BMI', 'HT']]
    ind = ind.rename(columns={'MA_AGE': 'menarche', 'DELI_OXC_2GROUP': 'parity',
                              'HORMONE_OX': 'mht_use', 'HT': 'height'})
    ind['menarche'] = pd.to_numeric(ind['menarche'], errors='coerce').astype('Int64')
    mapped = ind['mht_use'].map({0: "N", 1: "Y"})
    ind['mht_use'] = pd.Categorical(mapped, categories=["N", "Y"])
    return ind, df


def _brca_transform(df, col):
    """Convert BRCA gene codes (1/2/4/3) to CanRisk notation ('T:P'/'S:N'/'0:0', etc.).

    If NO_C is in special_ids the prefix is 'S' (direct gene test), otherwise 'T'.
    col values: 1->:P (positive), 2/4->:N (negative), 3->'0:0' (no information).
    """
    pref = pd.Series(np.where(df["NO_C"].astype(str).isin(_SPECIAL_IDS), "S", "T"),
                     index=df.index)
    out = pd.Series(pd.NA, index=df.index, dtype="string")
    out = out.mask(df[col].eq(1), pref + ":P")
    out = out.mask(df[col].isin([2, 4]), pref + ":N")
    out = out.mask(df[col].eq(3), "0:0")
    df = df.copy()
    df[col] = out
    return df


def _parent_base(group_df_with_case):
    """Common skeleton for the parent table: BRCA transform + constant columns, then standard column order."""
    parent = group_df_with_case[['NO_C', 'CaseID', 'DEATHC', 'BRCA1GGC', 'BRCA2GGC']].copy()
    parent = _brca_transform(parent, 'BRCA1GGC')
    parent = _brca_transform(parent, 'BRCA2GGC')
    parent.insert(1, "FamID", [f"DATA{i}" for i in range(1, len(parent) + 1)])
    parent[['MZtwin', 'BC2', 'PRO', 'Ashkn', 'BC1', 'OC', 'PAN']] = 0
    parent[['PALB2', 'ATM', 'CHEK2', 'BARD1', 'RAD51D', 'RAD51C', 'BRIP1']] = "0:0"
    parent[["ER:PR:HER2:CK14:CK56"]] = '0:0:0:0:0'
    parent['Sex'] = 'F'
    return parent


# ---------------------------------------------------------------------------
# high-risk: 3-generation (father/mother/child) stacked pedigree
# ---------------------------------------------------------------------------
def build_pedigree_hr(group_df):
    """S9 Table (B) high-risk: pedigree stacking the father/mother/child 3 generations."""
    df = _add_oc_use(group_df, 'hr')
    parent = _parent_base(df)
    parent[['Target', 'FathID', 'MothID']] = 0
    parent["Yob"] = 1944
    parent["Age"] = 63
    parent = parent[['CaseID', 'FamID', 'Target', 'FathID', 'MothID', 'Sex', 'MZtwin',
                     'DEATHC', 'Age', 'Yob', 'BC1', 'BC2', 'OC', 'PRO', 'PAN', 'Ashkn',
                     'BRCA1GGC', 'BRCA2GGC', 'PALB2', 'ATM', 'CHEK2', 'BARD1',
                     'RAD51D', 'RAD51C', 'BRIP1', 'ER:PR:HER2:CK14:CK56']]
    parent = parent.rename(columns={"BRCA1GGC": "BRCA1", "BRCA2GGC": "BRCA2", "DEATHC": "Dead"})

    # replicate each CaseID into 3 rows (f=father, m=mother, ch=child)
    indiv_rep = ['f', 'm', 'ch']

    def repeat_group(g, n=3):
        out = []
        for r in range(1, n + 1):
            t = g.copy()
            t["Rep"] = r
            t["IndivID"] = indiv_rep[r - 1]
            if r == 3:                    # child (target)
                t['FathID'] = 'f'
                t['MothID'] = 'm'
                t['Age'] = 30
                t['Yob'] = 1993
            out.append(t)
        return pd.concat(out, ignore_index=True)

    stacked = (parent.groupby("CaseID", group_keys=False)
                     .apply(repeat_group, n=3).reset_index(drop=True))

    stacked['Name'] = range(len(stacked))
    mask3 = stacked["Rep"].eq(3)
    stacked.loc[mask3, "Target"] = 1
    # append CaseID to IndivID/FathID/MothID to avoid ID collisions across cases
    stacked["IndivID"] = stacked["IndivID"].astype(str) + stacked["CaseID"].astype(str)
    stacked.loc[mask3, "FathID"] = stacked.loc[mask3, "FathID"].astype(str) + stacked.loc[mask3, "CaseID"].astype(str)
    stacked.loc[mask3, "MothID"] = stacked.loc[mask3, "MothID"].astype(str) + stacked.loc[mask3, "CaseID"].astype(str)

    stacked.loc[stacked["Rep"].eq(1), "Sex"] = "M"          # father
    m12 = stacked["Rep"].isin([1, 2])
    stacked.loc[m12, ["Dead"]] = 0
    stacked.loc[m12, ["BRCA1", "BRCA2"]] = "0:0"

    # fill the BR1/OC/PAN diagnosis-age pattern into mother (Rep==2) rows
    idx = stacked.index[stacked["Rep"].eq(2)]
    n = idx.size
    pattern = np.tile(_HR_REP2_BASE, (int(np.ceil(n / len(_HR_REP2_BASE))), 1))[:n]
    stacked.loc[idx, ["BC1", "OC", "PAN"]] = pattern

    return stacked[_PED_COLUMNS]


# ---------------------------------------------------------------------------
# non-high-risk: individual (child) standalone pedigree
# ---------------------------------------------------------------------------
def build_pedigree_nonhr(group_df):
    """S9 Table (B) non-high-risk: standalone individual (child) rows without family information."""
    df = _add_oc_use(group_df, 'nonhr')
    parent = _parent_base(df)
    parent['Target'] = 1
    parent[['FathID', 'MothID']] = 0
    parent["Yob"] = 1993
    parent["Age"] = 30
    parent = parent[['CaseID', 'FamID', 'Target', 'FathID', 'MothID', 'Sex', 'MZtwin',
                     'DEATHC', 'Age', 'Yob', 'BC1', 'BC2', 'OC', 'PRO', 'PAN', 'Ashkn',
                     'BRCA1GGC', 'BRCA2GGC', 'PALB2', 'ATM', 'CHEK2', 'BARD1',
                     'RAD51D', 'RAD51C', 'BRIP1', 'ER:PR:HER2:CK14:CK56']]
    parent = parent.rename(columns={"BRCA1GGC": "BRCA1", "BRCA2GGC": "BRCA2", "DEATHC": "Dead"})
    parent['IndivID'] = [f'ch{i + 1}' for i in range(len(parent))]
    parent['Name'] = range(len(parent))
    return parent[_PED_COLUMNS]


# ---------------------------------------------------------------------------
# save / run
# ---------------------------------------------------------------------------
def write_canrisk_input(group_df, group, out_path):
    """Save individual (Sheet1) + pedigree (Sheet2) as the canrisk_api.R input xlsx."""
    individual, df_with_case = build_individual(group_df, group)
    if group == 'hr':
        pedigree = build_pedigree_hr(group_df)
    else:
        pedigree = build_pedigree_nonhr(group_df)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        individual.to_excel(writer, sheet_name="Sheet1", index=False)
        pedigree.to_excel(writer, sheet_name="Sheet2", index=False)
    return individual, pedigree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canrisk-db', required=True,
                        help="preprocessed CanRisk_DB CSV (includes FAMILY_HISTORY)")
    parser.add_argument('--group', required=True, choices=['hr', 'nonhr'])
    parser.add_argument('--out', required=True, help="path to save the CanRisk input xlsx")
    args = parser.parse_args()

    db = pd.read_csv(args.canrisk_db)
    fam = 1 if args.group == 'hr' else 0
    group_df = db[db['FAMILY_HISTORY'] == fam].reset_index(drop=True)

    individual, pedigree = write_canrisk_input(group_df, args.group, args.out)
    print(f"saved: {args.out}  (individual {individual.shape}, pedigree {pedigree.shape})")
    # the S9 Table example is the top 12 pedigree rows (the first cases)
    print(pedigree.head(12).to_string(index=False))


if __name__ == '__main__':
    main()
