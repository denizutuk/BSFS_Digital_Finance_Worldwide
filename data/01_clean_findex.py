"""
Week 2: clean the Findex 2025 microdata.

Needs findex_microdata_2025_labelled_update112425.dta in the same folder as this script.
Clean data goes to data_clean/ (not in the repo), tables go to results/.

Usage: python 01_clean_findex.py [output folder for the clean data]
"""

import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "findex_microdata_2025_labelled_update112425.dta")
CLEAN_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data_clean")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

MIN_CELL = 30  # groups smaller than this are flagged in the economy table
GROUPS = {0: "No account", 1: "Bank only", 2: "Mobile money only", 3: "Both"}


# 1. Load

df = pd.read_stata(DATA_FILE, convert_categoricals=False)
with pd.io.stata.StataReader(DATA_FILE) as reader:
    reader.read(nrows=1)
    var_labels = reader.variable_labels()
    value_labels = reader.value_labels()
    label_names = dict(zip(reader._varlist, reader._lbllist))
print(f"Loaded {len(df):,} respondents, {df['economycode'].nunique()} economies, {df.shape[1]} variables")


# 2. Don't know / refused -> missing
# The codes differ by question (3/4, 5, 8/9, 98/99), so look them up in the value labels.

def is_dk_ref(text):
    text = str(text).strip().lower()
    return text in ("dk/ref", "dk", "ref") or "don't know" in text or "refused" in text

recodes = []
for col, label in label_names.items():
    if label not in value_labels:
        continue
    codes = [c for c, text in value_labels[label].items() if is_dk_ref(text)]
    hit = df[col].isin(codes)
    if hit.any():
        recodes.append((col, label, codes, int(hit.sum())))
        df.loc[hit, col] = np.nan
print(f"DK/refused set to missing in {len(recodes)} variables ({sum(r[3] for r in recodes):,} answers)")


# 3. New variables

new = {}
info = []  # name, description, source, coding (for the variable list)

def add(name, values, description, source, coding):
    new[name] = values.astype(float)
    info.append((name, description, source, coding))

def yes_no(col):
    return df[col].map({1: 1, 2: 0}).astype(float)

ASKED = "1/0; missing where not asked"
DKREF = "1/0; DK/refused = missing"

# accounts
add("has_account", df["account"], "Has any account (bank or mobile money)", "account", "1/0")
add("has_bank", df["account_fin"], "Has an account at a financial institution", "account_fin", "1/0")
add("has_mm", df["account_mob"], "Has a mobile money account", "account_mob", ASKED)

# use
add("pay_digital", df["anydigpayment"], "Made or received a digital payment (past year)", "anydigpayment", ASKED)
add("pay_merchant_dig", df["merchantpay_dig"], "Made a digital merchant payment", "merchantpay_dig", ASKED)
add("saved_any", df["saved"], "Saved any money (past year)", "saved", ASKED)
add("saved_formal", yes_no("fin17a"), "Saved at a bank or similar financial institution", "fin17a", DKREF)
add("borrowed_any", df["borrowed"], "Borrowed any money (past year)", "borrowed", ASKED)
add("borrowed_formal", yes_no("fin22a"), "Borrowed from a bank or similar financial institution", "fin22a", DKREF)
add("has_debit_card", yes_no("fin2"), "Has a debit card", "fin2", DKREF)
add("saved_mm", yes_no("fin17b"), "Saved using a mobile money account", "fin17b",
    "1/0; DK/refused/not asked = missing")

# fin17b was mostly asked to mobile money owners, so a missing fin17b does not make this missing
bank, mm = new["saved_formal"], new["saved_mm"]
saved_acc = pd.Series(np.nan, index=df.index)
saved_acc[(bank == 0) & (mm != 1)] = 0
saved_acc[(bank == 1) | (mm == 1)] = 1
add("saved_in_account", saved_acc, "Saved in an account (bank or mobile money)", "fin17a, fin17b",
    "1 if fin17a or fin17b = yes; 0 if fin17a = no and fin17b not yes")

# little use = has an account, but no digital payment and no saving in it (missing if no account)
owner = new["has_account"] == 1
pay = new["pay_digital"]
little = pd.Series(np.nan, index=df.index)
little[owner & (pay == 0) & (saved_acc == 0)] = 1
little[owner & ((pay == 1) | (saved_acc == 1))] = 0
add("little_use", little, "Account owner with no digital payment and no saving in the account (main definition)",
    "account, anydigpayment, fin17a, fin17b", "1/0; missing if no account")

# stricter version for the robustness check
loan = new["borrowed_formal"]
little_alt = little.copy()
little_alt[(little == 1) & (loan == 1)] = 0
little_alt[(little == 1) & loan.isna()] = np.nan
add("little_use_alt", little_alt, "Robustness: little_use AND no formal borrowing",
    "account, anydigpayment, fin17a, fin17b, fin22a", "1/0; missing if no account")

# controls
add("female01", yes_no("female"), "Female", "female", "1 = female, 0 = male")
add("urban", df["urbanicity"].map({1: 0, 2: 1}), "Lives in an urban area", "urbanicity", "1 = urban, 0 = rural")
add("in_workforce", yes_no("emp_in"), "In the workforce", "emp_in", "1/0")
add("has_phone", yes_no("con1"), "Has a mobile phone", "con1", DKREF)
add("internet", df["internet_use"], "Used the internet in the past 3 months", "internet_use", "1/0")
add("high_income", df["regionwb"] == "High income", "High-income economy (from regionwb)", "regionwb", "1/0")
add("age_group", pd.cut(df["age"], [14, 24, 34, 44, 54, 64, 200], labels=[1, 2, 3, 4, 5, 6]),
    "Age group (1=15-24, 2=25-34, 3=35-44, 4=45-54, 5=55-64, 6=65+)", "age", "1-6")


# 4. Account groups and samples

asked_mm = df["account_mob"].notna()
add("acct_group", (df["account_fin"] + 2 * df["account_mob"]).where(asked_mm),
    "Account group (0=none, 1=bank only, 2=mobile money only, 3=both)", "account_fin, account_mob",
    "0-3; missing outside analysis sample")
add("in_analysis_sample", asked_mm, "Asked the mobile-money question (four-group sample)", "account_mob", "1/0")
add("in_outcome_sample", asked_mm & df["anydigpayment"].notna(),
    "In four-group sample AND asked the use questions (payments, saving, borrowing)",
    "account_mob, anydigpayment", "1/0")


# 5. Weights for pooled results (wgt itself only works within an economy)

wgt = df.groupby("economycode")["wgt"]
add("w_equal", df["wgt"] / wgt.transform("sum"), "Pooled weight: every economy sums to 1", "wgt",
    "wgt / sum of wgt in economy")
add("w_pop", df["wgt"] * df["pop_adult"] / wgt.transform("size"),
    "Pooled weight: every economy sums to its adult population", "wgt, pop_adult",
    "wgt x pop_adult / n of economy")

df = pd.concat([df, pd.DataFrame(new)], axis=1)
assert df.columns.is_unique

analysis = df[df["in_analysis_sample"] == 1]
outcome = df[df["in_outcome_sample"] == 1]
assert analysis["acct_group"].notna().all()
assert ((analysis["acct_group"] > 0) == (analysis["has_account"] == 1)).all()
assert np.allclose(df.groupby("economycode")["w_equal"].sum(), 1)
assert df.loc[df["has_account"] == 0, "little_use"].isna().all()


# 6. Sample sizes

overall = pd.DataFrame([
    ["Full sample", len(df), df["economycode"].nunique()],
    ["Analysis sample (asked mobile-money question)", len(analysis), analysis["economycode"].nunique()],
    ["Outcome sample (analysis sample AND asked use questions)", len(outcome), outcome["economycode"].nunique()],
], columns=["Sample", "Respondents", "Economies"])

def weighted_pct(weight):
    return (analysis.groupby("acct_group")[weight].sum() / analysis[weight].sum() * 100).round(1)

n_group = analysis["acct_group"].value_counts().sort_index()
by_group = pd.DataFrame({
    "Analysis sample (n)": n_group,
    "Outcome sample (n)": outcome["acct_group"].value_counts(),
    "Analysis sample (% unweighted)": (n_group / len(analysis) * 100).round(1),
    "Analysis sample (% equal-economy weighted)": weighted_pct("w_equal"),
    "Analysis sample (% population weighted)": weighted_pct("w_pop"),
}).rename(index=GROUPS)
by_group.index.name = "Account group"

names = list(GROUPS.values())
econ = df.groupby(["economycode", "economy", "regionwb"]).size().rename("Full sample").reset_index()
counts = pd.crosstab(analysis["economycode"], analysis["acct_group"].map(GROUPS))[names]
econ = econ.join(counts, on="economycode")
econ[names] = econ[names].fillna(0).astype(int)
econ["Analysis sample"] = econ[names].sum(axis=1)
econ["Outcome sample"] = econ["economycode"].map(outcome["economycode"].value_counts()).fillna(0).astype(int)
econ[f"Small cells (<{MIN_CELL})"] = [
    ", ".join(g for g in names if row[g] < MIN_CELL) if row["Analysis sample"] > 0 else ""
    for _, row in econ.iterrows()
]


# 7. Which economies can be used for what

def coverage(row):
    if row["Analysis sample"] == 0:
        return ("Not asked mobile-money question",
                "Excluded from four-group analysis; kept for full-sample account-ownership descriptives")
    if row["Outcome sample"] == 0:
        return ("Mobile money asked but no use questions",
                "In four-group counts only; excluded from outcome tables and regressions")
    return "Complete", "Included in all analyses"

decisions = econ[["economycode", "economy", "regionwb", "Full sample", "Analysis sample", "Outcome sample"]].copy()
decisions[["Coverage", "Decision"]] = [coverage(row) for _, row in econ.iterrows()]
for col, name in [("inc_q", "income quintile"), ("emp_in", "workforce status")]:
    n_valid = df.groupby("economycode")[col].count()
    for code in n_valid[n_valid == 0].index:
        decisions.loc[decisions["economycode"] == code, "Decision"] += (
            f"; {name} missing for whole economy: drop this control (or use a missing category) for {code}")


# 8. Variable list

original = ["economy", "economycode", "regionwb", "pop_adult", "wpid_random", "wgt", "age", "educ", "inc_q"]
var_list = pd.DataFrame([(v, var_labels[v], v, "original") for v in original] + info,
                        columns=["Variable", "Description", "Variable in the original data", "Coding"])
var_list["N non-missing"] = [int(df[v].notna().sum()) for v in var_list["Variable"]]


# 9. Save

overall.to_csv(os.path.join(OUT_DIR, "sample_sizes_overall.csv"), index=False)
by_group.to_csv(os.path.join(OUT_DIR, "sample_sizes_by_group.csv"))
econ.to_csv(os.path.join(OUT_DIR, "sample_sizes_by_economy.csv"), index=False)
decisions.to_csv(os.path.join(OUT_DIR, "economy_coverage_decisions.csv"), index=False)
var_list.to_csv(os.path.join(OUT_DIR, "variable_list.csv"), index=False)
pd.DataFrame(recodes, columns=["variable", "value_label", "codes_set_missing", "n_recoded"]).to_csv(
    os.path.join(OUT_DIR, "dk_refused_recodes.csv"), index=False)

labels = {**var_labels, **{name: description for name, description, _, _ in info}}
labels = {k: v[:80] for k, v in labels.items()}  # Stata allows 80 characters
small = df[var_list["Variable"].tolist()]
small.to_stata(os.path.join(CLEAN_DIR, "findex2025_analysis.dta"), write_index=False, version=118,
               variable_labels={v: labels[v] for v in small.columns})
# read this one with pd.read_csv(..., sep=";", decimal=",")
small.to_csv(os.path.join(CLEAN_DIR, "findex2025_analysis.csv"), sep=";", decimal=",", index=False, encoding="utf-8-sig")
df.to_stata(os.path.join(CLEAN_DIR, "findex2025_clean_full.dta"), write_index=False, version=118, variable_labels=labels)

print(overall.to_string(index=False))
print(by_group.to_string())
print(f"Clean data saved to {CLEAN_DIR}")
