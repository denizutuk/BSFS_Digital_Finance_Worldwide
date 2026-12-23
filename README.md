# BSFS Digital Finance Worldwide

**Does owning a financial account lead to practical use of financial services, and how does that relationship vary across people and economies?**

We compare people with no account, a bank account only, a mobile money account only, or both, and look at how they pay, save and borrow. The data are cross-sectional, so our results are associations, not causal effects.

## Data

World Bank Global Findex 2025, individual-level file: 144,090 respondents in 140 economies, interviewed in 2024.

The microdata may not be redistributed, so **neither the raw nor the cleaned data are in this repository**. Download the raw file from the [World Bank Microdata Library](https://microdata.worldbank.org/catalog/7860/get-microdata). Team members can find the cleaned file in our shared Drive folder.

## Folders

| Folder | What is in it |
|---|---|
| `data/` | Python scripts that check and clean the data (no data files) |
| `data/results/` | Tables produced by those scripts |
| `notebook/` | Analysis notebook: account groups, charts, tables, regressions (to be added) |
| `report/` | Final report and presentation (to be added) |

## How to run

1. Install Python and the packages: `pip install pandas numpy`
2. Put `findex_microdata_2025_labelled_update112425.dta` in the `data/` folder. Do not commit it.
3. Check the raw data: `python data/findex_data_audit.py`
4. Clean the data: `python data/01_clean_findex.py`

The cleaned data are saved in `data/data_clean/`, which git ignores. To read the CSV version in Python:

```python
import pandas as pd
df = pd.read_csv("data/data_clean/findex2025_analysis.csv", sep=";", decimal=",")
```

## Samples

| Sample | Respondents | Economies |
|---|---|---|
| Full sample | 144,090 | 140 |
| Analysis sample (asked the mobile money question) | 81,924 | 80 |
| Outcome sample (also asked the use questions) | 78,921 | 77 |

## Key definitions

- **Account groups** (`acct_group`): 0 = no account, 1 = bank only, 2 = mobile money only, 3 = both.
- **Little practical use** (`little_use`): owns an account, but made no digital payment and did not save in the account in the past 12 months.
- **Weights**: `wgt` for results within one economy, `w_equal` for pooled results where every economy counts the same, `w_pop` for pooled results weighted by adult population.

All variables are described in `data/results/variable_list.csv`.
