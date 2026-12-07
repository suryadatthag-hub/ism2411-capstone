"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Suryadattha Gottimukkala
Date:   [12/6/2026]

Business Questions:
  1. What is the default rate across credit scores? What is the difference between the lowest and highest default rates?
  2. What are the highest and lowest net profit per $100 lent by industry (after considering the difference in total amount lent)?
  3. Do the higher interest rates quoted to lower credit scores correspond with positive net profit per $100 lent or do lower credit scores show a loss?
AI Disclosure: ChatGPT/Codex helped with Python syntax, code explanations, and debugging. I chose the comparisons and charts and wrote the findings and recommendations.
"""

from pathlib import Path

import pandas as pd
import matplotlib

# Save charts without opening windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import seaborn as sns


# 1. LOAD
# Load data relative to this file.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_finance.csv"
CHART_DIR = PROJECT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Original data: 40 duplicate rows, 30 missing dates, and 20 invalid dates.
# 91 credit scores and 128 regions are missing.


# 2. CLEAN
# Standardize column names so they are consistent.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate rows so a loan is not counted twice.
dup_count = int(df.duplicated().sum())
df = df.drop_duplicates().copy()
print("\nExact duplicates removed:", dup_count)


# Invalid dates become missing; these questions do not use dates.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
# Keep missing dates because these questions do not use dates.
print("Loans retained with a missing or unusable date:",
      int(df["application_date"].isna().sum()))

# Remove loans with missing IDs because they cannot be identified.
bad_id = df["loan_id"].isna()
print("Rows excluded for missing loan ID:", int(bad_id.sum()))
df = df.loc[~bad_id].copy()

# Convert money to numbers while keeping negative signs.
for col in ["loan_amount", "profit"]:
    df[col] = pd.to_numeric(
        df[col].str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False), errors="coerce"
    )

# Exclude unusable amounts; keep negative profit because it represents a loss.
bad_money = df[["loan_amount", "profit"]].isna().any(axis=1) | df["loan_amount"].le(0)
print("Rows excluded for invalid financial amounts:", int(bad_money.sum()))
df = df.loc[~bad_money].copy()

# Fix industry names so they can be grouped correctly.
df["industry"] = df["industry"].str.strip().str.title().replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Keep loans with missing regions as Unknown.
df["region"] = df["region"].str.strip().str.title().fillna("Unknown")
df["loan_status"] = df["loan_status"].str.strip().str.title()

# Do not attempt to fill in missing or invalid scores.
df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
df["credit_score"] = df["credit_score"].where(df["credit_score"].between(300, 850))

# Set 9999 to missing. Zero may mean no hired employees.
df["employees"] = df["employees"].where(
    df["employees"].ge(0) & df["employees"].ne(9999)
).astype("Int64")
print("Clean shape:", df.shape)
print("Missing values after cleaning:\n", df.isna().sum())


# 3. DERIVED COLUMNS
# Group the credit scores into the defined ranges.
score_labels = ["300-599", "600-649", "650-699", "700-749", "750-850"]
df["credit_band"] = pd.cut(
    df["credit_score"], bins=[300, 600, 650, 700, 750, 851],
    labels=score_labels, right=False
)

# Mark recorded defaults for counting.
df["is_default"] = df["loan_status"].eq("Default")

# 4. DESCRIPTIVE SUMMARY
print("\nDescriptive stats (clean):")
print(df.describe().to_string())
print("\nLoans by industry:")
print(df["industry"].value_counts().to_string())
print("Loans without a score (excluded from questions 1 and 3):",
      int(df["credit_score"].isna().sum()))
sns.set_theme(style="whitegrid")

# 5. BUSINESS QUESTION 1
# What is the default rate across credit scores? What is the difference between the lowest and highest default rates?
# Default rate (%) = defaults / total loans in each score group * 100.
score_grp = df.groupby("credit_band", observed=False)
defaults = score_grp.agg(
    loans=("loan_id", "count"), defaults=("is_default", "sum")
)
defaults["default_rate_pct"] = 100 * defaults["defaults"] / defaults["loans"]
print("\nQuestion 1 - recorded defaults by credit score:")
print(defaults.round(2).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(score_labels, defaults["default_rate_pct"], color="#2563eb")
ax.bar_label(bars, labels=[f"{rate:.1f}%\n(n={n:,})" for rate, n in
             zip(defaults["default_rate_pct"], defaults["loans"])], padding=3)
ax.set(title="Recorded default rate by owner credit score",
       xlabel="Owner credit score", ylabel="Loans recorded as Default (%)")
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_ylim(0, max(5, defaults["default_rate_pct"].max() * 1.3))
fig.tight_layout()
fig.savefig(CHART_DIR / "default_rate_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.close(fig)
# Result: Scores 300-599 had a 27.34% default rate,
# compared with 3.30% for scores 750-850.

# 6. BUSINESS QUESTION 2
# What are the highest and lowest net profit per $100 lent by industry (after considering the difference in total amount lent)?
# Determine net profit per $100 loaned using the total for each industry.
ind_profit = df.groupby("industry").agg(
    loans=("loan_id", "count"), total_profit=("profit", "sum"),
    total_lent=("loan_amount", "sum")
)
ind_profit["profit_per_100"] = 100 * ind_profit["total_profit"] / ind_profit["total_lent"]
ind_profit = ind_profit.sort_values("profit_per_100")
print("\nQuestion 2 - recorded profit per $100 lent by industry:")
print(ind_profit.round(2).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#dc2626" if p < 0 else "#0f766e" for p in ind_profit["profit_per_100"]]
bars = ax.barh(ind_profit.index, ind_profit["profit_per_100"], color=colors)
ax.bar_label(bars, fmt="%.2f", padding=3)
ax.margins(x=0.2)
ax.axvline(0, color="#334155", linewidth=1)
ax.set(title="Recorded profit per $100 lent by industry",
       xlabel="Recorded profit to date (USD per $100 lent)", ylabel="Business industry")
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.2f}"))
fig.tight_layout()
fig.savefig(CHART_DIR / "profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.close(fig)
# Result: Technology made $3.21 per $100 loaned,
# while Restaurants lost $6.58 per $100 loaned.

# 7. BUSINESS QUESTION 3
# Do the higher interest rates quoted to lower credit scores correspond with positive net profit per $100 lent or do lower credit scores show a loss?
# Compare the average quoted annual rate to net profit per $100 loaned.
# Profit to date is not an annual return; payment and cost data are missing.
risk_stats = score_grp.agg(
    loans=("loan_id", "count"), average_rate_pct=("interest_rate", "mean"),
    total_borrowed=("loan_amount", "sum"), net_profit=("profit", "sum")
)
# Losses are included in the net profit.
risk_stats["net_profit_per_100"] = 100 * risk_stats["net_profit"] / risk_stats["total_borrowed"]
print("\nQuestion 3 - quoted rates and net recorded profit by score:")
print(risk_stats.round(2).to_string())
print("Annual rates and profit to date cover different time periods; do not subtract them.")

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
bars = axes[0].bar(score_labels, risk_stats["average_rate_pct"], color="#2563eb")
axes[0].bar_label(bars, fmt="%.2f%%", padding=3)
axes[0].margins(y=0.18)
axes[0].set(title="Quoted interest rates and recorded profit by credit score",
            ylabel="Mean annual\ninterest rate (%)")
axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=100))
colors = ["#dc2626" if p < 0 else "#0f766e" for p in risk_stats["net_profit_per_100"]]
bars = axes[1].bar(score_labels, risk_stats["net_profit_per_100"], color=colors)
axes[1].bar_label(bars, fmt="%.2f", padding=3)
axes[1].margins(y=0.2)
axes[1].axhline(0, color="#334155", linewidth=1)
axes[1].set(xlabel="Owner credit score",
            ylabel="Net recorded profit to date\n(USD per $100 lent)")
fig.tight_layout()
fig.savefig(CHART_DIR / "interest_rates_and_recorded_profit.png", dpi=150, bbox_inches="tight")
plt.close(fig)
# Result: The 300-599 group averaged 14.38% quoted annual interest
# but lost $5.43 per $100 loaned; that loss is recorded to date,
# not an annual return.

# 8. SAVE CLEAN DATA
df.to_csv(PROJECT_DIR / "data" / "clean_data.csv", index=False)
