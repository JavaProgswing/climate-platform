# src/utils/helpers.py

import pandas as pd
import numpy as np


def verify_dataset(df: pd.DataFrame, name: str, target_col: str = None):
    """
    Comprehensive data quality report for any climate dataset.
    Checks: shape, dtypes, nulls, duplicates, outliers, date continuity.
    """
    print(f"\n{'='*60}")
    print(f"  DATA VERIFICATION REPORT: {name}")
    print(f"{'='*60}")

    # 1. Basic shape
    print(f"\n📐 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # 2. Date range (if timestamp column exists)
    date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
    if date_cols:
        col = date_cols[0]
        df[col] = pd.to_datetime(df[col])
        print(f"\n📅 Date Range: {df[col].min()} → {df[col].max()}")
        print(f"   Expected days: {(df[col].max() - df[col].min()).days}")

    # 3. Missing values
    nulls = df.isnull().sum()
    null_pct = (nulls / len(df) * 100).round(2)
    null_df = pd.DataFrame({"missing": nulls, "pct": null_pct})
    null_df = null_df[null_df["missing"] > 0]

    if len(null_df) == 0:
        print("\n✅ No missing values found!")
    else:
        print(f"\n⚠️  Missing Values ({len(null_df)} columns affected):")
        print(null_df.to_string())

    # 4. Duplicate rows
    dupes = df.duplicated().sum()
    print(f"\n🔁 Duplicate rows: {dupes:,} ({dupes/len(df)*100:.2f}%)")

    # 5. Numeric stats
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"\n📊 Numeric column summary:")
    print(df[numeric_cols].describe().round(3).to_string())

    # 6. Outlier detection (IQR method)
    print(f"\n🚨 Outlier Detection (IQR method):")
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[col] < Q1 - 3 * IQR) | (df[col] > Q3 + 3 * IQR)).sum()
        if outliers > 0:
            print(f"   {col}: {outliers:,} outliers ({outliers/len(df)*100:.2f}%)")

    # 7. Target distribution (if provided)
    if target_col and target_col in df.columns:
        print(f"\n🎯 Target column '{target_col}' distribution:")
        print(df[target_col].value_counts(normalize=True).round(3))

    print(f"\n{'='*60}\n")
    return null_df


def check_class_balance(df: pd.DataFrame, target: str):
    """
    For flood prediction (binary classification), checks if we need
    oversampling (SMOTE) to handle imbalanced flood vs no-flood records.
    """
    counts = df[target].value_counts()
    ratio = counts.min() / counts.max()
    print(f"\nClass balance ratio: {ratio:.3f}")
    if ratio < 0.2:
        print("⚠️  Severely imbalanced — use SMOTE or class_weight='balanced'")
    elif ratio < 0.5:
        print("⚠️  Moderately imbalanced — consider SMOTE or weighting")
    else:
        print("✅ Class balance acceptable")
    return ratio
