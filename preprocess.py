"""
Customer Data Preprocessing Pipeline
Project
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os
import warnings
warnings.filterwarnings("ignore")


# ===========================================================================
# STEP 1: LOAD DATA
# ===========================================================================

def load_data(filepath=None):
    """Load CSV or generate a simulated e-commerce customer dataset."""
    if filepath and os.path.exists(filepath):
        print(f"[LOAD] Loading data from: {filepath}")
        df = pd.read_csv(filepath)
    else:
        print("[LOAD] No CSV found. Generating simulated dataset (500 rows)...")
        np.random.seed(42)
        n = 500

        cities = ["Delhi", "Mumbai", "Bangalore", "Hyderabad", "Chennai", "Kolkata"]
        genders = ["Male", "Female", "Other"]
        categories = ["Electronics", "Clothing", "Groceries", "Home & Kitchen", "Sports"]
        education = ["High School", "Graduate", "Postgraduate", "PhD"]

        # Build city and gender with nulls using list comprehension (avoids dtype issues)
        city_col = [None if np.random.rand() < 0.04 else np.random.choice(cities) for _ in range(n)]
        gender_col = [None if np.random.rand() < 0.03 else np.random.choice(genders) for _ in range(n)]

        df = pd.DataFrame({
            "CustomerID": range(1001, 1001 + n),
            "Age": np.where(np.random.rand(n) < 0.05, np.nan,
                            np.random.randint(18, 70, size=n).astype(float)),
            "Income": np.where(np.random.rand(n) < 0.08, np.nan,
                               np.random.randint(20000, 200000, size=n).astype(float)),
            "Purchase_History": np.where(np.random.rand(n) < 0.06, np.nan,
                                         np.random.randint(0, 150, size=n).astype(float)),
            "City": city_col,
            "Gender": gender_col,
            "Preferred_Category": np.random.choice(categories, size=n),
            "Education_Level": np.random.choice(education, size=n),
            "Loyalty_Score": np.round(np.random.uniform(1, 10, size=n), 1),
        })

    print(f"[LOAD] Dataset shape: {df.shape}")
    return df


# ===========================================================================
# STEP 2: HANDLE MISSING VALUES
# ===========================================================================

def handle_missing_values(df):
    """Impute or drop missing values with appropriate strategies."""
    print("\n[MISSING VALUES] Before treatment:")
    missing_before = df.isnull().sum()
    print(missing_before[missing_before > 0].to_string())

    # Drop rows where more than 50% of columns are NaN
    threshold = len(df.columns) * 0.5
    df = df.dropna(thresh=threshold).reset_index(drop=True)

    # Numeric columns - impute with median (robust to outliers)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  OK '{col}' filled with median ({median_val:.2f})")

    # Categorical/string columns - impute with mode
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  OK '{col}' filled with mode ('{mode_val}')")

    remaining = df.isnull().sum().sum()
    print(f"[MISSING VALUES] After treatment: {remaining} nulls remaining")
    return df


# ===========================================================================
# STEP 3: FEATURE ENGINEERING
# ===========================================================================

def engineer_features(df):
    """Create new features from existing columns."""
    print("\n[FEATURE ENGINEERING]")

    # Age_Group: bin Age into categorical brackets
    if "Age" in df.columns:
        bins = [0, 25, 35, 45, 60, 120]
        labels = ["Young_le25", "YoungAdult_26_35", "MidAge_36_45",
                  "Senior_46_60", "Elder_60plus"]
        df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)
        print(f"  OK 'Age_Group' created from 'Age'")
        print(df["Age_Group"].value_counts().to_string())

    # Total_Purchases: estimate from Purchase_History x avg ticket price
    if "Purchase_History" in df.columns:
        df["Total_Purchases"] = (df["Purchase_History"] * 800).round(2)
        print(f"  OK 'Total_Purchases' created from 'Purchase_History' (x 800 avg ticket)")

    # Value_Score: composite from Income + Loyalty_Score
    if "Income" in df.columns and "Loyalty_Score" in df.columns:
        df["Value_Score"] = (df["Income"] / df["Income"].max() * 0.6 +
                             df["Loyalty_Score"] / 10 * 0.4).round(4)
        print("  OK 'Value_Score' (composite) created from 'Income' + 'Loyalty_Score'")

    return df


# ===========================================================================
# STEP 4: FEATURE SCALING
# ===========================================================================

def scale_features(df):
    """Apply StandardScaler and MinMaxScaler to numeric columns."""
    print("\n[FEATURE SCALING]")

    # StandardScaler for continuous unbounded features
    std_cols = [c for c in ["Age", "Income", "Total_Purchases"] if c in df.columns]
    if std_cols:
        clean_std = df[std_cols].dropna()
        if len(clean_std) > 0:
            scaler_std = StandardScaler()
            scaled_vals = scaler_std.fit_transform(df[std_cols].fillna(df[std_cols].median()))
            for i, col in enumerate(std_cols):
                df[f"{col}_scaled"] = scaled_vals[:, i]
            print(f"  OK StandardScaler applied to: {std_cols}")

    # MinMaxScaler for bounded features
    mm_cols = [c for c in ["Loyalty_Score", "Value_Score", "Purchase_History"] if c in df.columns]
    if mm_cols:
        scaler_mm = MinMaxScaler()
        scaled_vals = scaler_mm.fit_transform(df[mm_cols].fillna(df[mm_cols].median()))
        for i, col in enumerate(mm_cols):
            df[f"{col}_scaled"] = scaled_vals[:, i]
        print(f"  OK MinMaxScaler applied to: {mm_cols}")

    return df


# ===========================================================================
# STEP 5: FEATURE ENCODING
# ===========================================================================

def encode_features(df):
    """Encode categorical features appropriately."""
    print("\n[FEATURE ENCODING]")

    # Ordinal - Label Encoding (order matters)
    if "Age_Group" in df.columns:
        order = ["Young_le25", "YoungAdult_26_35", "MidAge_36_45",
                 "Senior_46_60", "Elder_60plus"]
        mapping = {label: i for i, label in enumerate(order)}
        df["Age_Group_encoded"] = df["Age_Group"].astype(str).map(mapping).fillna(-1).astype(int)
        print("  OK Label Encoded (ordinal): 'Age_Group' -> 'Age_Group_encoded'")

    if "Education_Level" in df.columns:
        edu_order = {"High School": 0, "Graduate": 1, "Postgraduate": 2, "PhD": 3}
        df["Education_Level_encoded"] = df["Education_Level"].map(edu_order).fillna(-1).astype(int)
        print("  OK Label Encoded (ordinal): 'Education_Level' -> 'Education_Level_encoded'")

    # Nominal - One-Hot Encoding (no inherent order)
    nominal_cols = [c for c in ["City", "Gender", "Preferred_Category"] if c in df.columns]
    if nominal_cols:
        before_cols = df.shape[1]
        df = pd.get_dummies(df, columns=nominal_cols, drop_first=False, dtype=int)
        new_count = df.shape[1] - before_cols
        print(f"  OK One-Hot Encoded (nominal): {nominal_cols}")
        print(f"     {new_count} binary columns created")

    return df


# ===========================================================================
# STEP 6: OUTPUT CLEANED DATA
# ===========================================================================

def save_cleaned_data(df, output_path="cleaned_customer_data.csv"):
    """Save preprocessed DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"\n[OUTPUT] Cleaned data saved to: '{output_path}'")
    print(f"         Final shape: {df.shape[0]} rows x {df.shape[1]} columns")


# ===========================================================================
# REPORT GENERATOR
# ===========================================================================

def generate_report(raw_df, clean_df, output_path="preprocessing_report.txt"):
    """Generate a preprocessing summary report."""
    sep = "=" * 60
    lines = [
        sep,
        "   CUSTOMER DATA PREPROCESSING REPORT",
        sep,
        "",
        "[ BEFORE PREPROCESSING ]",
        f"  Rows       : {raw_df.shape[0]}",
        f"  Columns    : {raw_df.shape[1]}",
        f"  Missing    : {raw_df.isnull().sum().sum()} total null values",
        "",
        "  Column-wise nulls:",
    ]
    for col, cnt in raw_df.isnull().sum().items():
        if cnt > 0:
            lines.append(f"    - {col}: {cnt} ({cnt/len(raw_df)*100:.1f}%)")

    lines += [
        "",
        "[ AFTER PREPROCESSING ]",
        f"  Rows       : {clean_df.shape[0]}",
        f"  Columns    : {clean_df.shape[1]}",
        f"  Missing    : {clean_df.isnull().sum().sum()} total null values",
        "",
        "[ KEY TRANSFORMATIONS ]",
        "  1. Missing values imputed (median for numeric, mode for categorical).",
        "  2. 'Age_Group' engineered from 'Age' (5 age brackets).",
        "  3. 'Total_Purchases' derived from 'Purchase_History' (x avg ticket Rs.800).",
        "  4. 'Value_Score' composite feature from 'Income' + 'Loyalty_Score'.",
        "  5. StandardScaler applied to: Age, Income, Total_Purchases.",
        "  6. MinMaxScaler applied to: Loyalty_Score, Value_Score, Purchase_History.",
        "  7. Label Encoding for ordinal: Age_Group, Education_Level.",
        "  8. One-Hot Encoding for nominal: City, Gender, Preferred_Category.",
        "",
        f"  Net new columns added : {clean_df.shape[1] - raw_df.shape[1]}",
        f"  Rows retained         : {clean_df.shape[0]}/{raw_df.shape[0]} "
        f"({clean_df.shape[0]/raw_df.shape[0]*100:.1f}%)",
        sep,
    ]

    report_text = "\n".join(lines)
    print("\n" + report_text)
    with open(output_path, "w") as f:
        f.write(report_text)
    print(f"\n[REPORT] Saved to: '{output_path}'")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def main():
    print("=" * 60)
    print(" CUSTOMER DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    # Ask user for CSV file path
    input_csv = input("Enter the path of the CSV file: ").strip()

    # Check if file exists
    while not os.path.isfile(input_csv):
        print("File not found! Please upload/provide a valid CSV file.")
        input_csv = input("Enter the CSV file path: ").strip()

    raw_df = load_data(input_csv)
    raw_snapshot = raw_df.copy()

    df = handle_missing_values(raw_df.copy())
    df = engineer_features(df)
    df = scale_features(df)
    df = encode_features(df)

    save_cleaned_data(df, "cleaned_customer_data.csv")
    generate_report(raw_snapshot, df, "preprocessing_report.txt")

    print("\n[DONE] Pipeline completed successfully.")


if __name__ == "__main__":
    main()