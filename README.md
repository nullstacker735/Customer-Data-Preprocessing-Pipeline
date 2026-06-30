# Project 3: Customer Data Preprocessing Pipeline

A Python script that takes raw e-commerce customer data and prepares it for machine learning — handling messy real-world issues like missing values, unscaled features, and categorical variables.

---

## Dataset

The pipeline works with an e-commerce customer CSV containing these columns:

| Column             | Type        | Description                            |
|--------------------|-------------|----------------------------------------|
| `CustomerID`       | int         | Unique customer identifier             |
| `Age`              | float       | Customer age in years                  |
| `Income`           | float       | Annual income (INR)                    |
| `Purchase_History` | float       | Number of past purchases               |
| `City`             | categorical | City of residence (6 Indian cities)    |
| `Gender`           | categorical | Male / Female / Other                  |
| `Preferred_Category` | categorical | Favourite product category           |
| `Education_Level`  | categorical | Highest education level (ordinal)      |
| `Loyalty_Score`    | float       | Customer loyalty rating (1–10)         |

If no CSV is provided the script auto-generates a realistic 500-row simulated dataset with intentional missing values so you can see every step in action.

---

## Preprocessing Steps

### 1. Load Data
Reads an existing CSV or generates a simulated dataset. Prints the shape immediately so you know what you are working with.

### 2. Handle Missing Values
- Rows with more than 50% null columns are dropped first.
- **Numeric columns** (`Age`, `Income`, `Purchase_History`) → imputed with **median** (resistant to outliers).
- **Categorical columns** (`City`, `Gender`) → imputed with **mode** (most frequent value).

### 3. Feature Engineering
Three new features are derived from existing data:
- `Age_Group` — Age bucketed into 5 ordinal brackets (Young, Young Adult, Mid-Age, Senior, Elder).
- `Total_Purchases` — Purchase_History multiplied by an average ticket size (Rs. 800) to produce an estimated spend.
- `Value_Score` — Composite metric combining normalised Income (60%) and Loyalty_Score (40%).

### 4. Feature Scaling
- **StandardScaler** — applied to `Age`, `Income`, `Total_Purchases` (continuous, potentially unbounded). Produces `*_scaled` columns with mean 0 and std 1.
- **MinMaxScaler** — applied to `Loyalty_Score`, `Value_Score`, `Purchase_History` (bounded ranges). Produces `*_scaled` columns in [0, 1].

Original columns are kept alongside scaled versions so nothing is lost.

### 5. Feature Encoding
- **Label Encoding (ordinal)** — `Age_Group` and `Education_Level` have a natural order, so they are mapped to integers (e.g. High School=0, Graduate=1, Postgraduate=2, PhD=3).
- **One-Hot Encoding (nominal)** — `City`, `Gender`, and `Preferred_Category` have no meaningful order; each category becomes its own binary column.

### 6. Output
The cleaned, ML-ready DataFrame is saved to `cleaned_customer_data.csv`. A plain-text summary is written to `preprocessing_report.txt`.

---

## How to Run

**Requirements**

```
pandas
numpy
scikit-learn
```

Install with:

```bash
pip install pandas numpy scikit-learn
```

**Run with simulated data** (no CSV needed):

```bash
python preprocess.py
```

**Run with your own CSV:**

```bash
python preprocess.py your_customer_data.csv
```

The CSV must contain at least some of the columns listed in the Dataset section above. Missing columns are skipped gracefully.

---

## Output Files

| File                        | Description                                      |
|-----------------------------|--------------------------------------------------|
| `cleaned_customer_data.csv` | Fully preprocessed dataset ready for ML         |
| `preprocessing_report.txt`  | Before/after summary of all transformations     |

---

## Column Count: Before vs After

| Stage          | Rows | Columns |
|----------------|------|---------|
| Raw data       | 500  | 9       |
| After pipeline | 500  | 31      |

The 22 additional columns come from: 3 engineered features, 6 scaled versions, 2 encoded ordinals, and 11 one-hot columns from City/Gender/Category.

---

## Project Structure

```
customer_preprocessing_pipeline/
├── preprocess.py              # Main pipeline script
├── README.md                  # This file
├── cleaned_customer_data.csv  # Generated after running the script
└── preprocessing_report.txt   # Generated after running the script
```
