import os
import numpy as np
import pandas as pd

try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")

def engineer_features(df):
    features = pd.DataFrame(index=df.index)

    # ── 1. Interest Rate Spreads ──────────────────────────────────────
    features["T10Y3M_level"] = df["T10Y3M"]
    features["T10Y2Y_level"] = df["T10Y2Y"]
    credit_spread = df["BAA"] - df["GS10"] if "BA" in df.columns else df["BAA"] - df["GS10"]
    features["Credit_Spread_level"] = credit_spread

    for lag in [1, 2, 3, 6, 12]:
        features[f"T10Y3M_lag{lag}"] = df["T10Y3M"].shift(lag)
        features[f"T10Y2Y_lag{lag}"] = df["T10Y2Y"].shift(lag)
        features[f"Credit_Spread_lag{lag}"] = credit_spread.shift(lag)

    for diff in [1, 3, 6, 12]:
        features[f"T10Y3M_diff{diff}"] = df["T10Y3M"] - df["T10Y3M"].shift(diff)
        features[f"T10Y2Y_diff{diff}"] = df["T10Y2Y"] - df["T10Y2Y"].shift(diff)
        features[f"Credit_Spread_diff{diff}"] = credit_spread - credit_spread.shift(diff)

    for window in [3, 6, 12]:
        features[f"T10Y3M_vol{window}"] = df["T10Y3M"].rolling(window).std()
        features[f"T10Y2Y_vol{window}"] = df["T10Y2Y"].rolling(window).std()
        features[f"Credit_Spread_vol{window}"] = credit_spread.rolling(window).std()

    # ── 2. Labor Market ────────────────────────────────────────────
    features["UNRATE_level"] = df["UNRATE"]
    for diff in [1, 3, 6, 12]:
        features[f"UNRATE_diff{diff}"] = df["UNRATE"] - df["UNRATE"].shift(diff)
    unrate_ma3 = df["UNRATE"].rolling(3, min_periods=3).mean()
    unrate_min12 = unrate_ma3.shift(1).rolling(12, min_periods=12).min()
    features["Sahm_Indicator"] = unrate_ma3 - unrate_min12

    if "PAYEMS" in df.columns:
        features["PAYEMS_level"] = df["PAYEMS"]
        for diff in [1, 3, 6, 12]:
            features[f"PAYEMS_diff{diff}"] = df["PAYEMS"] - df["PAYEMS"].shift(diff)
        for growth in [1, 3, 6, 12]:
            features[f"PAYEMS_growth{growth}"] = np.log(df["PAYEMS"] / df["PAYEMS"].shift(growth))

    # ── 3. Industrial Production & Real Activity ──────────────────
    features["INDPRO_level"] = df["INDPRO"]
    for growth in [1, 3, 6, 12]:
        features[f"INDPRO_growth{growth}"] = np.log(df["INDPRO"] / df["INDPRO"].shift(growth))
    for window in [3, 6, 12]:
        features[f"INDPRO_vol{window}"] = features["INDPRO_growth1"].rolling(window).std()

    # ── 4. Inflation ───────────────────────────────────────────────
    features["CPI_level"] = df["CPIAUCSL"]
    for growth in [1, 3, 6, 12]:
        features[f"CPI_growth{growth}"] = np.log(df["CPIAUCSL"] / df["CPIAUCSL"].shift(growth))
    features["CPI_acceleration"] = features["CPI_growth1"] - features["CPI_growth1"].shift(1)

    # ── 5. Monetary Policy ──────────────────────────────────────────
    features["FEDFUNDS_level"] = df["FEDFUNDS"]
    for diff in [1, 3, 6, 12]:
        features[f"FEDFUNDS_diff{diff}"] = df["FEDFUNDS"] - df["FEDFUNDS"].shift(diff)

    # ── 6. Equity Market ──────────────────────────────────────────
    features["SP500_level"] = df["SP500"]
    for return_p in [1, 3, 6, 12]:
        features[f"SP500_return{return_p}"] = np.log(df["SP500"] / df["SP500"].shift(return_p))
    for window in [3, 6, 12]:
        features[f"SP500_vol{window}"] = features["SP500_return1"].rolling(window).std()
    running_max = df["SP500"].cummax()
    features["SP500_Drawdown"] = (df["SP500"] - running_max) / running_max

    # ── 7. Money Supply ────────────────────────────────────────────
    features["M2_level"] = df["M2SL"]
    for growth in [1, 3, 6, 12]:
        features[f"M2_growth{growth}"] = np.log(df["M2SL"] / df["M2SL"].shift(growth))

    # ── 8. National Financial Conditions Index (NFCI) ────────────
    if "NFCI" in df.columns:
        features["NFCI_level"] = df["NFCI"]
        for diff in [1, 3, 6, 12]:
            features[f"NFCI_diff{diff}"] = df["NFCI"] - df["NFCI"].shift(diff)
        features["NFCI_ma3"] = df["NFCI"].rolling(3).mean()
    if "TOTCI" in df.columns:
        features["TOTCI_level"] = df["TOTCI"]

    # ── 9. Interaction Features (Regime-Sensitive) ────────────────
    features["T10Y3M_x_CreditSpread"] = features["T10Y3M_level"] * features["Credit_Spread_level"]
    features["T10Y3M_x_INDPRO"] = features["T10Y3M_level"] * features["INDPRO_growth12"]
    features["CreditSpread_x_INDPRO"] = features["Credit_Spread_level"] * features["INDPRO_growth12"]
    features["FEDFUNDS_x_CPI"] = features["FEDFUNDS_level"] * features["CPI_growth12"]
    features["UNRATE_x_SP500"] = features["UNRATE_level"] * features["SP500_return12"]
    features["Sahm_x_Spread"] = features["Sahm_Indicator"] * features["T10Y3M_level"]

    return features

def prepare_targets(df):
    targets = pd.DataFrame(index=df.index)
    for h in [3, 6, 12]:
        targets[f"target_{h}m"] = df["USREC"].iloc[::-1].rolling(window=h, min_periods=h).max().iloc[::-1].shift(-1)
    return targets

def run_feature_pipeline():
    from src.data_processing import load_raw_data
    df = load_raw_data()
    targets = prepare_targets(df)
    features = engineer_features(df)

    processed_df = features.copy()
    for col in targets.columns:
        processed_df[col] = targets[col]
    processed_df["USREC"] = df["USREC"]

    processed_path = os.path.join(CWD, "01_data", "processed_monthly_dataset.csv")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    processed_df.to_csv(processed_path)
    print(f"[Features] Saved feature matrix ({processed_df.shape}) to {processed_path}")

    dictionary_data = [
        {"Variable": "target_3m", "Source": "NBER / FRED", "Transformation": "Forward Rolling Max (t+1 to t+3)", "Description": "Recession occurring within the next 3 months"},
        {"Variable": "target_6m", "Source": "NBER / FRED", "Transformation": "Forward Rolling Max (t+1 to t+6)", "Description": "Recession occurring within the next 6 months"},
        {"Variable": "target_12m", "Source": "NBER / FRED", "Transformation": "Forward Rolling Max (t+1 to t+12)", "Description": "Recession occurring within the next 12 months"},
        {"Variable": "T10Y3M_level", "Source": "FRED (T10Y3M)", "Transformation": "Level", "Description": "10Y-3M Treasury Yield Spread"},
        {"Variable": "T10Y2Y_level", "Source": "FRED (T10Y2Y)", "Transformation": "Level", "Description": "10Y-2Y Treasury Yield Spread"},
        {"Variable": "Credit_Spread_level", "Source": "FRED (BAA/GS10)", "Transformation": "BAA - GS10", "Description": "Corporate Credit Spread"},
        {"Variable": "UNRATE_level", "Source": "FRED (UNRATE)", "Transformation": "Level", "Description": "Unemployment Rate"},
        {"Variable": "Sahm_Indicator", "Source": "FRED (UNRATE)", "Transformation": "3m MA - 12m min", "Description": "Sahm Rule Recession Indicator"},
        {"Variable": "NFCI_level", "Source": "FRED (NFCI)", "Transformation": "Level", "Description": "National Financial Conditions Index"},
        {"Variable": "INDPRO_growth12", "Source": "FRED (INDPRO)", "Transformation": "12m log diff", "Description": "YoY Industrial Production Growth"},
        {"Variable": "CPI_growth12", "Source": "FRED (CPIAUCSL)", "Transformation": "12m log diff", "Description": "YoY CPI Inflation"},
        {"Variable": "FEDFUNDS_level", "Source": "FRED (FEDFUNDS)", "Transformation": "Level", "Description": "Federal Funds Rate"},
        {"Variable": "SP500_return12", "Source": "Yahoo Finance", "Transformation": "12m log diff", "Description": "S&P 500 YoY Return"},
        {"Variable": "SP500_Drawdown", "Source": "Yahoo Finance", "Transformation": "Peak-to-trough", "Description": "S&P 500 Drawdown"},
        {"Variable": "M2_growth12", "Source": "FRED (M2SL)", "Transformation": "12m log diff", "Description": "YoY M2 Money Supply Growth"},
        {"Variable": "T10Y3M_x_CreditSpread", "Source": "FRED", "Transformation": "Interaction", "Description": "Yield Spread x Credit Spread Interaction"},
    ]

    dict_path = os.path.join(CWD, "01_data", "data_dictionary.csv")
    dict_df = pd.DataFrame(dictionary_data)
    dict_df.to_csv(dict_path, index=False)

    tables_dir = os.path.join(CWD, "04_tables")
    os.makedirs(tables_dir, exist_ok=True)
    dict_df.to_excel(os.path.join(tables_dir, "table1_variables.xlsx"), index=False)
    print(f"[Features] Data dictionary saved to {dict_path}")

if __name__ == "__main__":
    run_feature_pipeline()
