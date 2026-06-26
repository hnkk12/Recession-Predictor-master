# Explainable Multi-Horizon U.S. Recession Risk Forecasting

> **ACML 2026 Conference Track -- Double-Blind Review Submission**
> 
> *This repository contains the replication code, processed datasets, figures, and tables for the research project. All author names and affiliations have been omitted to maintain anonymity.*

---

## 📈 Project Flow & Pipeline

The project follows a modular, structured pipeline designed to prevent temporal look-ahead bias and information leakage. The end-to-end execution flow is as follows:

```
[Raw Data Downloader] (01_download_data)
        │
        ▼
[Feature & Target Prep] (02_preprocess_targets) ──> Writes Table 1 (Variables)
        │
        ▼
[Model Training & CV] (03_models) ──────────────> Generates Out-of-Sample Predictions
        │
        ▼
[Evaluation & SHAP] (04_evaluation_shap) ────────> Generates Table 2 (Metrics),
                                                   Table 3 (Lead Times),
                                                   and Figures 1-4 (Plots)
```

1. **Data Retrieval**: Automated download of macroeconomic indicators from FRED API and stock indices from Yahoo Finance.
2. **Feature Engineering & Target Construction**: Alignment of series to a monthly frequency, calculation of lags and growth rates, implementation of the Sahm Rule, and building multi-horizon future targets (3M, 6M, and 12M).
3. **Time-Series Cross-Validation**: Walk-forward expanding-window validation starting from 2006 to 2026. Econometric baselines (Probit, Logistic Regression) and machine learning ensembles (Random Forest, XGBoost, LightGBM) are trained on historical data and tested year-by-year.
4. **Metrics & Interpretability**: Quantitative evaluation using ROC-AUC, PR-AUC, F1, and Brier Score. Early-warning lead time and probability calibration check. Features are explained using SHAP values.

---

## 📂 Repository Structure

The code and data package is organized as follows:

* **`01_data/`**: Datasets and data dictionary.
  * `raw_fred_data.csv`: Raw aggregated monthly data.
  * `processed_monthly_dataset.csv`: Engineered feature matrix and aligned multi-horizon targets.
  * `data_dictionary.csv`: Source and transformation descriptions.
* **`02_code/`**: Executable Jupyter Notebooks corresponding to the pipeline steps.
  * `01_download_data.ipynb`: Step 1 - Downloader.
  * `02_preprocess_targets.ipynb`: Step 2 - Preprocessor.
  * `03_models.ipynb`: Step 3 - Walk-forward model training.
  * `04_evaluation_shap.ipynb`: Step 4 - Analysis, plotting, and explainability.
* **`03_figures/`**: Generated academic figures (saved in both PDF and PNG formats).
  * `figure1_pipeline.pdf` / `.png`: Research pipeline schematic.
  * `figure2_probabilities.pdf` / `.png`: Recession probabilities vs shaded actual NBER recessions.
  * `figure3_shap.pdf` / `.png`: SHAP feature importance analysis (3M, 6M, 12M).
  * `figure4_calibration.pdf` / `.png`: Probability calibration curves.
* **`04_tables/`**: Excel spreadsheets of metrics and variables.
  * `table1_variables.xlsx`: Complete variable details (Table 1).
  * `table2_performance.xlsx`: Quantitative model evaluations (Table 2).
  * `table3_leadtime.xlsx`: Lead time triggers before recession start (Table 3).
* **`models/`**: Stores prediction files generated during CV.
  * `predictions_3m.csv`, `predictions_6m.csv`, `predictions_12m.csv`.
* **`06_submission_evidence/`**: Verification requirements.
  * `README.md`: Guidelines for venue and submission confirmations.

---

## 🚀 Environment Setup & Replication Instructions

To replicate the study findings and run the pipeline from scratch, follow the guidelines below. All code is compatible with Python 3.12+.

### 1. Environment Setup

It is highly recommended to use a virtual environment to manage dependencies:

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On macOS/Linux
venv\Scripts\activate         # On Windows (CMD/PowerShell)
```

Install the dependencies:
```bash
# Install core dependencies
pip install -r requirements.txt

# For newer Python installations (e.g., Python 3.12+), if version conflicts occur, install the latest compatible packages:
pip install xgboost lightgbm shap statsmodels matplotlib seaborn yfinance pandas numpy openpyxl
```

---

### 2. Testing Replicability from a Clean Slate

To verify the reproducibility of the results, you may delete the following generated folders/files before running the pipeline:
*   **Data directory:** `01_data/` (contains raw downloaded and processed datasets)
*   **Prediction models:** `models/` (contains walk-forward out-of-sample predictions)
*   **Academic figures:** `03_figures/` (contains Figures 1-4)
*   **Result tables:** `04_tables/` (contains Tables 1-3)

Running the execution steps below will fully regenerate all tables, figures, and predictions deterministically.

---

### 3. Execution Options

We provide two different options to run the forecasting pipeline step-by-step depending on your preferences:

#### Option A: Step-by-Step Execution (Modular Python Scripts)
To run the stages of the pipeline individually via the terminal:
1.  **Stage 1 - Raw Data Retrieval & Prep**:
    ```bash
    python -m src.features
    ```
    *Generates `01_data/raw_fred_data.csv`, `01_data/processed_monthly_dataset.csv`, and `04_tables/table1_variables.xlsx`.*
2.  **Stage 2 - Walk-Forward Expanding Cross-Validation**:
    ```bash
    python -m src.models
    ```
    *Fits models and exports prediction files to `models/predictions_3m.csv`, `predictions_6m.csv`, and `predictions_12m.csv`.*
3.  **Stage 3 - Performance Metrics & Curve Plots**:
    ```bash
    python -m src.evaluation
    ```
    *Generates `04_tables/table2_performance.xlsx` and `table3_leadtime.xlsx`, and exports Figures 1 & 2.*
4.  **Stage 4 - SHAP Feature Explainability**:
    ```bash
    python -m src.explain
    ```
    *Generates Figures 3 & 4.*

#### Option B: Interactive Execution (Jupyter Notebooks)
If you prefer running the code interactively, open and execute the notebooks inside `02_code/` sequentially:
1.  **`02_code/01_download_data.ipynb`**: Downloads raw macroeconomic indices.
2.  **`02_code/02_preprocess_targets.ipynb`**: Computes multi-horizon target variables and feature panels.
3.  **`02_code/03_models.ipynb`**: Executes cross-validation walk-forward training.
4.  **`02_code/04_evaluation_shap.ipynb`**: Performs metric analysis, plotting, and model interpretability.
