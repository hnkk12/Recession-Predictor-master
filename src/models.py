import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import lightgbm as lgb
import statsmodels.api as sm

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

warnings.filterwarnings("ignore")

try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")

CORE_FEATURES = ["T10Y3M_level", "T10Y2Y_level", "UNRATE_level", "Credit_Spread_level"]

def get_hyperparameter_grids():
    return {
        "rf": {
            "max_depth": [3, 5, 7, 10],
            "min_samples_split": [4, 8, 16],
            "n_estimators": [100, 200],
            "class_weight": ["balanced", None],
        },
        "xgb": {
            "max_depth": [2, 3, 5],
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [50, 100, 200],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
        "lgb": {
            "max_depth": [2, 3, 5, -1],
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [50, 100, 200],
            "num_leaves": [8, 16, 31],
            "subsample": [0.7, 0.8, 1.0],
            "verbosity": [-1]
        },
        "mlp": {
            "hidden_layer_sizes": [(32, 16), (64, 32), (128, 64)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate": ["adaptive", "constant"],
            "max_iter": [300],
        }
    }


def train_tuned_classifier(estimator, param_grid, X, y):
    tscv = TimeSeriesSplit(n_splits=3)
    scorer = make_scorer(roc_auc_score, needs_proba=True)
    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=tscv,
        scoring=scorer,
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X, y)
    return grid_search.best_estimator_


class LSTMModel:
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3, lr=0.001):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.model = None
        self.scaler = StandardScaler()
        if TORCH_AVAILABLE:
            self._build_model()

    def _build_model(self):
        class _LSTMClassifier(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0,
                )
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_size, 1)
                self.sigmoid = nn.Sigmoid()

            def forward(self, x):
                out, (hn, cn) = self.lstm(x)
                out = self.dropout(out[:, -1, :])
                out = self.fc(out)
                return self.sigmoid(out).squeeze()

        self.model = _LSTMClassifier(
            self.input_size, self.hidden_size, self.num_layers, self.dropout
        )

    def fit(self, X, y):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for LSTM models.")
        X_scaled = self.scaler.fit_transform(X)
        X_seq = torch.FloatTensor(X_scaled).unsqueeze(1)
        y_seq = torch.FloatTensor(y.values)
        dataset = TensorDataset(X_seq, y_seq)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for epoch in range(50):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for LSTM models.")
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_seq = torch.FloatTensor(X_scaled).unsqueeze(1)
        with torch.no_grad():
            probs = self.model(X_seq).numpy()
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def run_walk_forward_backtest():
    processed_path = os.path.join(CWD, "01_data", "processed_monthly_dataset.csv")
    df = pd.read_csv(processed_path, parse_dates=[0], index_col=0)
    df = df.sort_index()

    target_cols = ["target_3m", "target_6m", "target_12m"]
    exclude_cols = target_cols + ["USREC"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    models_dir = os.path.join(CWD, "models")
    os.makedirs(models_dir, exist_ok=True)

    start_test_year = 2006
    end_test_year = 2026

    grids = get_hyperparameter_grids()
    prediction_results = {3: [], 6: [], 12: []}

    for horizon in [3, 6, 12]:
        print(f"\n[Backtest] Training models for horizon: {horizon} months")
        target_col = f"target_{horizon}m"

        for test_year in range(start_test_year, end_test_year + 1):
            train_end_date = pd.Timestamp(f"{test_year-1}-12-01")
            test_start_date = pd.Timestamp(f"{test_year}-01-01")
            test_end_date = pd.Timestamp(f"{test_year}-12-01")

            max_train_target_date = train_end_date - pd.DateOffset(months=horizon)

            train_df = df.loc[:max_train_target_date].dropna(subset=feature_cols + [target_col])
            test_df = df.loc[test_start_date:test_end_date]

            if train_df.empty or test_df.empty:
                continue

            print(f"  Test year {test_year} | Train: {train_df.index[0].strftime('%Y-%m')} to {train_df.index[-1].strftime('%Y-%m')} | Test samples: {len(test_df)}")

            X_train = train_df[feature_cols]
            y_train = train_df[target_col]
            X_test = test_df[feature_cols]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test.fillna(0))

            X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=train_df.index)
            X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=test_df.index)

            # ── 1. Probit Baseline ────────────────────────────────
            X_train_probit = X_train_scaled_df[CORE_FEATURES]
            X_test_probit = X_test_scaled_df[CORE_FEATURES]
            X_train_probit_const = sm.add_constant(X_train_probit)
            X_test_probit_const = sm.add_constant(X_test_probit, has_constant="add")
            try:
                probit_model = sm.Probit(y_train, X_train_probit_const).fit(disp=0, maxiter=35)
                prob_probit = probit_model.predict(X_test_probit_const).values
            except Exception:
                fallback_lr = LogisticRegression(C=1.0, random_state=42)
                fallback_lr.fit(X_train_probit, y_train)
                prob_probit = fallback_lr.predict_proba(X_test_probit)[:, 1]

            # ── 2. Logistic Regression ─────────────────────────────
            lr_model = LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", random_state=42)
            lr_model.fit(X_train_scaled, y_train)
            prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

            # ── 3. Random Forest ──────────────────────────────────
            rf_estimator = RandomForestClassifier(random_state=42, n_jobs=-1)
            rf_model = train_tuned_classifier(rf_estimator, grids["rf"], X_train.fillna(0), y_train)
            prob_rf = rf_model.predict_proba(X_test.fillna(0))[:, 1]

            # ── 4. XGBoost ─────────────────────────────────────────
            xgb_estimator = xgb.XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1)
            xgb_model = train_tuned_classifier(xgb_estimator, grids["xgb"], X_train.fillna(0), y_train)
            prob_xgb = xgb_model.predict_proba(X_test.fillna(0))[:, 1]

            # ── 5. LightGBM ────────────────────────────────────────
            lgb_estimator = lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)
            lgb_model = train_tuned_classifier(lgb_estimator, grids["lgb"], X_train.fillna(0), y_train)
            prob_lgb = lgb_model.predict_proba(X_test.fillna(0))[:, 1]

            # ── 6. MLP Neural Network ──────────────────────────────
            mlp_model = None
            prob_mlp = np.full(len(test_df), 0.5)
            try:
                mlp_estimator = MLPClassifier(random_state=42, early_stopping=True, validation_fraction=0.1)
                mlp_model = train_tuned_classifier(mlp_estimator, grids["mlp"], X_train_scaled, y_train)
                prob_mlp = mlp_model.predict_proba(X_test_scaled)[:, 1]
            except Exception as e:
                print(f"    MLP failed: {e}")

            # ── 7. SMOTE + XGBoost (Imbalance-Aware) ──────────────
            prob_smote = np.full(len(test_df), 0.5)
            if IMBLEARN_AVAILABLE:
                try:
                    smote_pipeline = ImbPipeline([
                        ("smote", SMOTE(sampling_strategy=0.5, random_state=42, k_neighbors=3)),
                        ("xgb", xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss")),
                    ])
                    smote_pipeline.fit(X_train.fillna(0), y_train)
                    prob_smote = smote_pipeline.predict_proba(X_test.fillna(0))[:, 1]
                except Exception as e:
                    print(f"    SMOTE+XGB failed: {e}")

            # ── 8. Stacked Ensemble (Extended) ──────────────────────
            estimators = [('lr', lr_model), ('rf', rf_model), ('xgb', xgb_model), ('lgb', lgb_model)]
            if mlp_model is not None:
                estimators.append(('mlp', mlp_model))
            stacking_clf = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(C=1.0, penalty="l2", random_state=42),
                cv=3,
                n_jobs=-1
            )
            stacking_clf.fit(X_train_scaled, y_train)
            prob_stack = stacking_clf.predict_proba(X_test_scaled)[:, 1]

            for idx, date in enumerate(test_df.index):
                actual_rec = test_df.loc[date, "USREC"]
                actual_target = test_df.loc[date, target_col]
                prediction_results[horizon].append({
                    "DATE": date,
                    "actual_USREC": actual_rec,
                    "actual_target": actual_target,
                    "prob_probit": prob_probit[idx],
                    "prob_lr": prob_lr[idx],
                    "prob_rf": prob_rf[idx],
                    "prob_xgb": prob_xgb[idx],
                    "prob_lgb": prob_lgb[idx],
                    "prob_mlp": prob_mlp[idx],
                    "prob_smote": prob_smote[idx],
                    "prob_stack": prob_stack[idx],
                })

        horizon_df = pd.DataFrame(prediction_results[horizon])
        horizon_df.to_csv(os.path.join(models_dir, f"predictions_{horizon}m.csv"), index=False)
        print(f"[Backtest] Saved predictions for {horizon}m horizon")

if __name__ == "__main__":
    run_walk_forward_backtest()
