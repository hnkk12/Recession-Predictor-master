import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import statsmodels.api as sm

# Tắt cảnh báo phiền phức
warnings.filterwarnings("ignore")

# Xác định thư mục gốc của dự án
try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")

# Biến cốt lõi phục vụ Probit baseline
CORE_FEATURES = ["T10Y3M_level", "T10Y2Y_level", "UNRATE_level", "Credit_Spread_level"]

def run_expanding_window_cv():
    processed_path = os.path.join(CWD, "01_data", "processed_monthly_dataset.csv")
    df = pd.read_csv(processed_path, parse_dates=[0], index_col=0)
    df = df.sort_index()
    
    # Lấy các cột đặc trưng dự báo
    target_cols = ["target_3m", "target_6m", "target_12m"]
    exclude_cols = target_cols + ["USREC"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Tạo thư mục chứa các kết quả mô hình
    models_dir = os.path.join(CWD, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Dự trữ kết quả dự báo ngoài mẫu
    prediction_results = {3: [], 6: [], 12: []}
    
    start_test_year = 2006
    end_test_year = 2026
    
    for horizon in [3, 6, 12]:
        print(f"\n==========================================")
        print(f"HUẤN LUYỆN CHO KỲ HẠN: {horizon} THÁNG")
        print(f"==========================================")
        
        target_col = f"target_{horizon}m"
        
        # Chạy walk forward mở rộng từng năm
        for test_year in range(start_test_year, end_test_year + 1):
            train_end_date = pd.Timestamp(f"{test_year-1}-12-01")
            test_start_date = pd.Timestamp(f"{test_year}-01-01")
            test_end_date = pd.Timestamp(f"{test_year}-12-01")
            
            # Tránh rò rỉ dữ liệu tương lai chồng lấn
            max_train_target_date = train_end_date - pd.DateOffset(months=horizon)
            
            train_df = df.loc[:max_train_target_date].dropna(subset=feature_cols + [target_col])
            test_df = df.loc[test_start_date:test_end_date]
            
            if train_df.empty or test_df.empty:
                continue
                
            print(f"Năm test: {test_year} | Khoảng huấn luyện: {train_df.index[0].strftime('%Y-%m')} đến {train_df.index[-1].strftime('%Y-%m')} | Số mẫu test: {len(test_df)}", flush=True)
            
            X_train = train_df[feature_cols]
            y_train = train_df[target_col]
            X_test = test_df[feature_cols]
            
            # Chuẩn hóa
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test.fillna(0))
            
            X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=train_df.index)
            X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=test_df.index)
            
            # --- 1. Mô hình Probit (Baseline kinh tế lượng) ---
            X_train_probit = X_train_scaled_df[CORE_FEATURES]
            X_test_probit = X_test_scaled_df[CORE_FEATURES]
            
            X_train_probit_const = sm.add_constant(X_train_probit)
            X_test_probit_const = sm.add_constant(X_test_probit, has_constant="add")
            
            try:
                probit_model = sm.Probit(y_train, X_train_probit_const).fit(disp=0, maxiter=35)
                prob_probit = probit_model.predict(X_test_probit_const)
            except Exception as e:
                # Dự phòng bằng Logistic Regression
                fallback_lr = LogisticRegression(C=1.0, random_state=42)
                fallback_lr.fit(X_train_probit, y_train)
                prob_probit = fallback_lr.predict_proba(X_test_probit)[:, 1]
                
            # --- 2. Logistic Regression (ML Baseline) ---
            lr_model = LogisticRegression(C=0.1, penalty="l2", random_state=42)
            lr_model.fit(X_train_scaled, y_train)
            prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
            
            # --- 3. Random Forest ---
            rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=4, random_state=42, n_jobs=-1)
            rf_model.fit(X_train, y_train)
            prob_rf = rf_model.predict_proba(X_test.fillna(0))[:, 1]
            
            # --- 4. XGBoost ---
            xgb_model = xgb.XGBClassifier(
                n_estimators=50,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1
            )
            xgb_model.fit(X_train, y_train)
            prob_xgb = xgb_model.predict_proba(X_test.fillna(0))[:, 1]
            
            # --- 5. LightGBM ---
            lgb_model = lgb.LGBMClassifier(
                n_estimators=50,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=-1,
                n_jobs=-1
            )
            lgb_model.fit(X_train, y_train)
            prob_lgb = lgb_model.predict_proba(X_test.fillna(0))[:, 1]
            
            # Tập hợp kết quả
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
                    "prob_lgb": prob_lgb[idx]
                })
                
        # Lưu trữ kết quả dự báo
        horizon_df = pd.DataFrame(prediction_results[horizon])
        horizon_df.to_csv(os.path.join(models_dir, f"predictions_{horizon}m.csv"), index=False)
        print(f"Đã lưu kết quả dự báo {horizon} tháng vào models/predictions_{horizon}m.csv", flush=True)

if __name__ == "__main__":
    run_expanding_window_cv()

