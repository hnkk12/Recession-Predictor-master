import os
import json
import pandas as pd
import yfinance as yf

# Xác định thư mục gốc của dự án
try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")
os.makedirs(os.path.join(CWD, "01_data"), exist_ok=True)
os.makedirs(os.path.join(CWD, "02_code"), exist_ok=True)

# Các mã chỉ số FRED cần tải xuống
fred_series = {
    "USREC": "USREC",          # Chỉ báo suy thoái NBER
    "T10Y3M": "T10Y3M",        # Chênh lệch lợi suất 10Y - 3M
    "T10Y2Y": "T10Y2Y",        # Chênh lệch lợi suất 10Y - 2Y
    "UNRATE": "UNRATE",        # Tỷ lệ thất nghiệp
    "CPIAUCSL": "CPIAUCSL",    # Chỉ số giá tiêu dùng CPI
    "INDPRO": "INDPRO",        # Chỉ số sản xuất công nghiệp
    "FEDFUNDS": "FEDFUNDS",    # Lãi suất quỹ liên bang
    "BAA": "BAA",              # Lợi suất trái phiếu doanh nghiệp Moody's Baa
    "GS10": "GS10",            # Lợi suất trái phiếu chính phủ Mỹ 10 năm
    "M2SL": "M2SL"             # Cung tiền M2
}

def download_fred_series(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    print(f"Đang tải {series_id} từ FRED...")
    df = pd.read_csv(url, parse_dates=["observation_date"], index_col="observation_date")
    # Xử lý các giá trị khuyết thiếu '.'
    df = df.replace(".", pd.NA)
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df

def download_all_data():
    # Tải dữ liệu từ FRED
    dfs = []
    for name, series_id in fred_series.items():
        try:
            df = download_fred_series(series_id)
            dfs.append(df)
        except Exception as e:
            print(f"Lỗi khi tải chuỗi {series_id}: {e}")
            
    # Gộp các chuỗi dữ liệu FRED
    fred_df = dfs[0]
    for df in dfs[1:]:
        fred_df = fred_df.join(df, how="outer")
        
    # Tải dữ liệu chỉ số S&P 500 từ Yahoo Finance
    print("Đang tải dữ liệu S&P 500 từ Yahoo Finance...")
    sp500 = yf.download("^GSPC", start="1970-01-01", end="2026-06-01")
    
    if sp500.empty:
        print("Cảnh báo: Không thể tải từ Yahoo Finance. Thử sử dụng dữ liệu dự phòng...")
        try:
            fallback = pd.read_json(os.path.join(CWD, "data", "raw", "SP500_pre-cutoff_data.json"))
            fallback["Dates"] = pd.to_datetime(fallback["Dates"])
            sp500_monthly = fallback.set_index("Dates")[["S&P_500_Index"]].rename(columns={"S&P_500_Index": "SP500"})
            print("Đã tải dữ liệu dự phòng thành công.")
        except Exception as e:
            raise RuntimeError(f"Lỗi khi đọc dữ liệu dự phòng S&P 500: {e}")
    else:
        if isinstance(sp500.columns, pd.MultiIndex):
            sp500.columns = sp500.columns.get_level_values(0)
        
        # Đồng bộ tần suất ngày sang tháng
        sp500_monthly = sp500["Close"].resample("ME").last().to_frame(name="SP500")
        sp500_monthly.index = sp500_monthly.index.to_period("M").to_timestamp()
    
    # Đồng bộ FRED sang tần suất tháng
    fred_monthly = fred_df.resample("MS").mean()
    
    # Gộp FRED và S&P 500
    combined = fred_monthly.join(sp500_monthly, how="outer")
    
    # Giới hạn khoảng thời gian nghiên cứu
    combined = combined.loc["1980-01-01":"2026-05-01"]
    
    # Lưu kết quả
    raw_path = os.path.join(CWD, "01_data", "raw_fred_data.csv")
    combined.to_csv(raw_path)
    print(f"Đã lưu dữ liệu thô vào {raw_path}")
    print(combined.tail())

if __name__ == "__main__":
    download_all_data()

