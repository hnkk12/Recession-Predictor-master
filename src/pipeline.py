import sys
import os

# Xác định đường dẫn thư mục gốc và thêm vào sys.path
try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")
sys.path.append(CWD)

from src.features import run_feature_pipeline
from src.models import run_walk_forward_backtest
from src.evaluation import run_evaluation_pipeline
from src.explain import generate_shap_plots

def run_main_pipeline():
    """
    Chạy toàn bộ quy trình nghiên cứu dự báo suy thoái một cách tuần tự.
    """
    print("==================================================================")
    print("BẮT ĐẦU CHẠY TOÀN BỘ QUY TRÌNH DỰ BÁO SUY THOÁI ĐA KỲ HẠN")
    print("==================================================================")
    
    # 1. Trích xuất đặc trưng & chuẩn bị biến mục tiêu
    print("\n[Bước 1/4] Đang xây dựng tập đặc trưng và biến mục tiêu...")
    run_feature_pipeline()
    
    # 2. Huấn luyện walk-forward time-series cross-validation
    print("\n[Bước 2/4] Đang chạy mô phỏng walk-forward backtest...")
    run_walk_forward_backtest()
    
    # 3. Đánh giá mô hình & vẽ biểu đồ xác suất, độ hiệu chuẩn
    print("\n[Bước 3/4] Đang đánh giá hiệu năng các mô hình và xuất bảng biểu...")
    run_evaluation_pipeline()
    
    # 4. Giải thích mô hình bằng SHAP
    print("\n[Bước 4/4] Đang chạy phân tích SHAP để giải thích mô hình...")
    generate_shap_plots()
    
    print("==================================================================")
    print("HOÀN THÀNH TOÀN BỘ QUY TRÌNH THÀNH CÔNG!")
    print("==================================================================")

if __name__ == "__main__":
    run_main_pipeline()

