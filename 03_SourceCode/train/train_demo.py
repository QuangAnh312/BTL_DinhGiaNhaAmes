"""Huấn luyện lại mô hình cuối (Lasso đã tuning) và xuất models/best_model.joblib.

Chạy từ thư mục bất kỳ hoặc từ 03_SourceCode/:
    python train/train_demo.py

Việc chọn mô hình (CV) và đánh giá test một lần được ghi trong
notebooks/02_Modeling_Evaluation.ipynb (Mục 4–6). Script này chỉ fit lại đúng
cấu hình cuối đã chọn trên tập train cố định sau khi lọc ngoại lai, không chạm
vào dữ liệu test.
"""

import argparse
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import Lasso

# Thư mục gốc 03_SourceCode/
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import load_split, remove_outliers  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402

DATA_PATH = ROOT_DIR / "data" / "raw" / "train.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

# Tham số tốt nhất từ Mục 4 của notebook 02:
# GridSearchCV chọn Lasso alpha = np.logspace(-4, -2, 13)[5], ordinal = "passthrough".
FINAL_LASSO_ALPHA = 0.0006812920690579608
FINAL_MAX_ITER = 20000
FINAL_ORDINAL = False


def train_final_model(data_path: Path = DATA_PATH):
    """Nạp tập train cố định, bỏ ngoại lai và fit lại mô hình Lasso cuối."""
    X_train, X_test, y_train, _ = load_split(raw_path=data_path)
    if X_test.empty:
        raise ValueError(
            "Tập test cố định rỗng. Kiểm tra data/processed/test_ids.csv và train.csv."
        )

    n_before = len(X_train)
    X_train_clean, y_train_clean = remove_outliers(X_train, y_train)

    final_model = build_pipeline(
        Lasso(alpha=FINAL_LASSO_ALPHA, max_iter=FINAL_MAX_ITER),
        ordinal=FINAL_ORDINAL,
    )
    final_model.fit(X_train_clean, y_train_clean)
    return final_model, n_before, len(X_train_clean), len(X_test)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình cuối (Lasso đã tuning) trên tập train cố định"
    )
    parser.add_argument(
        "--data", default=str(DATA_PATH), help="Đường dẫn đến file train.csv"
    )
    parser.add_argument(
        "--output-model",
        default=str(DEFAULT_MODEL_PATH),
        help="Đường dẫn lưu best_model.joblib",
    )
    args = parser.parse_args()

    data_file = Path(args.data)
    if not data_file.exists():
        parser.error(
            f"Không tìm thấy dữ liệu tại {data_file}; "
            "hãy đặt train.csv vào data/raw/ hoặc truyền --data."
        )

    final_model, n_before, n_after, n_test = train_final_model(data_file)

    model_path = Path(args.output_model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    print("Mô hình cuối: Lasso (tham số chốt từ Mục 4–6 notebook 02)")
    print(f"  alpha   : {FINAL_LASSO_ALPHA:.16g}")
    print(f"  ordinal : {FINAL_ORDINAL} (passthrough -> one-hot cột chất lượng)")
    print(
        f"  train   : {n_before} -> {n_after} căn "
        f"(bỏ {n_before - n_after} ngoại lai)"
    )
    print(f"  test    : {n_test} căn giữ riêng, không dùng để fit")
    print(f"[✓] Đã lưu mô hình cuối vào: {model_path}")


if __name__ == "__main__":
    main()
