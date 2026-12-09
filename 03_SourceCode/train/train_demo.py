"""Fit the tuned final Ames Housing model and save it as a joblib artifact.

Run from any directory with:
    python train/train_demo.py

Model selection and the single held-out test evaluation are recorded in
notebooks/02_Modeling_Evaluation.ipynb. This script only refits that selected
configuration on the fixed training split; it does not inspect or score test.
"""

import argparse
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import Lasso

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import load_split, remove_outliers  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402

DATA_PATH = ROOT_DIR / "data" / "raw" / "train.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

# Mục 4 của notebook 02: GridSearchCV chọn Lasso alpha≈0.0006812920690579608
# từ np.logspace(-4, -2, 13), với ordinal="passthrough".
FINAL_LASSO_ALPHA = 0.0006812920690579608
FINAL_ORDINAL = False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện lại Lasso đã tuning trên tập train cố định"
    )
    parser.add_argument("--data", default=str(DATA_PATH), help="Đường dẫn train.csv")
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

    X_train, X_test, y_train, _ = load_split(raw_path=data_file)
    if X_test.empty:
        parser.error(
            "Tập test cố định rỗng. Kiểm tra data/processed/test_ids.csv "
            "và train.csv trước khi huấn luyện."
        )

    before_filter = len(X_train)
    X_train, y_train = remove_outliers(X_train, y_train)

    final_model = build_pipeline(
        Lasso(alpha=FINAL_LASSO_ALPHA, max_iter=20000),
        ordinal=FINAL_ORDINAL,
    )
    final_model.fit(X_train, y_train)

    model_path = Path(args.output_model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    print("Mô hình cuối: Lasso (tham số đã chọn bằng CV trong notebook 02)")
    print(f"  alpha: {FINAL_LASSO_ALPHA:.16g}")
    print(f"  ordinal: {FINAL_ORDINAL} (one-hot các cột chất lượng)")
    print(f"  số mẫu train trước/sau lọc ngoại lai: {before_filter}/{len(X_train)}")
    print(f"  tập test giữ riêng, không dùng để fit: {len(X_test)} mẫu")
    print(f"Đã lưu mô hình: {model_path}")


if __name__ == "__main__":
    main()
