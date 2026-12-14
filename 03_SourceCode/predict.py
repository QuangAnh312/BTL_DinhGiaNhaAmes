"""Suy luận giá nhà cho dữ liệu mới bằng mô hình tốt nhất (models/best_model.joblib).

Chạy từ thư mục bất kỳ hoặc từ 03_SourceCode/:
    python predict.py --input data/raw/train.csv --output du_doan.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd

# Đảm bảo nạp được package src dù đứng ở bất kỳ vị trí nào
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Cần import để joblib nhận diện được custom transformers
import src.transformers  # noqa: E402, F401

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

# Các cột được FeatureAdder tạo mới -> không có trong dữ liệu thô đầu vào
_DERIVED_FEATURES = {
    "TotalSF",
    "HouseAge",
    "RemodAge",
    "TotalBath",
    "TotalPorchSF",
    "HasPool",
    "Has2ndFloor",
    "HasGarage",
    "HasFireplace",
}


def load_model(model_path: Union[str, Path] = DEFAULT_MODEL_PATH):
    """Nạp mô hình đã đóng gói từ file joblib."""
    path = Path(model_path)
    if not path.exists():
        msg = (
            f"Không tìm thấy mô hình tại '{path}'. "
            "Vui lòng chạy 'python train/train_demo.py' trước để huấn luyện."
        )
        raise FileNotFoundError(msg)
    return joblib.load(path)


def _expected_raw_columns(model):
    """Lấy danh sách cột thô mô hình kỳ vọng từ ColumnTransformer đã fit."""
    regressor = getattr(model, "regressor_", None)
    if regressor is None or not hasattr(regressor, "named_steps"):
        return None
    prep = regressor.named_steps.get("prep")
    prep_cols = getattr(prep, "feature_names_in_", None)
    if prep_cols is None:
        return None
    return [c for c in prep_cols if c not in _DERIVED_FEATURES]


def _align_features(X: pd.DataFrame, model) -> pd.DataFrame:
    """Bổ sung cột thiếu (NaN) và loại cột thừa lạ để Pipeline chạy an toàn."""
    expected_cols = _expected_raw_columns(model)
    if expected_cols is None:
        return X

    matched = set(X.columns) & set(expected_cols)
    if not matched:
        raise ValueError(
            "Dữ liệu đầu vào không chứa cột đặc trưng hợp lệ nào của mô hình Ames."
        )

    # Giữ thứ tự cột chuẩn; cột thiếu được gán NaN để MissingHandler/Imputer xử lý
    aligned = X.reindex(columns=expected_cols)
    # Bảo toàn PoolQC nếu có để giữ nguyên luồng đi qua MissingHandler -> FeatureAdder
    if "PoolQC" in X.columns:
        aligned["PoolQC"] = X["PoolQC"].values
    return aligned


def predict(
    data: Union[pd.DataFrame, dict, list],
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> pd.Series:
    """Dự đoán giá nhà từ dữ liệu thô (DataFrame, dict hoặc list dict), trả về USD."""
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError("Dữ liệu đầu vào phải là DataFrame, dict hoặc list các dict.")

    model = load_model(model_path)
    X = df.drop(columns=["Id", "SalePrice"], errors="ignore")

    if X.empty and len(df) == 0:
        return pd.Series(dtype=float, index=df.index, name="SalePrice_pred")

    X = _align_features(X, model)
    # Đưa pd.NA về np.nan để tương thích với các bước tính toán numpy/sklearn
    X = X.replace({pd.NA: np.nan})

    preds = model.predict(X)
    return pd.Series(preds, index=df.index, name="SalePrice_pred")


def main() -> None:
    # Console Windows mặc định không phải UTF-8 -> in tiếng Việt sẽ lỗi, nên ép UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Dự đoán giá nhà Ames Housing bằng mô hình tối ưu"
    )
    parser.add_argument(
        "--input", required=True, help="Đường dẫn file CSV dữ liệu đầu vào"
    )
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Đường dẫn lưu file CSV kết quả dự đoán (mặc định: predictions.csv)",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Đường dẫn file mô hình .joblib",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[LỖI] File đầu vào không tồn tại: {input_path}")
        sys.exit(1)

    print(f"[*] Đang đọc file đầu vào: {input_path}")
    df = pd.read_csv(input_path, keep_default_na=False, na_values=["NA", ""])

    try:
        preds = predict(df, model_path=args.model)
    except (FileNotFoundError, ValueError, TypeError) as err:
        print(f"[LỖI] {err}")
        sys.exit(1)

    out_df = pd.DataFrame()
    if "Id" in df.columns:
        out_df["Id"] = df["Id"]
    out_df["SalePrice_pred"] = preds.round(2)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"[✓] Đã lưu {len(out_df)} kết quả dự đoán vào: {output_path}")
    print("\nMột số dự đoán đầu tiên:")
    print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
