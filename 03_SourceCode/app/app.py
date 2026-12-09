"""Streamlit app for single-house and batch Ames Housing predictions."""

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

SOURCE_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = SOURCE_DIR / "data" / "raw" / "train.csv"
TEST_IDS_PATH = SOURCE_DIR / "data" / "processed" / "test_ids.csv"
MODEL_PATH = SOURCE_DIR / "models" / "best_model.joblib"

# Streamlit may start with app/ as its import root. Add 03_SourceCode so the
# same command works from the repository root or from 03_SourceCode/.
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from predict import predict  # noqa: E402
from src.app_validation import BatchInputError, validate_batch_csv  # noqa: E402
from src.data import load_split, remove_outliers  # noqa: E402

QUALITY_ORDER = ["None", "Po", "Fa", "TA", "Gd", "Ex"]


@st.cache_data(show_spinner=False)
def load_training_profile():
    """Return defaults and input validation rules learned only from train."""
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {TRAIN_PATH}. "
            "Hãy đặt train.csv vào data/raw/ theo hướng dẫn."
        )
    if not TEST_IDS_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tập chia cố định: {TEST_IDS_PATH}. "
            "Cần file test_ids.csv để xác định đúng train split."
        )

    X_train, _, y_train, _ = load_split(
        raw_path=TRAIN_PATH,
        ids_path=TEST_IDS_PATH,
    )
    X_train, _ = remove_outliers(X_train, y_train)

    defaults = {}
    category_options = {}
    numeric_columns = list(X_train.select_dtypes(include="number").columns)
    categorical_columns = list(X_train.select_dtypes(exclude="number").columns)
    numeric_ranges = {}

    for column in X_train.columns:
        values = X_train[column]
        if column in numeric_columns:
            numeric = pd.to_numeric(values, errors="coerce")
            median = numeric.median()
            defaults[column] = float(median) if pd.notna(median) else 0.0
            if numeric.notna().any():
                numeric_ranges[column] = (
                    float(numeric.min()),
                    float(numeric.max()),
                )
        else:
            non_missing = values.dropna()
            mode = non_missing.mode()
            defaults[column] = str(mode.iloc[0]) if not mode.empty else "None"
            category_options[column] = sorted(
                {str(value).strip() for value in non_missing.unique()}
            )

    sale_years = sorted(
        int(year)
        for year in pd.to_numeric(X_train["YrSold"], errors="coerce").dropna().unique()
    )
    return {
        "defaults": defaults,
        "category_options": category_options,
        "feature_columns": list(X_train.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_ranges": numeric_ranges,
        "train_count": len(X_train),
        "sale_years": sale_years,
    }


def default_int(defaults, column, minimum, maximum):
    """Clamp a training median to the valid range for a number widget."""
    value = int(round(float(defaults.get(column, minimum))))
    return max(minimum, min(maximum, value))


def categorical_input(label, column, defaults, options, key):
    """Show observed training categories, defaulting to the training mode."""
    choices = options.get(column, [])
    default = str(defaults.get(column, "None"))
    if default not in choices:
        choices = [default, *choices]
    if not choices:
        choices = ["None"]
    if column in {"KitchenQual", "ExterQual"}:
        rank = {value: index for index, value in enumerate(QUALITY_ORDER)}
        choices = sorted(choices, key=lambda value: rank.get(value, len(rank)))
    return st.selectbox(
        label,
        choices,
        index=choices.index(default),
        key=key,
    )


st.set_page_config(page_title="Ames Housing · Ước tính giá nhà", page_icon="🏠")
st.title("Ước tính giá nhà Ames Housing")
st.write(
    "Mô hình Lasso đã chọn bằng cross-validation trên tập train. "
    "Kết quả là ước tính theo dữ liệu Ames Housing, đơn vị USD."
)

if not MODEL_PATH.exists():
    st.error(
        "Chưa có models/best_model.joblib. Hãy chạy "
        "`python train/train_demo.py` từ thư mục 03_SourceCode trước."
    )
    st.stop()

try:
    train_profile = load_training_profile()
except Exception as error:
    st.error(f"Không thể nạp dữ liệu train để tạo giá trị mặc định: {error}")
    st.stop()

train_defaults = train_profile["defaults"]
train_options = train_profile["category_options"]
sale_years = train_profile["sale_years"]

st.caption(
    f"Mặc định và quy tắc kiểm tra được tính từ {train_profile['train_count']:,} "
    "căn thuộc train split cố định sau bước loại ngoại lai. "
    "Tập test không tham gia các phép tính này."
)

single_tab, batch_tab = st.tabs(["Ước tính một căn", "Dự đoán hàng loạt từ CSV"])

with single_tab:
    st.subheader("Nhập thông tin căn nhà")
    st.write(
        "Nhập 15 đặc trưng chính. Các cột còn lại được điền bằng trung vị hoặc "
        "mode tính từ train split."
    )

    with st.form("house_features"):
        col1, col2, col3 = st.columns(3)

        with col1:
            overall_qual = st.number_input(
                "Chất lượng tổng thể (OverallQual)",
                min_value=1,
                max_value=10,
                value=default_int(train_defaults, "OverallQual", 1, 10),
                step=1,
            )
            neighborhood = categorical_input(
                "Khu vực (Neighborhood)",
                "Neighborhood",
                train_defaults,
                train_options,
                "neighborhood",
            )
            sale_year_default = int(round(train_defaults.get("YrSold", sale_years[-1])))
            sale_year = st.selectbox(
                "Năm bán (YrSold)",
                sale_years,
                index=(
                    sale_years.index(sale_year_default)
                    if sale_year_default in sale_years
                    else len(sale_years) - 1
                ),
            )
            year_built_default = min(
                default_int(train_defaults, "YearBuilt", 1872, 2010), sale_year
            )
            year_built = st.number_input(
                "Năm xây (YearBuilt)",
                min_value=1872,
                max_value=sale_year,
                value=year_built_default,
                step=1,
            )
            year_remod_default = max(
                year_built,
                min(
                    int(round(train_defaults.get("YearRemodAdd", year_built))),
                    sale_year,
                ),
            )
            year_remod = st.number_input(
                "Năm sửa gần nhất (YearRemodAdd)",
                min_value=year_built,
                max_value=sale_year,
                value=year_remod_default,
                step=1,
            )

        with col2:
            lot_area = st.number_input(
                "Diện tích lô đất (LotArea, ft²)",
                min_value=0,
                max_value=200000,
                value=default_int(train_defaults, "LotArea", 0, 200000),
                step=100,
            )
            first_floor = st.number_input(
                "Diện tích tầng 1 (1stFlrSF, ft²)",
                min_value=0,
                max_value=6000,
                value=default_int(train_defaults, "1stFlrSF", 0, 6000),
                step=50,
            )
            living_area = st.number_input(
                "Diện tích ở trên mặt đất (GrLivArea, ft²)",
                min_value=first_floor,
                max_value=10000,
                value=max(
                    first_floor,
                    default_int(train_defaults, "GrLivArea", 0, 10000),
                ),
                step=50,
            )
            basement_area = st.number_input(
                "Diện tích tầng hầm (TotalBsmtSF, ft²)",
                min_value=0,
                max_value=6000,
                value=default_int(train_defaults, "TotalBsmtSF", 0, 6000),
                step=50,
            )
            bedrooms = st.number_input(
                "Số phòng ngủ (BedroomAbvGr)",
                min_value=0,
                max_value=8,
                value=default_int(train_defaults, "BedroomAbvGr", 0, 8),
                step=1,
            )

        with col3:
            full_baths = st.number_input(
                "Số phòng tắm đầy đủ (FullBath)",
                min_value=0,
                max_value=4,
                value=default_int(train_defaults, "FullBath", 0, 4),
                step=1,
            )
            garage_cars = st.number_input(
                "Số chỗ để xe (GarageCars)",
                min_value=0,
                max_value=5,
                value=default_int(train_defaults, "GarageCars", 0, 5),
                step=1,
            )
            if garage_cars == 0:
                garage_area = 0
                st.caption("Không có gara: diện tích gara được đặt bằng 0.")
            else:
                garage_area = st.number_input(
                    "Diện tích gara (GarageArea, ft²)",
                    min_value=0,
                    max_value=2000,
                    value=default_int(train_defaults, "GarageArea", 0, 2000),
                    step=25,
                )
            kitchen_qual = categorical_input(
                "Chất lượng bếp (KitchenQual)",
                "KitchenQual",
                train_defaults,
                train_options,
                "kitchen_qual",
            )
            exterior_qual = categorical_input(
                "Chất lượng mặt ngoài (ExterQual)",
                "ExterQual",
                train_defaults,
                train_options,
                "exter_qual",
            )

        submitted = st.form_submit_button("Ước tính giá")

    if submitted:
        # Start from a complete row with train-only defaults, then override the
        # fields visible in the form so the fitted pipeline receives its schema.
        house = pd.DataFrame([train_defaults])
        user_values = {
            "OverallQual": overall_qual,
            "Neighborhood": neighborhood,
            "YrSold": sale_year,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "LotArea": lot_area,
            "1stFlrSF": first_floor,
            "GrLivArea": living_area,
            "TotalBsmtSF": basement_area,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_baths,
            "GarageCars": garage_cars,
            "GarageArea": garage_area,
            "KitchenQual": kitchen_qual,
            "ExterQual": exterior_qual,
        }
        for column, value in user_values.items():
            house.loc[0, column] = value

        # A zero area means the associated structure is absent, not a typical
        # structure with its area changed to zero.
        if basement_area == 0:
            for column in (
                "BsmtQual",
                "BsmtCond",
                "BsmtExposure",
                "BsmtFinType1",
                "BsmtFinType2",
            ):
                house.loc[0, column] = "None"
            for column in (
                "BsmtFinSF1",
                "BsmtFinSF2",
                "BsmtUnfSF",
                "BsmtFullBath",
                "BsmtHalfBath",
            ):
                house.loc[0, column] = 0

        if garage_cars == 0:
            for column in ("GarageType", "GarageFinish", "GarageQual", "GarageCond"):
                house.loc[0, column] = "None"
            house.loc[0, "GarageYrBlt"] = year_built

        try:
            if not year_built <= year_remod <= sale_year:
                raise ValueError(
                    "Thứ tự năm phải thỏa mãn YearBuilt ≤ YearRemodAdd ≤ YrSold."
                )
            if living_area < first_floor:
                raise ValueError(
                    "GrLivArea không thể nhỏ hơn diện tích tầng 1 (1stFlrSF)."
                )
            if (garage_cars == 0 and garage_area != 0) or (
                garage_cars > 0 and garage_area <= 0
            ):
                raise ValueError(
                    "Số chỗ để xe và diện tích gara phải cùng thể hiện "
                    "có hoặc không có gara."
                )

            estimated_price = float(predict(house, model_path=MODEL_PATH).iloc[0])
            if not np.isfinite(estimated_price) or estimated_price < 0:
                raise ValueError("Mô hình trả về giá dự đoán không hợp lệ.")
        except Exception as error:
            st.error(f"Không thể tạo dự đoán: {error}")
        else:
            st.metric("Giá nhà dự đoán", f"${estimated_price:,.0f}")
            st.caption(
                "Đây là ước lượng từ dữ liệu Ames Housing, không phải thẩm định giá "
                "cho một bất động sản thực tế."
            )

with batch_tab:
    st.subheader("Dự đoán nhiều căn từ tệp CSV")
    st.write(
        "Tải CSV có đủ các cột đặc trưng như `train.csv`; cột `Id` có thể giữ hoặc "
        "bỏ. Không đưa `SalePrice` vào tệp. Các ô thiếu chỉ được giữ khi pipeline "
        "có thể xử lý mà không mâu thuẫn với dấu hiệu có/không có cấu trúc nhà. "
        "Các trường dùng để tạo diện tích, tuổi nhà và tiện ích phải có giá trị "
        "để tránh tính nhầm ô trống thành 0."
    )
    uploaded_file = st.file_uploader(
        "Chọn tệp CSV mã hóa UTF-8",
        type=["csv"],
        key="batch_csv_upload",
    )

    batch_payload = uploaded_file.getvalue() if uploaded_file is not None else None
    batch_fingerprint = (
        hashlib.sha256(batch_payload).hexdigest() if batch_payload is not None else None
    )
    stored_result = st.session_state.get("batch_result")
    if stored_result and stored_result["fingerprint"] != batch_fingerprint:
        st.session_state.pop("batch_result", None)
        stored_result = None

    predict_batch = st.button(
        "Kiểm tra và dự đoán CSV",
        type="primary",
        disabled=uploaded_file is None,
        key="run_batch_prediction",
    )
    if predict_batch and uploaded_file is not None:
        st.session_state.pop("batch_result", None)
        try:
            features, row_labels, warnings = validate_batch_csv(
                batch_payload,
                train_profile,
            )
            with st.spinner(f"Đang dự đoán {len(features):,} dòng…"):
                predictions = predict(features, model_path=MODEL_PATH)
            prediction_values = np.asarray(predictions, dtype=float)
            if (
                not np.isfinite(prediction_values).all()
                or (prediction_values < 0).any()
            ):
                raise ValueError("Mô hình trả về giá dự đoán không hợp lệ.")

            result_frame = pd.DataFrame(
                {
                    row_labels.name: row_labels.to_numpy(),
                    "SalePrice_pred": prediction_values,
                }
            )
            st.session_state["batch_result"] = {
                "fingerprint": batch_fingerprint,
                "file_name": uploaded_file.name,
                "results": result_frame,
                "warnings": warnings,
            }
        except BatchInputError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Không thể dự đoán tệp CSV: {error}")

    stored_result = st.session_state.get("batch_result")
    if stored_result and stored_result["fingerprint"] == batch_fingerprint:
        result_frame = stored_result["results"]
        st.success(f"Đã dự đoán {len(result_frame):,} dòng.")
        for warning in stored_result["warnings"]:
            st.warning(warning)

        st.caption("Cột `SalePrice_pred` là giá dự đoán theo USD.")
        st.caption("Xem trước tối đa 20 dòng; tệp tải xuống có đầy đủ kết quả.")
        st.dataframe(result_frame.head(20), hide_index=True, width="stretch")
        safe_stem = (
            re.sub(
                r"[^A-Za-z0-9_-]+", "_", Path(stored_result["file_name"]).stem
            ).strip("._")
            or "ames"
        )
        csv_output = result_frame.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải kết quả CSV",
            data=csv_output,
            file_name=f"{safe_stem}_predictions.csv",
            mime="text/csv; charset=utf-8",
            key="download_batch_predictions",
        )

with st.expander("Thông tin mô hình và cách dùng"):
    st.write(
        "Pipeline Lasso được chọn bằng 5-fold CV trên train. Tập test độc lập "
        "chỉ được dùng một lần trong notebook 02, Mục 6. Với CSV, app yêu cầu "
        "đúng schema đặc trưng đã dùng khi huấn luyện và báo các giá trị chưa "
        "thấy hoặc nằm ngoài khoảng train."
    )
