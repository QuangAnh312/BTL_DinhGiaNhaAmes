"""Kiểm tra CSV Ames trước khi gửi dữ liệu vào mô hình."""

import csv
import io

import numpy as np
import pandas as pd


class BatchInputError(ValueError):
    """Lỗi đầu vào khiến không thể dự đoán an toàn."""


# FeatureAdder chạy trước bước điền khuyết chung. Thiếu các cột này sẽ bị hiểu
# nhầm thành 0 khi tính diện tích, tuổi nhà, số lượng và cờ tiện ích.
FEATURE_ADDER_REQUIRED = (
    "1stFlrSF",
    "2ndFlrSF",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
    "FullBath",
    "HalfBath",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "WoodDeckSF",
    "PoolArea",
    "Fireplaces",
)

# Các mã và năm này phải nguyên; FeatureAdder chuyển mã phân loại sang chuỗi
# nguyên, nên cần chặn số lẻ trước khi bị cắt phần thập phân.
INTEGER_FEATURES = ("MSSubClass", "MoSold", "YrSold", "YearBuilt", "YearRemodAdd")


def _short_list(values, limit=8):
    values = list(values)
    preview = ", ".join(str(value) for value in values[:limit])
    if len(values) > limit:
        preview += f", … (+{len(values) - limit})"
    return preview


def _source_rows(mask, limit=5):
    """Đổi chỉ số dòng DataFrame thành số dòng CSV (tiêu đề là dòng 1)."""
    return [int(index) + 2 for index in mask[mask].index[:limit]]


def _strip_text(value):
    if isinstance(value, str):
        value = value.strip()
        return value if value else pd.NA
    return value


def validate_batch_csv(payload, profile):
    """Đọc và kiểm tra CSV UTF-8 theo schema train.

    Chặn sai schema, kiểu dữ liệu và các tổ hợp năm không thể có. Cảnh báo
    giá trị ngoài miền train hoặc năm sửa sau năm bán. Chỉ cho phép ô trống ở
    cột mà pipeline đã có quy tắc điền khuyết; các đầu vào tạo đặc trưng phải có.
    ``Id`` không bắt buộc và được giữ làm nhãn kết quả khi có. ``SalePrice`` bị
    từ chối để tránh đưa nhãn thật vào dữ liệu dự đoán.

    Trả về ``(features, row_labels, warnings)``; đặc trưng đã xếp theo đúng
    thứ tự train, nhãn dòng là ``Id`` hoặc số thứ tự từ 1.
    """
    if not isinstance(payload, bytes) or not payload.strip():
        raise BatchInputError("Tệp CSV đang trống hoặc không đọc được.")

    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise BatchInputError(
            "Không đọc được mã hóa tệp. Hãy lưu CSV ở định dạng UTF-8 rồi tải lại."
        ) from error

    try:
        header = next(csv.reader(io.StringIO(text)))
    except StopIteration as error:
        raise BatchInputError("CSV chưa có hàng tiêu đề.") from error
    except csv.Error as error:
        raise BatchInputError(f"Không đọc được hàng tiêu đề CSV: {error}") from error

    columns = [str(column).strip() for column in header]
    if not columns:
        raise BatchInputError("CSV chưa có tên cột.")
    blank_columns = [str(index + 1) for index, name in enumerate(columns) if not name]
    if blank_columns:
        raise BatchInputError(
            "Tên cột không được để trống (vị trí: " f"{_short_list(blank_columns)})."
        )

    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    if duplicates:
        raise BatchInputError(f"CSV có tên cột bị lặp: {_short_list(duplicates)}.")

    try:
        frame = pd.read_csv(
            io.BytesIO(payload),
            keep_default_na=False,
            na_values=["NA", ""],
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        raise BatchInputError(f"Không phân tích được CSV: {error}") from error

    # Pandas tự đổi tên tiêu đề trùng; khôi phục tiêu đề gốc đã kiểm tra để
    # báo đúng schema mà người dùng tải lên.
    frame.columns = columns
    if frame.empty:
        raise BatchInputError("CSV chỉ có tiêu đề, chưa có dòng dữ liệu để dự đoán.")

    if "SalePrice" in frame.columns:
        raise BatchInputError(
            "CSV đầu vào không được có cột SalePrice. Hãy bỏ nhãn mục tiêu trước "
            "khi gửi dữ liệu cần dự đoán."
        )

    feature_columns = list(profile["feature_columns"])
    required = set(feature_columns)
    supplied_features = set(frame.columns) - {"Id"}
    missing = sorted(required - supplied_features)
    unexpected = sorted(supplied_features - required)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"thiếu cột: {_short_list(missing)}")
        if unexpected:
            details.append(f"cột không thuộc schema: {_short_list(unexpected)}")
        raise BatchInputError(
            "Schema CSV chưa khớp với dữ liệu Ames ("
            + "; ".join(details)
            + "). Dùng đủ các cột đặc trưng trong train.csv, có thể giữ hoặc bỏ Id."
        )

    if "Id" in frame.columns:
        ids = pd.to_numeric(frame["Id"], errors="coerce")
        id_bounds = np.iinfo(np.int64)
        invalid_ids = (
            ids.isna()
            | ~np.isfinite(ids)
            | (ids % 1 != 0)
            | (ids <= 0)
            | (ids > id_bounds.max)
        )
        if invalid_ids.any():
            raise BatchInputError(
                "Cột Id phải chứa số nguyên dương hợp lệ; lỗi ở dòng CSV: "
                f"{_short_list(_source_rows(invalid_ids))}."
            )
        ids = ids.astype("int64")
        duplicate_ids = ids.duplicated(keep=False)
        if duplicate_ids.any():
            repeated = sorted(ids[duplicate_ids].unique().tolist())
            raise BatchInputError(f"Cột Id có giá trị lặp: {_short_list(repeated)}.")
        row_labels = ids.rename("Id")
    else:
        row_labels = pd.Series(np.arange(1, len(frame) + 1), name="Row", dtype="int64")

    features = frame.loc[:, feature_columns].copy()
    warnings = []

    for column in profile["numeric_columns"]:
        raw = features[column].map(_strip_text)
        numeric = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & numeric.isna()
        if invalid.any():
            raise BatchInputError(
                f"Cột số {column} có giá trị không phải số ở dòng CSV: "
                f"{_short_list(_source_rows(invalid))}."
            )
        non_finite = numeric.notna() & ~np.isfinite(numeric)
        if non_finite.any():
            raise BatchInputError(
                f"Cột {column} có giá trị vô hạn ở dòng CSV: "
                f"{_short_list(_source_rows(non_finite))}."
            )
        lower, upper = profile["numeric_ranges"].get(column, (None, None))
        if lower is not None and lower >= 0:
            negative = numeric < 0
            if negative.any():
                raise BatchInputError(
                    f"Cột {column} không nhận giá trị âm; lỗi ở dòng CSV: "
                    f"{_short_list(_source_rows(negative))}."
                )
        if lower is not None and upper is not None:
            outside = numeric.notna() & ((numeric < lower) | (numeric > upper))
            count = int(outside.sum())
            if count:
                warnings.append(
                    f"{column}: {count} giá trị nằm ngoài khoảng đã thấy trong "
                    f"train [{lower:g}, {upper:g}]; dự đoán tại vùng này là ngoại suy."
                )
        features[column] = numeric

    missing_derived = [
        column for column in FEATURE_ADDER_REQUIRED if features[column].isna().any()
    ]
    if missing_derived:
        affected_rows = _source_rows(
            features.loc[:, missing_derived].isna().any(axis=1), limit=8
        )
        raise BatchInputError(
            "Các cột dùng để tạo đặc trưng không được để trống: "
            f"{_short_list(missing_derived)}. Dòng CSV bị ảnh hưởng: "
            f"{_short_list(affected_rows)}."
        )

    for column in INTEGER_FEATURES:
        values = features[column]
        fractional = values.notna() & (values % 1 != 0)
        if fractional.any():
            raise BatchInputError(
                f"Cột {column} phải chứa số nguyên; lỗi ở dòng CSV: "
                f"{_short_list(_source_rows(fractional))}."
            )

    # Tổng diện tích ở phải bao gồm ít nhất tầng 1.
    area_order = (
        features["GrLivArea"].notna()
        & features["1stFlrSF"].notna()
        & (features["GrLivArea"] < features["1stFlrSF"])
    )
    if area_order.any():
        raise BatchInputError(
            "GrLivArea không thể nhỏ hơn 1stFlrSF ở dòng CSV: "
            f"{_short_list(_source_rows(area_order))}."
        )

    for column in profile["categorical_columns"]:
        values = features[column].map(_strip_text)
        features[column] = values

        known = set(profile["category_options"].get(column, ()))
        supplied = set(values.dropna().astype(str).unique())
        unknown = sorted(supplied - known)
        if unknown:
            warnings.append(
                f"{column}: có giá trị phân loại chưa xuất hiện trong train "
                f"({_short_list(unknown)}); bộ mã hóa sẽ không tạo tín hiệu riêng "
                "cho giá trị này."
            )

    # Năm xây sau năm bán hoặc năm sửa trước năm xây là bất khả thi. Năm sửa sau
    # năm bán vẫn có trong dữ liệu Ames, nên chỉ cảnh báo để tiếp tục cả tệp.
    future_remodel = features["YearRemodAdd"] > features["YrSold"]
    if future_remodel.any():
        row_values = (
            row_labels[future_remodel].tolist()
            if row_labels.name == "Id"
            else _source_rows(future_remodel)
        )
        row_label = "Id" if row_labels.name == "Id" else "dòng CSV"
        warnings.append(
            f"YearRemodAdd > YrSold tại {row_label}: "
            f"{_short_list(row_values)}; vẫn tiếp tục dự đoán."
        )

    invalid_years = (
        (features["YearBuilt"] > features["YrSold"])
        | (features["YearRemodAdd"] < features["YearBuilt"])
    ).fillna(False)
    if invalid_years.any():
        raise BatchInputError(
            "Năm xây không thể sau năm bán hoặc năm sửa trước năm xây; "
            f"lỗi ở dòng CSV: {_short_list(_source_rows(invalid_years))}."
        )

    missing_count = int(features.isna().sum().sum())
    if missing_count:
        warnings.append(
            f"Có {missing_count:,} ô đặc trưng bị thiếu; Pipeline sẽ xử lý theo "
            "quy tắc đã fit trên train."
        )

    return features, row_labels, warnings
