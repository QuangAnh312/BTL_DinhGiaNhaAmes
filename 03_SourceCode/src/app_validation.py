"""Validate CSV input for the Streamlit batch prediction page."""

import csv
import io

import numpy as np
import pandas as pd


class BatchInputError(ValueError):
    """Raised when a batch CSV cannot be passed safely to the model."""


# FeatureAdder runs before the pipeline's general imputers. These inputs must
# be present so derived areas, ages, counts, and flags are not silently built
# by treating an unknown value as zero.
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

# FeatureAdder converts these categorical year/code inputs to integer strings.
# Reject fractions instead of letting int() truncate them without notice.
INTEGER_FEATURES = ("MSSubClass", "MoSold", "YrSold", "YearBuilt", "YearRemodAdd")

STRUCTURE_INDICATORS = (
    (
        "tầng hầm",
        "BsmtQual",
        (
            "TotalBsmtSF",
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF",
            "BsmtFullBath",
            "BsmtHalfBath",
        ),
    ),
    ("gara", "GarageType", ("GarageCars", "GarageArea")),
    ("lò sưởi", "FireplaceQu", ("Fireplaces",)),
)


def _short_list(values, limit=8):
    values = list(values)
    preview = ", ".join(str(value) for value in values[:limit])
    if len(values) > limit:
        preview += f", … (+{len(values) - limit})"
    return preview


def _source_rows(mask, limit=5):
    """Return one-based CSV data row numbers (header is row 1)."""
    return [int(index) + 2 for index in mask[mask].index[:limit]]


def _strip_text(value):
    if isinstance(value, str):
        value = value.strip()
        return value if value else pd.NA
    return value


def validate_batch_csv(payload, profile):
    """Parse and validate a UTF-8 Ames CSV.

    Required model features must be present. Blank feature cells are allowed
    only where feature engineering and the fitted pipeline can handle them;
    inputs used to create derived features are required. ``Id`` is optional and
    retained in the result when present. The target is rejected to prevent
    accidental target leakage into an inference request.

    Returns ``(features, row_labels, warnings)``. ``features`` is ordered to
    match the fitted training schema and ``row_labels`` is either the validated
    Id column or one-based input row numbers.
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
    if not columns or all(not column for column in columns):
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

    # Pandas may normalize duplicate header names while parsing; use the raw,
    # already validated names so schema checks report the actual upload.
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
        column
        for column in FEATURE_ADDER_REQUIRED
        if column in features.columns and features[column].isna().any()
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
        if column not in features.columns:
            continue
        values = features[column]
        fractional = values.notna() & (values % 1 != 0)
        if fractional.any():
            raise BatchInputError(
                f"Cột {column} phải chứa số nguyên; lỗi ở dòng CSV: "
                f"{_short_list(_source_rows(fractional))}."
            )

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

    garage_mismatch = features["GarageCars"].gt(0) != features["GarageArea"].gt(0)
    if garage_mismatch.any():
        raise BatchInputError(
            "GarageCars và GarageArea phải cùng thể hiện có hoặc không có gara; "
            "lỗi ở dòng CSV: "
            f"{_short_list(_source_rows(garage_mismatch))}."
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

    # Missing categorical descriptions mean "no structure" in MissingHandler.
    # Reject rows where measured areas/counts show the structure exists, or a
    # stated structure has a blank numeric field that would be filled with zero.
    for structure_name, category_column, numeric_columns in STRUCTURE_INDICATORS:
        category = features[category_column].astype("string").str.strip().str.casefold()
        category_absent = category.isna() | category.eq("none")
        numeric = features.loc[:, numeric_columns]
        numeric_present = numeric.fillna(0).gt(0).any(axis=1)
        numeric_missing = numeric.isna().any(axis=1)
        contradictory = (category_absent == numeric_present) | (
            ~category_absent & numeric_missing
        )
        if contradictory.any():
            raise BatchInputError(
                f"Thông tin về {structure_name} mâu thuẫn với diện tích/số lượng "
                f"hoặc có ô trống cần kiểm tra ở dòng CSV: "
                f"{_short_list(_source_rows(contradictory))}."
            )

    # Catch impossible chronological combinations after required years are known.
    if {"YearBuilt", "YearRemodAdd", "YrSold"} <= set(features.columns):
        invalid_years = (
            (features["YearBuilt"] > features["YrSold"])
            | (features["YearRemodAdd"] < features["YearBuilt"])
            | (features["YearRemodAdd"] > features["YrSold"])
        ).fillna(False)
        if invalid_years.any():
            raise BatchInputError(
                "Năm xây, năm sửa và năm bán không theo thứ tự hợp lý ở dòng CSV: "
                f"{_short_list(_source_rows(invalid_years))}."
            )

    missing_count = int(features.isna().sum().sum())
    if missing_count:
        warnings.append(
            f"Có {missing_count:,} ô đặc trưng bị thiếu; Pipeline sẽ xử lý theo "
            "quy tắc đã fit trên train."
        )

    return features, row_labels, warnings
