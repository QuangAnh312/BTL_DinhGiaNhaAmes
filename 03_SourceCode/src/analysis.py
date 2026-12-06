"""Phân tích phần dư OOF trên train, sai số theo nhóm và các căn sai nhiều.

Truyền cả Pipeline vào oof_predict để tiền xử lý được fit lại trong mỗi fold.
Giá thật và giá dự đoán dùng đơn vị USD; residual = giá thật - giá dự đoán.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from .data import RANDOM_STATE

PRICE_BINS = (0, 100_000, 150_000, 200_000, 300_000, np.inf)


def oof_predict(estimator, X_train, y_train, cv=None):
    """Dự đoán mỗi căn train bằng model chưa học căn đó, giữ nguyên index.

    Mặc định dùng KFold(5, shuffle=True, random_state=42) như notebook 02.
    Pipeline của nhóm đã đổi dự đoán về USD; không gọi expm1 thêm lần nữa.
    """
    if {"Id", "SalePrice"}.intersection(X_train.columns):
        raise ValueError("Remove Id and SalePrice from predictors using load_split().")
    if isinstance(y_train, pd.Series) and not y_train.index.equals(X_train.index):
        raise ValueError("X_train and y_train must have the same index and row order.")
    if cv is None:
        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    predictions = cross_val_predict(
        estimator, X_train, y_train, cv=cv, method="predict"
    )
    return pd.Series(predictions, index=X_train.index, name="predicted_price")


def residual_table(X, y_true, y_pred, ids=None, price_bins=PRICE_BINS):
    """Ghép dự đoán, phần dư USD và nhóm gốc theo đúng thứ tự hàng.

    y_true/y_pred/ids có thể là Series cùng index với X, hoặc mảng cùng thứ tự.
    ids là Id thật của CSV; không suy ra Id bằng index + 1.
    price_range dùng giá thật, các khoảng [trái, phải) theo price_bins.
    Hàm này cũng dùng lại được cho dự đoán cuối khi nhóm tới bước được phép.
    """
    for name, values in (("y_true", y_true), ("y_pred", y_pred), ("ids", ids)):
        if values is None:
            continue
        if len(values) != len(X):
            raise ValueError(f"{name} must have the same number of rows as X.")
        if isinstance(values, pd.Series) and not values.index.equals(X.index):
            raise ValueError(f"{name} must have the same index and row order as X.")

    errors = X[["Neighborhood", "OverallQual"]].copy()
    if ids is not None:
        errors.insert(0, "Id", np.asarray(ids))
    errors["actual_price"] = np.asarray(y_true, dtype=float)
    errors["predicted_price"] = np.asarray(y_pred, dtype=float)
    errors["residual"] = errors["actual_price"] - errors["predicted_price"]
    errors["abs_error"] = errors["residual"].abs()
    errors["price_range"] = pd.cut(errors["actual_price"], bins=price_bins, right=False)
    return errors


def group_errors(errors, group_col):
    """Thống kê theo nhóm; n là số căn, bias dương nghĩa là dự đoán thấp.

    group_col: Neighborhood, OverallQual hoặc price_range.
    Giữ cả nhóm thiếu nhãn nếu có. Xếp MAE giảm dần; nhóm ít căn cần đọc thận trọng.
    """
    summary = errors.groupby(group_col, observed=True, dropna=False).agg(
        n=("residual", "size"),
        actual_mean=("actual_price", "mean"),
        predicted_mean=("predicted_price", "mean"),
        bias=("residual", "mean"),
        mae=("abs_error", "mean"),
        rmse=("residual", lambda values: np.sqrt((values**2).mean())),
    )
    return summary.sort_values("mae", ascending=False, kind="stable")


def worst_predictions(errors, n=20):
    """Lấy n căn sai nhiều nhất theo sai số tuyệt đối USD, giữ Id và dấu phần dư."""
    if n < 1:
        raise ValueError("n must be positive.")
    return (
        errors.sort_values("abs_error", ascending=False, kind="stable").head(n).copy()
    )
