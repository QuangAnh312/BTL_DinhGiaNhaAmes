"""Chạy phân tích OOF của Lasso hiện tại, chỉ dùng train, không ghi mô hình.

Chạy từ 03_SourceCode: python train/analyze_oof.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold

SOURCE_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from src.analysis import (  # noqa: E402
    group_errors,
    oof_predict,
    residual_table,
    worst_predictions,
)
from src.data import (  # noqa: E402
    RANDOM_STATE,
    ROOT,
    load_raw,
    load_split,
    remove_outliers,
)
from src.pipeline import build_pipeline, get_models  # noqa: E402

OUTPUT_DIR = ROOT.parent / "01_Report" / "ket_qua_phan_tich" / "OOF_Lasso"


def main():
    X_train, _, y_train, _ = load_split()
    n_before = len(X_train)
    X_train, y_train = remove_outliers(X_train, y_train)
    # Index được load_split và remove_outliers giữ nguyên để tra đúng Id thật.
    ids = load_raw().loc[X_train.index, "Id"]
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lasso = get_models()["Lasso"]
    print(f"OOF Lasso: {len(X_train)} train rows; 5 folds; test not evaluated.")
    y_oof = oof_predict(build_pipeline(lasso), X_train, y_train, cv=cv)
    errors = residual_table(X_train, y_train, y_oof, ids=ids)

    metrics = pd.DataFrame(
        [
            {
                "model": "Lasso",
                "n_train": len(X_train),
                "outliers_removed": n_before - len(X_train),
                "n_splits": cv.n_splits,
                "random_state": RANDOM_STATE,
                "alpha": lasso.alpha,
                "rmse": root_mean_squared_error(y_train, y_oof),
                "mae": mean_absolute_error(y_train, y_oof),
                "r2": r2_score(y_train, y_oof),
                "rmsle": root_mean_squared_log_error(y_train, y_oof),
            }
        ]
    )
    # Tính điểm từng fold từ OOF đã có; không huấn luyện thêm mô hình.
    fold_rows = []
    for fold, (_, validation) in enumerate(cv.split(X_train), 1):
        fold_rows.append(
            {
                "fold": fold,
                "n_validation": len(validation),
                "rmsle": root_mean_squared_log_error(
                    y_train.iloc[validation], y_oof.iloc[validation]
                ),
            }
        )
    fold_scores = pd.DataFrame(fold_rows)
    metrics["rmsle_cv_mean"] = fold_scores["rmsle"].mean()
    metrics["rmsle_cv_std"] = fold_scores["rmsle"].std(ddof=0)
    tables = {
        "du_doan_oof.csv": errors,
        "sai_so_neighborhood.csv": group_errors(errors, "Neighborhood").reset_index(),
        "sai_so_overallqual.csv": group_errors(errors, "OverallQual").reset_index(),
        "sai_so_khoang_gia.csv": group_errors(errors, "price_range").reset_index(),
        "top20_sai_nhieu.csv": worst_predictions(errors),
        "chi_so_oof.csv": metrics,
        "rmsle_theo_fold.csv": fold_scores,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(errors["predicted_price"], errors["residual"], alpha=0.45, s=18)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set(
        title="Lasso - out-of-fold trên train (5 folds)",
        xlabel="Giá dự đoán OOF (USD)",
        ylabel="Phần dư: giá thật - dự đoán (USD)",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phan_du_oof.png", dpi=160)
    plt.close(fig)
    print(metrics.round(4).to_string(index=False))
    print(f"Saved OOF analysis to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
