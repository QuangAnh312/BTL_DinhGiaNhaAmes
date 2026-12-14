"""Kiểm thử predict.py và train/train_demo.py với mô hình cuối (Lasso đã tuning).

Bao phủ các ca bắt buộc:
- Khớp hoàn toàn kết quả tập test của notebook 02 Mục 6 khi train lại.
- Đầu vào DataFrame, dict đơn lẻ, list các dict, DataFrame rỗng.
- Thiếu cột, thừa cột lạ, đầu vào sai schema/kiểu dữ liệu.
- Nhãn phân loại lạ chưa từng gặp trong train.
- Giá trị NaN / pd.NA, cả cột toàn NaN, chuỗi "None" khi đọc từ CSV.
- Chạy thực tế CLI predict.py với tệp CSV (có/không có Id, SalePrice).
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)

SOURCE_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from predict import DEFAULT_MODEL_PATH, predict  # noqa: E402
from src.data import RAW_PATH, load_raw, load_split  # noqa: E402
from train.train_demo import train_final_model  # noqa: E402


class PredictAndTrainFinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RAW_PATH.exists():
            raise unittest.SkipTest("Thiếu data/raw/train.csv để chạy kiểm thử")
        cls.df_raw = load_raw()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = load_split()

    def test_01_train_demo_matches_notebook02_section6_metrics(self):
        """train_demo.py xuất mô hình có kết quả test trùng với notebook 02 Mục 6."""
        final_model, n_before, n_after, n_test = train_final_model(RAW_PATH)
        self.assertEqual(n_before, 1168)
        self.assertEqual(n_after, 1165)
        self.assertEqual(n_test, 292)

        saved_model = joblib.load(DEFAULT_MODEL_PATH)
        pred_refit = final_model.predict(self.X_test)
        pred_saved = saved_model.predict(self.X_test)
        np.testing.assert_allclose(pred_refit, pred_saved, rtol=1e-7)

        rmse = root_mean_squared_error(self.y_test, pred_refit)
        mae = mean_absolute_error(self.y_test, pred_refit)
        r2 = r2_score(self.y_test, pred_refit)
        rmsle = root_mean_squared_log_error(self.y_test, pred_refit)

        self.assertAlmostEqual(rmse, 21865.8125, places=2)
        self.assertAlmostEqual(mae, 13962.5006, places=2)
        self.assertAlmostEqual(r2, 0.9377, places=4)
        self.assertAlmostEqual(rmsle, 0.1282, places=4)

    def test_02_predict_dataframe_dict_and_list(self):
        """Hỗ trợ DataFrame, dict đơn lẻ, list các dict và giữ đúng index."""
        sample_df = self.X_test.iloc[:3].copy()
        preds_df = predict(sample_df)

        self.assertEqual(preds_df.name, "SalePrice_pred")
        self.assertTrue(preds_df.index.equals(sample_df.index))
        self.assertTrue(np.isfinite(preds_df).all())
        self.assertTrue((preds_df > 0).all())

        single_dict = sample_df.iloc[0].to_dict()
        pred_dict = predict(single_dict)
        self.assertEqual(len(pred_dict), 1)
        self.assertAlmostEqual(pred_dict.iloc[0], preds_df.iloc[0], places=6)

        list_dicts = sample_df.to_dict(orient="records")
        preds_list = predict(list_dicts)
        np.testing.assert_allclose(preds_list.values, preds_df.values, rtol=1e-9)

    def test_03_predict_handles_missing_and_extra_columns(self):
        """Không lỗi khi thiếu một số cột hoặc có cột dư thừa."""
        partial_df = self.X_test.iloc[:4].drop(
            columns=["PoolQC", "Neighborhood", "LotArea", "Fence", "Electrical"]
        )
        preds_partial = predict(partial_df)
        self.assertEqual(len(preds_partial), 4)
        self.assertTrue(np.isfinite(preds_partial).all())
        self.assertTrue((preds_partial > 0).all())

        # Thiếu hầu hết cột (chỉ truyền 2 đặc trưng chính dạng dict)
        minimal_dict = {"OverallQual": 7, "GrLivArea": 1800, "YearBuilt": 2005}
        pred_min = predict(minimal_dict)
        self.assertEqual(len(pred_min), 1)
        self.assertTrue(np.isfinite(pred_min.iloc[0]) and pred_min.iloc[0] > 0)

        # Thừa cột lạ không thuộc Ames schema
        extra_df = self.X_test.iloc[:2].copy()
        extra_df["UnknownExtraCol"] = 999
        preds_extra = predict(extra_df)
        preds_base = predict(self.X_test.iloc[:2])
        np.testing.assert_allclose(preds_extra.values, preds_base.values, rtol=1e-9)

    def test_04_predict_handles_unknown_labels(self):
        """Xử lý an toàn các nhãn phân loại lạ chưa gặp trong tập train."""
        weird_df = self.X_test.iloc[:3].copy()
        weird_df["Neighborhood"] = ["KhuLa_ABC", "KhuLa_XYZ", "CollgCr"]
        weird_df["MSZoning"] = ["Z99", "UnknownZone", "RL"]
        weird_df["KitchenQual"] = ["SuperEx", "TA", "Gd"]
        weird_df["MSSubClass"] = [999, 20, 60]
        weird_df["BsmtFinType1"] = ["UnknownFin", "GLQ", "Unf"]

        preds = predict(weird_df)
        self.assertEqual(len(preds), 3)
        self.assertTrue(np.isfinite(preds).all())
        self.assertTrue((preds > 0).all())

    def test_05_predict_handles_nan_and_all_nan_columns(self):
        """Xử lý an toàn NaN, pd.NA và cột toàn NaN (trên Pandas 3.x)."""
        nan_df = self.X_test.iloc[:3].copy()
        nan_df["LotFrontage"] = [np.nan, np.nan, np.nan]
        nan_df["Neighborhood"] = ["KhuChuaGap", "CollgCr", np.nan]
        nan_df["Electrical"] = [np.nan, np.nan, np.nan]
        nan_df["BsmtExposure"] = [np.nan, np.nan, np.nan]
        nan_df["BsmtFinType2"] = [np.nan, np.nan, np.nan]
        nan_df["BsmtQual"] = [np.nan, "Gd", np.nan]
        nan_df["GarageYrBlt"] = [np.nan, np.nan, np.nan]
        nan_df["YearBuilt"] = [np.nan, 2000, 1995]
        nan_df["MasVnrType"] = pd.Series([pd.NA, pd.NA, "BrkFace"], index=nan_df.index)

        preds = predict(nan_df)
        self.assertEqual(len(preds), 3)
        self.assertTrue(np.isfinite(preds).all())
        self.assertTrue((preds > 0).all())

    def test_06_predict_empty_and_invalid_inputs(self):
        """Xử lý đầu vào rỗng hoặc không hợp lệ đúng quy chuẩn."""
        empty_df = self.X_test.iloc[:0].copy()
        res_empty = predict(empty_df)
        self.assertEqual(len(res_empty), 0)

        self.assertEqual(len(predict([])), 0)

        with self.assertRaises(ValueError):
            predict({})

        with self.assertRaises(ValueError):
            predict({"InvalidCol": 123})

        with self.assertRaises(TypeError):
            predict(12345)

    def test_07_cli_csv_preserves_none_strings_and_missing_cols(self):
        """Chạy CLI predict.py với CSV chứa chuỗi 'None', giữ đúng giá trị dự đoán."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_csv = tmp / "input_sample.csv"
            out_csv = tmp / "out_preds.csv"

            # Chọn dòng có MasVnrType == "None" để kiểm tra không bị biến thành NaN
            subset_raw = self.df_raw.iloc[:15].copy()
            self.assertTrue((subset_raw["MasVnrType"] == "None").any())
            subset_raw.to_csv(in_csv, index=False)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SOURCE_DIR / "predict.py"),
                    "--input",
                    str(in_csv),
                    "--output",
                    str(out_csv),
                ],
                cwd=str(SOURCE_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Đã lưu 15 kết quả dự đoán", proc.stdout)
            self.assertTrue(out_csv.exists())

            out_df = pd.read_csv(out_csv)
            self.assertEqual(list(out_df.columns), ["Id", "SalePrice_pred"])
            self.assertEqual(out_df["Id"].tolist(), subset_raw["Id"].tolist())

            expected = predict(subset_raw).round(2)
            np.testing.assert_allclose(out_df["SalePrice_pred"], expected.values)

            # Kiểm tra thêm CSV thiếu Id, thiếu SalePrice và thiếu vài cột
            in_partial = tmp / "input_partial.csv"
            out_partial = tmp / "out_partial.csv"
            subset_raw.drop(columns=["Id", "SalePrice", "PoolQC", "Fence"]).to_csv(
                in_partial, index=False
            )
            subprocess.run(
                [
                    sys.executable,
                    str(SOURCE_DIR / "predict.py"),
                    "--input",
                    str(in_partial),
                    "--output",
                    str(out_partial),
                ],
                cwd=str(SOURCE_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            partial_out_df = pd.read_csv(out_partial)
            self.assertEqual(list(partial_out_df.columns), ["SalePrice_pred"])
            self.assertEqual(len(partial_out_df), 15)


if __name__ == "__main__":
    unittest.main()
