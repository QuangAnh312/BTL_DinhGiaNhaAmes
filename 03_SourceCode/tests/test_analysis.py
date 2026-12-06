"""Kiểm tra OOF không học chính mẫu dự đoán và các bảng sai số không lệch hàng."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.analysis import group_errors, oof_predict, residual_table, worst_predictions


class UnseenOnlyRegressor(RegressorMixin, BaseEstimator):
    """Test double: báo lỗi ngay nếu dự đoán lại dòng từng dùng để fit."""

    def fit(self, X, y):
        self.seen_ = set(X.index)
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        if self.seen_.intersection(X.index):
            raise AssertionError("Prediction used a row seen during fit")
        return np.full(len(X), self.mean_)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {"Neighborhood": ["A", "A", "B"], "OverallQual": [5, 5, 7]},
            index=[12, 5, 90],
        )
        self.y = pd.Series([100_000, 200_000, 300_000], index=self.X.index)
        self.pred = pd.Series([110_000, 180_000, 310_000], index=self.X.index)
        self.ids = pd.Series([400, 21, 809], index=self.X.index)

    def test_oof_excludes_each_predicted_row_and_preserves_order(self):
        X = pd.DataFrame({"value": range(9)}, index=[8, 2, 30, 4, 50, 6, 7, 80, 9])
        y = pd.Series(np.arange(9) * 10_000 + 100_000, index=X.index)
        cv = KFold(n_splits=3, shuffle=True, random_state=42)
        model = Pipeline([("model", UnseenOnlyRegressor())])
        actual = oof_predict(model, X, y, cv=cv)
        expected = np.zeros(len(y))
        for train, validation in cv.split(X):
            expected[validation] = y.iloc[train].mean()
        np.testing.assert_allclose(actual, expected)
        self.assertTrue(actual.index.equals(X.index))
        self.assertFalse(hasattr(model.named_steps["model"], "seen_"))

    def test_target_wrapper_already_returns_original_price_units(self):
        model = TransformedTargetRegressor(
            regressor=DummyRegressor(), func=np.log1p, inverse_func=np.expm1
        )
        cv = KFold(n_splits=3)
        predictions = oof_predict(model, self.X[["OverallQual"]], self.y, cv=cv)
        expected = np.zeros(len(self.y))
        for train, validation in cv.split(self.X):
            expected[validation] = np.expm1(np.log1p(self.y.iloc[train]).mean())
        np.testing.assert_allclose(predictions, expected)

    def test_residuals_ids_and_price_band_boundaries(self):
        original = self.X.copy(deep=True)
        errors = residual_table(self.X, self.y, self.pred, ids=self.ids)
        np.testing.assert_allclose(errors["residual"], [-10_000, 20_000, -10_000])
        np.testing.assert_allclose(errors["abs_error"], [10_000, 20_000, 10_000])
        self.assertEqual(errors["Id"].tolist(), [400, 21, 809])
        self.assertEqual(errors["price_range"].iloc[0].left, 100_000)
        self.assertEqual(errors["price_range"].iloc[2].left, 300_000)
        pd.testing.assert_frame_equal(self.X, original)

    def test_group_metrics_match_hand_calculation_and_keep_missing_group(self):
        errors = residual_table(self.X, self.y, self.pred)
        summary = group_errors(errors, "Neighborhood")
        self.assertEqual(summary.loc["A", "n"], 2)
        self.assertEqual(summary.loc["A", "mae"], 15_000)
        self.assertAlmostEqual(summary.loc["A", "rmse"], np.sqrt(250_000_000))
        self.assertEqual(summary.loc["A", "bias"], 5_000)
        errors.loc[90, "Neighborhood"] = None
        self.assertEqual(group_errors(errors, "Neighborhood")["n"].sum(), 3)

    def test_worst_predictions_use_absolute_error_and_stable_ties(self):
        errors = residual_table(self.X, self.y, self.pred, ids=self.ids)
        worst = worst_predictions(errors, n=2)
        self.assertEqual(worst["Id"].tolist(), [21, 400])

    def test_misaligned_labels_or_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same index and row order"):
            oof_predict(DummyRegressor(), self.X, self.y.iloc[::-1], cv=KFold(3))
        with self.assertRaisesRegex(ValueError, "same index and row order"):
            residual_table(self.X, self.y, self.pred, ids=self.ids.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            residual_table(self.X, self.y, self.pred.iloc[:2])

    def test_target_or_id_cannot_enter_oof_predictors(self):
        for column in ("Id", "SalePrice"):
            with self.assertRaisesRegex(ValueError, "Remove Id and SalePrice"):
                oof_predict(
                    DummyRegressor(),
                    self.X.assign(**{column: self.y}),
                    self.y,
                    cv=KFold(3),
                )


if __name__ == "__main__":
    unittest.main()
