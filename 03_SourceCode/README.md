# Mã nguồn – Dự đoán giá nhà Ames Housing (BTL Học máy 608807 - 69CS1)

Hệ thống pipeline học máy hoàn chỉnh cho bài toán định giá bất động sản Ames Housing, tuân thủ nguyên tắc **chống rò rỉ dữ liệu (No Data Leakage)** tuyệt đối trong Cross-Validation và hỗ trợ đóng gói mô hình scikit-learn sang `.joblib` để suy luận độc lập.

---

## 1. Cấu trúc thư mục

```text
03_SourceCode/
├── data/
│   ├── raw/
│   │   └── train.csv                       # Dữ liệu gốc Kaggle (1460 dòng x 81 cột)
│   └── processed/
│       └── test_ids.csv                    # 292 Id tập test cố định dùng chung cho nhóm
├── models/
│   └── best_model.joblib                   # Pipeline tối ưu đã huấn luyện (Lasso)
├── train/
│   ├── train_demo.py                       # Fit lại Lasso đã tuning và xuất best_model.joblib
│   └── analyze_oof.py                      # Phân tích OOF Lasso trên train, không đánh giá test
├── tests/
│   ├── test_analysis.py                    # Kiểm thử OOF và sai số theo nhóm
│   └── test_predict.py                     # Kiểm thử predict.py (CSV, dict, thiếu cột, nhãn lạ, NaN)
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb          # Khám phá dữ liệu và tiền xử lý (Tuấn Anh)
│   ├── 02_Modeling_Evaluation.ipynb        # Đánh giá mô hình & 5-Fold CV (Hinh)
│   └── drafts/                             # Bản nháp thử nghiệm đặc trưng
├── src/
│   ├── __init__.py                         # Export module dùng chung
│   ├── data.py                             # Hàm nạp, chia train/test cố định, remove_outliers()
│   ├── analysis.py                         # Dự đoán OOF, phần dư, sai số theo nhóm, top sai nhiều
│   ├── transformers.py                     # MissingHandler, OrdinalMapper, FeatureAdder
│   ├── pipeline.py                         # build_pipeline(), build_preprocessor(), get_models()
│   ├── app_validation.py                   # Kiểm tra schema và giá trị CSV đầu vào cho app
│   └── plots.py                            # plot_model_evaluation() vẽ biểu đồ 4 góc
├── app/
│   └── app.py                              # Demo Webapp Streamlit
├── predict.py                              # CLI & hàm suy luận cho dữ liệu CSV mới
├── .flake8                                 # Cấu hình kiểm tra chuẩn PEP8
└── requirements.txt                        # Danh sách thư viện cần thiết
```

*Tài liệu kỹ thuật và biên bản họp được lưu trữ tại thư mục `docs/` ở gốc dự án (ví dụ: `docs/Demo.md`, `docs/Bien_ban_hop_25_11.md`).*

---

## 2. Kiến trúc Pipeline 5 bước

Toàn bộ quá trình tiền xử lý và học máy được tích hợp trong một đối tượng `TransformedTargetRegressor(Pipeline)`:

1. **`MissingHandler`**:
   - **Nhóm A (NA = "None" / 0)**: 15 cột phân loại (`PoolQC`, `GarageType`, `BsmtQual`, `BsmtFinType1/2`...) điền `"None"`; 9 cột số tương ứng (`GarageArea`, `TotalBsmtSF`...) điền `0`. `GarageYrBlt` điền bằng `YearBuilt`.
   - **Nhóm B (Khuyết thật)**: `LotFrontage` điền median theo từng khu `Neighborhood` (học từ fold train; khu lạ fallback về median chung). `Electrical`, `BsmtExposure`, `BsmtFinType2` điền mode học từ fold train (riêng tầng hầm chỉ điền mode khi nhà có tầng hầm).
2. **`OrdinalMapper`** (bước `"ordinal"`, dùng `"passthrough"` khi `ordinal=False` để phục vụ tuning):
   - Mã hóa thứ bậc **12 cột** chất lượng (`ExterQual`, `ExterCond`, `BsmtQual`, `BsmtCond`, `HeatingQC`, `KitchenQual`, `FireplaceQu`, `GarageQual`, `GarageCond`, `BsmtExposure`, `GarageFinish`, `CentralAir`).
   - `BsmtFinType1` và `BsmtFinType2` giữ nguyên dạng chuỗi để đi vào nhánh One-Hot Encoding.
3. **`FeatureAdder` (Feature Engineering)**:
   - Tạo các cột tổng hợp: `TotalSF`, `HouseAge` (kẹp $\ge 0$), `RemodAge`, `TotalBath`, `TotalPorchSF`.
   - Cờ nhị phân: `HasPool`, `Has2ndFloor`, `HasGarage`, `HasFireplace`.
   - Ép kiểu phân loại cho cột số nhãn: `MSSubClass`, `MoSold`, `YrSold`.
   - Bỏ cột `PoolQC` sau khi tạo `HasPool` (vì 1.453/1.460 căn không có hồ bơi).
4. **`ColumnTransformer`** (3 nhánh theo thứ tự `num`, `cat`, `log`):
   - **Nhánh `num`** (các cột số trừ `SKEWED_COLS`): `SimpleImputer(median)` $\to$ `StandardScaler()`.
   - **Nhánh `cat`** (các cột phân loại, bao gồm `BsmtFinType1/2`): `SimpleImputer("None")` $\to$ `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)`.
   - **Nhánh `log`** (8 biến lệch phải `SKEWED_COLS`: `LotArea`, `GrLivArea`, `1stFlrSF`, `LotFrontage`, `OpenPorchSF`, `MasVnrArea`, `WoodDeckSF`, `2ndFlrSF`): `SimpleImputer(median)` $\to$ `FunctionTransformer(np.log1p, feature_names_out="one-to-one")` $\to$ `StandardScaler()`.
5. **Mô hình hồi quy** (`Dummy`, `Ridge`, `Lasso`, `KNN`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`) được bọc trong `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` để tối ưu chuẩn độ đo RMSLE và tự động chuyển về đơn vị USD khi dự đoán.

---

## 3. Cài đặt môi trường

```bash
# Khởi tạo môi trường ảo Python
python3 -m venv .venv
source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

---

## 4. Hướng dẫn sử dụng

### 4.1. Huấn luyện mô hình cuối (`train/train_demo.py`)

Notebook 02 thực hiện so sánh 7 mô hình, tuning bằng CV và chọn Lasso với
`alpha=0.0006812920690579608`, `ordinal=False`. Script này fit lại đúng cấu hình
đã chọn trên train cố định (sau khi bỏ 3 ngoại lai) rồi ghi
`models/best_model.joblib`. Script không chọn lại tham số và không chấm điểm
trên test, nên không thể vô tình thay kết quả đánh giá test của Mục 6.

```bash
# Chạy từ 03_SourceCode; dùng đúng tham số đã chốt ở notebook 02 Mục 4–6
python train/train_demo.py
```

### 4.2. Demo Streamlit (`app/app.py`)

Từ `03_SourceCode`, chạy:

```bash
streamlit run app/app.py
```

App có hai tab:

- **Ước tính một căn:** nhập 15 đặc trưng chính. Các cột còn lại lấy trung vị/mode
  chỉ từ train split cố định sau bước lọc ngoại lai; app gọi `predict()` trong
  `predict.py` và hiển thị giá USD.
- **Dự đoán hàng loạt:** tải CSV UTF-8 có đủ 79 đặc trưng theo schema của
  `train.csv`; `Id` được phép có hoặc không. App kiểm tra tiêu đề trống/trùng,
  cột thiếu/thừa, không nhận `SalePrice`, kiểm tra `Id` nguyên dương và duy nhất,
  giá trị số hữu hạn/không âm, số nguyên ở các mã/năm, thứ tự năm xây/sửa và
  diện tích ở không nhỏ hơn tầng 1. Trường hợp `YearRemodAdd > YrSold` được cảnh
  báo nhưng vẫn dự đoán. Ô thiếu ở các trường pipeline xử lý được phép; các đầu
  vào cần cho feature engineering phải có giá trị. Giá trị phân loại chưa thấy và
  giá trị số ngoài khoảng train được cảnh báo để người dùng cân nhắc trước khi
  dùng kết quả.

Kết quả CSV giữ `Id` (hoặc tạo cột `Row` nếu tệp không có Id), thêm
`SalePrice_pred` theo USD và có nút tải xuống. Bảng xem trước hiển thị tối đa 20
dòng. App cần `data/raw/train.csv`, `data/processed/test_ids.csv` và
`models/best_model.joblib`.

### 4.3. Dự đoán hàng loạt từ CSV

Tệp phải có đúng các đặc trưng mô hình đã thấy khi huấn luyện; có thể sắp cột
theo thứ tự bất kỳ. App tự xếp lại theo schema chuẩn. Nếu thiếu hẳn một đặc trưng,
có cột lạ hoặc chứa `SalePrice`, app dừng và nêu lỗi để tránh dự đoán dựa trên
một dòng mặc định không đầy đủ. Ô thiếu ở trường pipeline xử lý an toàn được cho
phép. Riêng các đầu vào dùng để tạo tổng diện tích, tuổi nhà, số phòng tắm,
diện tích hiên/sân và cờ tiện ích phải có giá trị: `1stFlrSF`, `2ndFlrSF`,
`YearBuilt`, `YearRemodAdd`, `YrSold`, `FullBath`, `HalfBath`, `OpenPorchSF`,
`EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `WoodDeckSF`, `PoolArea`,
`Fireplaces`. Các cột mã/năm `MSSubClass`, `MoSold`, `YrSold`, `YearBuilt`,
`YearRemodAdd` phải là số nguyên. Dòng CSV có Id lặp, Id không phải số nguyên dương,
số không hợp lệ, giá trị âm, năm xây sau năm bán hoặc năm sửa trước năm xây cũng
bị từ chối. Năm sửa sau năm bán chỉ được cảnh báo; các dòng vẫn được dự đoán.

Chạy từ `03_SourceCode`:

```bash
streamlit run app/app.py
```

Tại tab **Dự đoán hàng loạt từ CSV**, tải tệp, chọn **Kiểm tra và dự đoán CSV**,
xem các cảnh báo và phần xem trước, rồi chọn **Tải kết quả CSV**. Kết quả được
ghi ở UTF-8 có BOM để mở thuận tiện trong Excel.

### 4.4. Khám phá và đánh giá trên Notebook (`notebooks/02_Modeling_Evaluation.ipynb`)

Mở notebook `notebooks/02_Modeling_Evaluation.ipynb` để theo dõi chi tiết:
- Sơ đồ Pipeline 5 bước (kèm 3 nhánh `num`, `cat`, `log`).
- Bảng kết quả 5-Fold Cross Validation định lượng trên tập train sạch (1.165 dòng).
- Bảng đối chứng giữa `OrdinalMapper` và `"passthrough"` (One-Hot Encoding).
- Nhận xét chi tiết phục vụ viết báo cáo kỹ thuật.

### 4.5. Suy luận dữ liệu mới (`predict.py`)

Chạy dự đoán giá nhà từ file CSV thô (kết quả lưu vào file CSV chỉ định):

```bash
# Dự đoán cho tập dữ liệu bất kỳ
python predict.py --input data/raw/train.csv --output predictions.csv
```

Sử dụng trong mã Python / Notebook / Streamlit:

```python
import pandas as pd
from predict import predict

df = pd.read_csv("data/raw/train.csv", keep_default_na=False, na_values=["NA", ""])
predictions = predict(df)  # Trả về pd.Series giá nhà USD
print(predictions.head())
```

### 4.6. Phân tích sai số OOF trên train (`train/analyze_oof.py`)

Từ `03_SourceCode`, chạy:

```bash
python train/analyze_oof.py
```

Script dùng `load_split()` và lọc ngoại lai giống notebook 02, sau đó chạy
`cross_val_predict` với **toàn bộ Pipeline Lasso**, `KFold(5, shuffle=True,
random_state=42)`. Mỗi căn train được dự đoán bởi mô hình không fit trên căn đó;
imputer, encoder và scaler được fit riêng trong từng fold. Dự đoán đã ở thang USD
nhờ `TransformedTargetRegressor`.

Kết quả được ghi vào `01_Report/HoangAnh/OOF_Lasso/`: dự đoán và phần dư theo Id,
sai số theo `Neighborhood`, `OverallQual`, khoảng giá thật, top 20 sai số tuyệt đối,
chỉ số OOF, RMSLE từng fold và biểu đồ phần dư. Không đánh giá test hoặc ghi đè
`best_model.joblib`.

Các hàm dùng chung trong `src.analysis`:

```python
from src.analysis import oof_predict, residual_table, group_errors, worst_predictions

y_oof = oof_predict(pipeline, X_train, y_train)
errors = residual_table(X_train, y_train, y_oof, ids=ids)
by_neighborhood = group_errors(errors, "Neighborhood")
by_quality = group_errors(errors, "OverallQual")
by_price = group_errors(errors, "price_range")
top20 = worst_predictions(errors, n=20)
```

`pipeline` là Pipeline đầy đủ của nhóm; `X_train`, `y_train` và `ids` cần cùng thứ
tự/index sau khi lọc ngoại lai. Cách chuẩn bị dữ liệu, mô tả cột và kết quả lần chạy
nằm trong [tài liệu bàn giao OOF](../01_Report/HoangAnh/Phan_tich_OOF_Lasso.md).

Kiểm thử tự động phần phân tích (`test_analysis.py`) và suy luận (`test_predict.py`) từ `03_SourceCode`:

```bash
python -m unittest discover -s tests -v
```

### 4.5. Phân tích mô hình cuối trong notebook 02 Mục 7

Mục 7 dùng `final_model` và `y_pred_test` của Mục 6 để giải thích mô hình đã chốt:

- `lasso_coefficients(final_model)` ghép hệ số với đúng tên cột sau tiền xử lý,
  tách hệ số khác 0 và bằng 0. Hệ số ở thang `log1p(SalePrice)`, không phải USD.
- `permutation_errors(final_model, X_test, y_test)` xáo trộn từng biến gốc qua
  Pipeline cố định, 10 lần, seed 42. Kết quả là mức tăng RMSLE và độ lệch chuẩn
  giữa các lần xáo trộn; không gọi `fit` hoặc chọn lại tham số.
- Dùng lại hàm phần dư, sai số theo nhóm và top sai số để phân tích 292 căn test,
  ghép đặc điểm gốc cho 5 căn có sai số log lớn nhất ở Mục 6.

Bảng lưu ở `01_Report/HoangAnh/Phan_tich_cuoi/`, ba hình `model_04_...` đến
`model_06_...` lưu trong `01_Report/figures/`.
[Tài liệu bàn giao Mục 7](../01_Report/HoangAnh/Phan_tich_mo_hinh_cuoi.md)
giải thích cách đọc kết quả và các giới hạn diễn giải.

Chạy notebook bằng **Restart & Run All** để thực thi các mục theo thứ tự.
Các phép xáo trộn trên test chỉ là hậu kiểm mô hình đã cố định, không dùng để
chọn lại biến/tham số hoặc chỉnh mô hình theo test.
