# Tài liệu Kỹ thuật: Cấu trúc Mã nguồn & Pipeline Tiền xử lý (Đã chốt 25/11)

Tài liệu mô tả cấu trúc thư mục hiện hành trong `03_SourceCode/`, chiến lược tiền xử lý dữ liệu đã chốt theo `docs/Bien_ban_hop_25_11.md` và hướng dẫn vận hành mã nguồn.

---

## 1. Cấu trúc thư mục `03_SourceCode/`

```text
03_SourceCode/
├── .flake8                                 # Cấu hình kiểm tra chuẩn PEP8 (max-line-length=88)
├── README.md                               # Hướng dẫn cài đặt và chạy mã nguồn
├── requirements.txt                        # Thư viện Python cố định phiên bản cho nhóm
├── predict.py                              # CLI & API suy luận giá nhà từ mô hình .joblib
├── app/
│   └── app.py                              # Giao diện demo Streamlit
├── data/
│   ├── README.md                           # Hướng dẫn tải dữ liệu Kaggle train.csv
│   ├── raw/
│   │   └── train.csv                       # Dữ liệu gốc (1.460 dòng × 81 cột)
│   └── processed/
│       └── test_ids.csv                    # 292 Id tập test cố định dùng chung cho nhóm
├── models/
│   └── best_model.joblib                   # Pipeline tối ưu đã huấn luyện trên tập train
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb          # Khám phá dữ liệu & EDA (Tuấn Anh)
│   ├── 02_Modeling_Evaluation.ipynb        # Kiến trúc Pipeline & so sánh 7 mô hình CV (Hinh)
│   └── drafts/                             # Bản nháp thử nghiệm
├── src/
│   ├── __init__.py                         # Export các hàm và transformer dùng chung
│   ├── data.py                             # load_raw(), load_split(), remove_outliers()
│   ├── transformers.py                     # MissingHandler, OrdinalMapper, FeatureAdder
│   ├── pipeline.py                         # build_preprocessor(), build_pipeline(), get_models()
│   └── plots.py                            # plot_model_evaluation() vẽ biểu đồ 4 góc
└── train/
    └── train_demo.py                       # Script CLI chạy 5-Fold CV & xuất best_model.joblib
```

---

## 2. Chiến lược tiền xử lý và Kiến trúc Pipeline

Toàn bộ quá trình tiền xử lý và mô hình hóa được đóng gói trong một `TransformedTargetRegressor(Pipeline)` (học trên `log1p(SalePrice)`, dự đoán trả về đơn vị USD qua `expm1`). Tập test (`292` căn) được giữ nguyên và tách biệt ngay từ đầu; chỉ tập train (`1.168` căn $\to$ `1.165` căn sau khi lọc ngoại lai) được dùng để đối chiếu mô hình qua **5-Fold Cross Validation**.

### Các bước xử lý tuần tự:

0. **Loại ngoại lai (`src/data.py` — `remove_outliers`):**
   - Loại 3 căn có `GrLivArea > 4000` **chỉ trên tập train** (trước khi đưa vào Pipeline, vì transformer của Scikit-learn không xóa dòng dữ liệu).
1. **`MissingHandler` (`src/transformers.py`):**
   - **NA Loại A ("không có"):** 15 cột phân loại (`Alley`, `BsmtQual`, `GarageType`, `PoolQC`, `BsmtFinType1/2`, `MasVnrType`...) điền `"None"`; 9 cột số tương ứng điền `0`; `GarageYrBlt` điền bằng `YearBuilt`.
   - **NA Loại B (khuyết thật):** `LotFrontage` điền trung vị theo từng khu `Neighborhood` học từ train fold (khu chưa gặp dùng trung vị chung); `Electrical`, `BsmtExposure`, `BsmtFinType2` điền mode học từ train fold (riêng tầng hầm chỉ điền mode khi nhà có tầng hầm).
2. **`OrdinalMapper` (`src/transformers.py`, bước `"ordinal"`):**
   - Luôn có mặt trong Pipeline (`OrdinalMapper()` khi `ordinal=True`, `"passthrough"` khi `ordinal=False`) để phục vụ tuning siêu tham số `regressor__ordinal`.
   - Mã hóa thứ bậc **12 cột**: 9 cột thang `None=0 ... Ex=5` (`ExterQual`, `ExterCond`, `BsmtQual`, `BsmtCond`, `HeatingQC`, `KitchenQual`, `FireplaceQu`, `GarageQual`, `GarageCond`), cùng `BsmtExposure`, `GarageFinish`, `CentralAir`.
   - **Không mã hóa thứ bậc `BsmtFinType1`, `BsmtFinType2` và `PoolQC`:** `BsmtFinType1/2` giữ nguyên dạng chuỗi để đi vào One-Hot Encoding (khớp EDA Mục 8.2 vì giá nhà không tăng đơn điệu theo bậc `Unf`–`GLQ`).
3. **`FeatureAdder` (`src/transformers.py`):**
   - Tạo các biến tổng hợp: `TotalSF`, `HouseAge`, `RemodAge` (kẹp $\ge 0$), `TotalBath`, `TotalPorchSF`.
   - Tạo 4 cờ nhị phân: `HasPool`, `Has2ndFloor`, `HasGarage`, `HasFireplace`.
   - Ép các cột phân loại dạng số (`MSSubClass`, `MoSold`, `YrSold`) sang kiểu chuỗi.
   - **Bỏ cột `PoolQC`** ở cuối `transform` vì 1.453/1.460 căn không có hồ bơi; thông tin có/không hồ bơi đã được giữ trong cờ `HasPool`.
4. **`ColumnTransformer` (`src/pipeline.py` — `build_preprocessor`):**
   Gồm 3 nhánh theo đúng thứ tự `num`, `cat`, `log`:
   - **`num` (cột số thường, trừ `SKEWED_COLS`):** `SimpleImputer(strategy="median")` $\to$ `StandardScaler()`.
   - **`cat` (cột phân loại):** `SimpleImputer(strategy="constant", fill_value="None")` $\to$ `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)`.
   - **`log` (8 biến lệch phải mạnh `SKEWED_COLS`):** `LotArea`, `GrLivArea`, `1stFlrSF`, `LotFrontage`, `OpenPorchSF`, `MasVnrArea`, `WoodDeckSF`, `2ndFlrSF` đi qua `SimpleImputer(median)` $\to$ `FunctionTransformer(np.log1p, feature_names_out="one-to-one")` $\to$ `StandardScaler()`.
5. **Mô hình hồi quy (`get_models`):**
   - 7 mô hình: `DummyRegressor`, `Ridge`, `Lasso`, `KNeighborsRegressor`, `DecisionTreeRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`.

---

## 3. Kết quả nghiệm thu 5-Fold CV (trên tập train sạch, 1.165 căn)

| Mô hình | RMSLE (`ordinal=True`) | RMSLE (`ordinal=False`) | Ghi chú |
|---|---:|---:|---|
| **Lasso** | **0.1086** | **0.1073** | Tốt nhất (cải thiện từ 0.1106 nhờ `log1p` + bỏ `PoolQC` + `BsmtFinType` one-hot) |
| **Ridge** | **0.1101** | **0.1085** | Cải thiện mạnh từ 0.1138 xuống 0.1101 |
| **HistGB** | **0.1223** | **0.1230** | Cải thiện từ 0.1231 xuống 0.1223 |

---

## 4. Hướng dẫn chạy kiểm tra mã nguồn

Thực hiện các lệnh sau từ thư mục `03_SourceCode/`:

```bash
cd 03_SourceCode

# 1. Huấn luyện lại mô hình cuối (Lasso alpha≈0.000681, ordinal="passthrough") và lưu models/best_model.joblib
python train/train_demo.py

# 2. Chạy thử suy luận từ mô hình đã đóng gói
python predict.py --input data/raw/train.csv --output du_doan_thu.csv

# 3. Chạy toàn bộ bộ test tự động (test_analysis & test_predict)
python -m unittest discover -s tests -v

# 4. Kiểm tra chuẩn định dạng PEP8
black --check .
flake8 .
```
