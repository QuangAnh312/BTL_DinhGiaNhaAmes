# Nháp Mục 3.2 Kiến trúc Pipeline & Bộ câu hỏi vấn đáp (Hinh)

> **Ghi chú bàn giao:** Phần 1 viết đúng giới hạn tối đa **1,5 trang A4** (Times New Roman 13pt, giãn dòng 1,3–1,5) để ghép trực tiếp vào Chương 3 cùng phần cơ sở thuật toán của Hoàng Anh. Phần 2 là 10 câu hỏi vấn đáp phần Pipeline kèm trả lời để Quang Anh tổng hợp.

---

## Phần 1. Mục 3.2 — Kiến trúc Pipeline

### 3.2. Kiến trúc Pipeline

Để bảo đảm tiền xử lý đồng nhất từ huấn luyện, kiểm định chéo (CV) đến suy luận (`predict.py`), nhóm đóng gói quy trình vào `Pipeline` đặt trong `TransformedTargetRegressor(log1p, expm1)`, học trên log giá và trả trực tiếp kết quả USD (Hình 3.2).

![Kiến trúc Pipeline tiền xử lý và huấn luyện](../figures/eda_14_pipeline_chot.png)

*Hình 3.2: Kiến trúc Pipeline tiền xử lý và huấn luyện (màu cam: học tham số theo fold; xanh lam: quy tắc cố định).*

#### 3.2.1. Ba bộ biến đổi tùy biến và `ColumnTransformer`

- **`MissingHandler` (`missing`):** Đọc file với `keep_default_na=False, na_values=["NA", ""]` để tách 864 nhà `MasVnrType="None"` khỏi 8 ô thiếu thật. *Quy tắc cố định (Loại A)* điền `"None"` cho 15 cột chữ (`Alley, FireplaceQu, Bsmt*, Garage*, PoolQC, Fence, MiscFeature, MasVnrType`), `0` cho 9 cột số và `GarageYrBlt=YearBuilt`. *Học trong `fit()` (Loại B)* lấy trung vị `LotFrontage` theo `Neighborhood` (kèm trung vị chung) và mode cho `Electrical, BsmtExposure, BsmtFinType2` (chỉ khi `BsmtQual` không khuyết, trước bước điền `"None"`).
- **`OrdinalMapper` (`ordinal`):** Ánh xạ cố định 12 cột thứ bậc (9 cột chất lượng `None=0..Ex=5`, `BsmtExposure` 0–4, `GarageFinish` 0–3, `CentralAir` 0–1; giá trị lạ về `0`; trừ `BsmtFinType1/2, PoolQC`), cho phép bật `"passthrough"` khi tinh chỉnh.
- **`FeatureAdder` (`fe`):** Tạo 9 đặc trưng (`TotalSF, HouseAge, RemodAge, TotalBath, TotalPorchSF`, 4 cờ `HasPool, Has2ndFloor, HasGarage, HasFireplace`), ép 3 cột mã (`MSSubClass, MoSold, YrSold`) sang chuỗi để mã hóa phân loại, và bỏ `PoolQC` (1.453/1.460 nhà không có hồ bơi).
- **`ColumnTransformer` (`prep`):** Chia 87 cột sau `fe` thành 3 nhánh rời: `num` (cột số thường: `median` + `StandardScaler`); `cat` (cột chuỗi: `"None"` + `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)`); `log` (8 biến lệch `LotArea, GrLivArea, 1stFlrSF, LotFrontage, OpenPorchSF, MasVnrArea, WoodDeckSF, 2ndFlrSF`: `median + log1p + StandardScaler`). Với `ordinal="passthrough"`, đầu ra đạt **283** đặc trưng.

#### 3.2.2. Vì sao kiến trúc này không gây rò rỉ dữ liệu

- **Tách test cố định:** `load_split()` chia 80/20 một lần (`random_state=42`, lưu `test_ids.csv`), cô lập hoàn toàn 292 nhà kiểm thử khỏi EDA và chọn tham số.
- **Lọc ngoại lệ chỉ trên train:** `remove_outliers()` loại 3 căn `GrLivArea > 4.000 ft²` ngoài Pipeline chỉ trên tập train (1.168 → 1.165 mẫu); tập test giữ nguyên.
- **Thống kê học cô lập theo fold CV:** Trung vị `LotFrontage`/mode ở `MissingHandler`, thống kê `SimpleImputer`–`StandardScaler`, nhãn `OneHotEncoder` và trung bình `log1p(y)` chỉ `fit()` trên train fold rồi mới `transform()` sang validation/test.
- **Biến đổi độc lập mẫu và đóng gói đồng bộ:** `OrdinalMapper`, `FeatureAdder`, `log1p` tính theo từng dòng riêng; tách class vào `src/transformers.py` giúp `predict.py` nạp `.joblib` nhất quán.

---

## Phần 2. Bộ 10 câu hỏi vấn đáp phần Pipeline (kèm trả lời)

**Câu 1: Vì sao không dùng `pd.read_csv(path)` mặc định rồi ném thẳng vào `SimpleImputer`, mà phải dùng `keep_default_na=False` cùng lớp `MissingHandler` riêng?**  
*Trả lời:* Mặc định `pandas` coi chuỗi `"None"` là `NaN`, khiến 864 nhà có `MasVnrType = "None"` (thật sự không ốp đá) bị gộp nhầm với 8 dòng thiếu thật (`NA`). Nhóm dùng `keep_default_na=False, na_values=["NA", ""]` để tách bạch hai trường hợp này. Ngoài ra, Ames Housing có 2 loại khuyết rất khác nhau: **Loại A** mang nghĩa "không có tiện ích" nên điền cố định (`"None"` cho 15 cột chữ, `0` cho 9 cột số, và gán `GarageYrBlt = YearBuilt` thay vì điền `0` làm méo trục năm xây); còn **Loại B** mới là khuyết thật cần học trung vị theo `Neighborhood` (`LotFrontage`) hoặc mode từ tập train.

**Câu 2: Trong `MissingHandler.transform()`, vì sao phải điền mode cho `BsmtExposure` và `BsmtFinType2` trước khi điền `"None"` cho nhóm Loại A?**  
*Trả lời:* Hai cột `BsmtExposure` và `BsmtFinType2` có thể bị `NA` vì hai lý do khác nhau: nhà *không có tầng hầm* (khi `BsmtQual` cũng `NA`) hoặc nhà *có tầng hầm nhưng ghi thiếu thông số* (khi `BsmtQual` không khuyết). Nếu điền `"None"` cho toàn bộ `NONE_CAT_COLS` trước, hai trường hợp sẽ hòa làm một. Vì vậy code lọc điều kiện `BsmtQual.notna()` để điền mode (học từ train) cho các căn thực sự có tầng hầm trước, rồi mới gán `"None"` cho những căn không có tầng hầm.

**Câu 3: Pipeline chống rò rỉ dữ liệu (data leakage) bằng cơ chế nào trong Cross-Validation và khi kiểm thử trên tập test?**  
*Trả lời:* Thứ nhất, `load_split()` tách cố định 20% tập test (292 căn, `random_state=42`) ngay từ đầu vào `test_ids.csv`, tách rời hoàn toàn khỏi EDA và tuning. Thứ hai, mọi bước có học thống kê — trung vị `LotFrontage` theo khu và mode ở `MissingHandler`, trung vị/trung bình/độ lệch chuẩn ở `SimpleImputer` và `StandardScaler`, danh sách nhãn `OneHotEncoder`, cùng trung bình `log1p(y)` — đều nằm trong `Pipeline`. Khi chạy CV, scikit-learn tự gọi `fit()` độc lập trên train fold và chỉ gọi `transform()` trên validation fold hay test.

**Câu 4: Vì sao bước loại bỏ 3 căn ngoại lệ `GrLivArea > 4.000 ft²` (`remove_outliers`) lại đặt ngoài Pipeline mà không đưa vào làm một bước bên trong Pipeline?**  
*Trả lời:* Chuẩn transformer của scikit-learn quy định `transform(X)` chỉ biến đổi đặc trưng chứ không được xóa dòng (vì không đồng thời xóa phần tử tương ứng trong `y`), và ở giai đoạn dự đoán hay kiểm thử, mô hình không được quyền từ chối định giá một căn nhà lớn. Do đó `remove_outliers()` chỉ chạy trên `X_train, y_train` (giảm 1.168 xuống 1.165 căn theo khuyến nghị De Cock, 2011) để bảo vệ mô hình tuyến tính khỏi nhiễu, còn 292 căn test giữ nguyên nhằm đo sai số trung thực.

**Câu 5: Nhóm đã viết `OrdinalMapper` nhưng mô hình Lasso cuối lại chọn `ordinal="passthrough"`. Lý do là gì và tại sao vẫn giữ bước `"ordinal"` trong Pipeline?**  
*Trả lời:* `OrdinalMapper` ép 12 cột chất lượng về các số nguyên liên tiếp (như `None=0..Ex=5`), tức ngầm giả định khoảng cách chênh lệch log giá giữa mọi bậc kế tiếp là bằng nhau. Thực tế, mức tăng giá từ `Gd` lên `Ex` thường khác mức từ `Fa` lên `TA`. Giữ bước `"ordinal"` như một công tắc giúp tuning thử cả hai phương án qua `regressor__ordinal`. Khi chuyển sang `"passthrough"`, 12 cột chữ đi qua `OneHotEncoder` để mô hình tự gán trọng số riêng cho từng mức chất lượng; kết quả tuning chọn `ordinal="passthrough"` cùng `alpha≈0,000681`, cải thiện CV RMSLE của Lasso từ `0,1086` (cấu hình mặc định dùng `OrdinalMapper`, `alpha=0,001`) xuống `0,1073` (trong tổng `283` đặc trưng sau xử lý).

**Câu 6: Trong `FeatureAdder`, vì sao phải ép `MSSubClass`, `MoSold`, `YrSold` sang kiểu chuỗi và vì sao lại loại bỏ cột `PoolQC`?**  
*Trả lời:* Ba cột `MSSubClass`, `MoSold`, `YrSold` tuy ghi bằng số nguyên nhưng không có quan hệ đại số tuyến tính (ví dụ loại nhà `MSSubClass=60` không lớn gấp ba lần `20`). Ép sang chuỗi nguyên (tránh dính đuôi `".0"`) giúp `ColumnTransformer` đưa chúng sang nhánh `cat` để mã hóa One-Hot thay vì chuẩn hóa số. Riêng `PoolQC` bị xóa vì có tới 1.453/1.460 căn không có hồ bơi; giữ cờ nhị phân `HasPool` là đủ thông tin và tránh sinh nhiều cột thừa.

**Câu 7: `ColumnTransformer` tách 3 nhánh (`num`, `cat`, `log`) xử lý thế nào để các cột sinh mới từ `FeatureAdder` tự động đi đúng nhánh và không bị biến đổi trùng?**  
*Trả lời:* Nhóm dùng hàm chọn động thay vì viết cứng danh sách 87 cột: `_select_log_cols` chỉ lấy 8 biến lệch phải trong `SKEWED_COLS` qua nhánh `log` (`median -> log1p -> StandardScaler`); `_select_num_cols` lấy toàn bộ cột số còn lại (bao gồm 9 đặc trưng mới do `FeatureAdder` tạo như `TotalSF`, `HouseAge`, `HasPool`...) nhưng loại trừ `SKEWED_COLS` để không bao giờ trùng; và `make_column_selector(dtype_exclude=np.number)` gom toàn bộ cột chuỗi vào nhánh `cat`. Tách riêng nhánh `log` giúp giảm độ lệch các biến diện tích trước khi vào mô hình tuyến tính và KNN.

**Câu 8: Ý nghĩa của 3 tham số `handle_unknown="ignore"`, `min_frequency=0.01` và `sparse_output=False` trong `OneHotEncoder`?**  
*Trả lời:* `handle_unknown="ignore"` giúp Pipeline không báo lỗi nếu validation, test hoặc dữ liệu mới xuất hiện nhãn chưa từng thấy trong train (vector one-hot của biến đó trả về toàn 0). `min_frequency=0.01` gộp các giá trị xuất hiện dưới 1% tập train vào một nhóm hiếm, vừa giảm chiều thừa vừa hạn chế overfit vào vài căn cá biệt. `sparse_output=False` xuất ma trận dày (dense) thay vì thưa (sparse) để dùng chung một `ColumnTransformer` cho tất cả 7 mô hình, đặc biệt là `HistGradientBoostingRegressor` vốn yêu cầu dữ liệu dense.

**Câu 9: Vì sao phải bọc Pipeline trong `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` và cần lưu ý gì khi gọi `predict()`?**  
*Trả lời:* Giá nhà Ames có phân phối lệch phải mạnh và cuộc thi dùng thước đo **RMSLE** (tương đương RMSE trên thang `log1p(SalePrice)`). Huấn luyện trên `log1p(y)` giúp mô hình tối ưu trực tiếp gần với mục tiêu RMSLE và cân bằng sai số tương đối giữa nhà giá thấp với nhà giá cao. Khi gọi `predict(X)`, bộ bọc tự gọi `np.expm1` để trả về giá trị **USD** trực tiếp, nên trong báo cáo và `predict.py` tuyệt đối không lấy `expm1` lần nữa.

**Câu 10: Vì sao tách các custom transformer vào `src/transformers.py` thay vì viết trong notebook? Nếu file đầu vào của `predict.py` thiếu bớt cột so với dữ liệu gốc thì sao?**  
*Trả lời:* File `.joblib` chỉ lưu tham chiếu đường dẫn class chứ không nhúng mã Python; nếu định nghĩa trong notebook (`__main__`) thì script ngoài sẽ báo lỗi khi nạp. Nhờ đặt trong `src/transformers.py` và import trước khi `joblib.load`, `predict.py` chạy được độc lập từ mọi thư mục. Ngoài ra, hàm `_align_features()` trong `predict.py` tự đối chiếu danh sách cột thô kỳ vọng từ bộ tiền xử lý đã fit, gán `NaN` cho các cột thiếu (trừ khi input không trùng cột hợp lệ nào thì mới báo lỗi) để `MissingHandler` và `SimpleImputer` điền an toàn theo thống kê đã học.
