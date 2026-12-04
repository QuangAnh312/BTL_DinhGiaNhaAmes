# Phân tích sai số Lasso bằng dự đoán OOF trên train

**Người phụ trách:** Dương Hoàng Anh — MSSV 0364169.

**Phạm vi:** Phần việc hạn 07/12/2026: hàm dùng chung để phân tích phần dư,
sai số theo nhóm và các căn dự đoán sai nhiều nhất; chạy thử bằng Lasso hiện tại.

## 1 Dữ liệu và cách chạy

Sử dụng `load_split()` có sẵn trong `src/data.py`, sau đó gọi `remove_outliers()`
giống notebook 02. Từ 1.168 căn train ban đầu, loại 3 căn có `GrLivArea > 4000`,
còn **1.165 căn**. Danh sách test 292 căn được giữ riêng, không dùng để fit,
dự đoán hoặc chấm điểm trong script này.

Mô hình là `build_pipeline(get_models()["Lasso"])`, mặc định dùng ordinal,
`alpha=0.001`, `max_iter=20000`. Dùng `KFold(n_splits=5, shuffle=True,
random_state=42)`, mỗi lượt có 932 căn fit và 233 căn validation.

`cross_val_predict` nhận **toàn bộ Pipeline**. Mỗi căn train có một dự đoán OOF
từ mô hình không học căn đó; các tham số điền thiếu, one-hot và chuẩn hóa cũng
được fit lại trong fold. Pipeline dùng `TransformedTargetRegressor`, nên dự đoán
đã đổi về USD; không gọi `expm1` thêm lần nữa.

Chạy từ thư mục `03_SourceCode` trong CMD:

```cmd
.venv\Scripts\python.exe train\analyze_oof.py
```

Script ghi các bảng và biểu đồ trong `01_Report/HoangAnh/OOF_Lasso/`.
Chạy lại sẽ cập nhật kết quả ở thư mục đó, không ghi mô hình mới hoặc sửa dữ liệu gốc.

## 2 Các hàm dùng chung

Các hàm nằm ở [src/analysis.py](../../03_SourceCode/src/analysis.py), cũng được
export qua `src/__init__.py`.

| Hàm | Đầu vào chính | Kết quả |
|---|---|---|
| `oof_predict(estimator, X_train, y_train, cv=None)` | Pipeline đầy đủ, X và y đúng thứ tự | Series dự đoán OOF cùng index với X; mặc định 5-fold có shuffle và seed 42 |
| `residual_table(X, y_true, y_pred, ids=None, price_bins=...)` | Nhóm gốc và giá thật/dự đoán theo USD | Bảng theo từng căn, có phần dư, sai số tuyệt đối và khoảng giá |
| `group_errors(errors, group_col)` | Bảng phần dư và tên nhóm | Số căn, giá thật/dự đoán trung bình, bias, MAE và RMSE; xếp MAE giảm dần |
| `worst_predictions(errors, n=20)` | Bảng phần dư | n căn có sai số tuyệt đối USD lớn nhất; giữ Id và dấu phần dư |

Ví dụ chuẩn bị và gọi các hàm:

```python
from src.data import load_raw, load_split, remove_outliers
from src.pipeline import build_pipeline, get_models
from src.analysis import oof_predict, residual_table, group_errors, worst_predictions

X_train, _, y_train, _ = load_split()
X_train, y_train = remove_outliers(X_train, y_train)
ids = load_raw().loc[X_train.index, "Id"]

pipeline = build_pipeline(get_models()["Lasso"])
y_oof = oof_predict(pipeline, X_train, y_train)
errors = residual_table(X_train, y_train, y_oof, ids=ids)

by_neighborhood = group_errors(errors, "Neighborhood")
by_quality = group_errors(errors, "OverallQual")
by_price = group_errors(errors, "price_range")
top20 = worst_predictions(errors, n=20)
```

Giữ index sau khi lọc ngoại lai để tra Id thật từ dữ liệu gốc. Không dùng công thức
`Id = index + 1`. Các Series y, dự đoán và Id phải có cùng index và thứ tự với X;
nếu lệch, hàm báo lỗi để tránh gán kết quả sang nhầm căn. Với mảng/list, người gọi
cần cung cấp đúng thứ tự hàng. `Id` và `SalePrice` không được có trong X đưa vào OOF.

### Cách đọc các cột

| Cột | Ý nghĩa |
|---|---|
| `Id` | Id thật của căn nhà; được đưa vào bảng sau khi dự đoán, không phải đầu vào mô hình |
| `Neighborhood`, `OverallQual` | Nhóm gốc lấy từ X, không lấy từ bảng đã mã hóa |
| `actual_price` | Giá bán thật theo USD |
| `predicted_price` | Giá dự đoán OOF theo USD |
| `residual` | `actual_price - predicted_price`; dương là dự đoán thấp, âm là dự đoán cao |
| `abs_error` | Trị tuyệt đối của phần dư, dùng để xếp các căn sai nhiều |
| `price_range` | Khoảng theo **giá thật**, không phải theo giá dự đoán |

Khoảng giá mặc định theo USD là `[0, 100000)`, `[100000, 150000)`,
`[150000, 200000)`, `[200000, 300000)` và `[300000, inf)`.
Dấu `[` nhận giá trị bên trái, dấu `)` không nhận giá trị bên phải.
Ví dụ giá 100.000 thuộc khoảng thứ hai. Có thể truyền `price_bins` khác vào
`residual_table()` khi nhóm thống nhất, không cần thay đổi hàm dự đoán OOF.

Trong bảng nhóm, `n` là số căn; `bias` là trung bình phần dư có dấu; `mae` và
`rmse` đo độ lớn sai số theo USD. Nhóm không có nhãn, nếu xuất hiện, vẫn được giữ
khi tổng hợp. Chỉ các khoảng giá thực sự có căn mới có dòng trong bảng.

## 3 Các file kết quả

| File trong OOF_Lasso | Nội dung |
|---|---|
| [du_doan_oof.csv](OOF_Lasso/du_doan_oof.csv) | 1.165 căn train cùng Id, nhóm, giá thật, dự đoán và phần dư |
| [sai_so_neighborhood.csv](OOF_Lasso/sai_so_neighborhood.csv) | Sai số theo khu phố |
| [sai_so_overallqual.csv](OOF_Lasso/sai_so_overallqual.csv) | Sai số theo điểm chất lượng |
| [sai_so_khoang_gia.csv](OOF_Lasso/sai_so_khoang_gia.csv) | Sai số theo năm khoảng giá thật |
| [top20_sai_nhieu.csv](OOF_Lasso/top20_sai_nhieu.csv) | Top 20 căn có sai số tuyệt đối lớn nhất |
| [chi_so_oof.csv](OOF_Lasso/chi_so_oof.csv) | Cấu hình và chỉ số gộp OOF, kèm RMSLE trung bình/độ lệch chuẩn qua các fold |
| [rmsle_theo_fold.csv](OOF_Lasso/rmsle_theo_fold.csv) | Số căn validation và RMSLE của từng fold |
| [phan_du_oof.png](OOF_Lasso/phan_du_oof.png) | Giá dự đoán OOF trên trục ngang; phần dư trên trục dọc |

CSV ghi UTF-8 có BOM để Excel đọc tiếng Việt. Khi cần, dùng Data → From Text/CSV
và chọn dấu phẩy làm dấu phân cách. Giá và sai số được giữ đầy đủ độ chính xác;
các số trong phần nhận xét dưới đây được làm tròn.

## 4 Kết quả chạy Lasso hiện tại

| Chỉ số trên các dự đoán OOF gộp | Giá trị |
|---|---:|
| Số căn | 1.165 |
| RMSE | 20.025,42 USD |
| MAE | 13.481,51 USD |
| R² | 0,9297 |
| RMSLE gộp OOF | 0,1097 |
| RMSLE trung bình 5 fold | 0,1086 |
| Độ lệch chuẩn RMSLE 5 fold, ddof=0 | 0,0157 |

RMSLE trung bình 5 fold khớp mức khoảng 0,1086 của Lasso đang ghi trong README.
RMSLE gộp OOF là căn bậc hai sau khi gộp các lỗi log bình phương; trung bình RMSLE
5 fold là lấy trung bình sau khi đã lấy căn ở từng fold. Hai phép tính khác nhau
nên không cần bằng nhau. Các chỉ số gộp ở đây phục vụ chẩn đoán phần dư, không
thay thế bảng `cross_validate` để so sánh mô hình và không phải kết quả test cuối.

### Một số điểm cần xem tiếp

- Nhóm giá từ 300.000 USD có 90 căn, MAE khoảng 32.002,70 USD và bias khoảng
  +24.672,47 USD: trong các dự đoán OOF hiện tại có xu hướng dự đoán thấp ở nhóm này.
- Nhóm dưới 100.000 USD có 88 căn, bias khoảng −8.903,88 USD: có xu hướng dự đoán cao.
- `OverallQual=2` chỉ có 1 căn và `OverallQual=1` chỉ có 2 căn; sai số thấp ở những
  nhóm này không đủ để kết luận mô hình tổng quát tốt hơn cho các nhóm đó.
- Căn Id 804 có sai số tuyệt đối lớn nhất trong lần chạy: giá thật 582.933 USD,
  dự đoán khoảng 422.508,82 USD, phần dư khoảng +160.424,18 USD. Cần đối chiếu
  ngữ cảnh và các đặc điểm của căn, không tự xóa chỉ vì mô hình dự đoán sai nhiều.

Top 20 đang xếp theo **sai số tuyệt đối USD**; nhà đắt có thể có lỗi tuyệt đối lớn
hơn. Danh sách không phải kết luận về sai số tương đối hoặc nguyên nhân làm giá đổi.
Các nhận xét chỉ mô tả đầu ra OOF trên train của cấu hình Lasso hiện tại.

## 5 Kiểm tra và phạm vi bàn giao

Chạy từ `03_SourceCode`:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m black --check --no-cache src\analysis.py src\__init__.py train\analyze_oof.py tests\test_analysis.py
.venv\Scripts\python.exe -m flake8 --config .flake8 src\analysis.py src\__init__.py train\analyze_oof.py tests\test_analysis.py
```

Bảy kiểm thử ở [tests/test_analysis.py](../../03_SourceCode/tests/test_analysis.py)
kiểm tra OOF không dùng mẫu từng fit, giữ thứ tự hàng, dự đoán đã ở thang giá gốc,
dấu phần dư và các chỉ số tính tay, tra đúng Id, ranh giới khoảng giá, giữ nhóm
thiếu nhãn, xếp top theo sai số tuyệt đối và từ chối nhãn/Id lệch index.

Phần này bàn giao hàm và lần chạy thử OOF hạn 07/12. Notebook 02 Mục 7, hệ số
mô hình cuối và permutation importance là công việc sau khi Mục 6 đã merge theo
phân công. Hai notebook chính, Pipeline dùng chung và `best_model.joblib` không
được sửa trong phần triển khai này.

## 6 Nguồn đối chiếu

- [Phân công trong README](../../README.md), mốc Hoàng Anh 07/12 và quy tắc phối hợp notebook 02.
- [Pipeline của nhóm](../../03_SourceCode/src/pipeline.py) và [cách lấy train](../../03_SourceCode/src/data.py).
- [scikit-learn cross_val_predict](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html): dự đoán từng mẫu qua CV và lưu ý khác biệt với các điểm tổng hợp từ `cross_validate`.
- [scikit-learn TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html): đổi ngược biến mục tiêu khi dự đoán.
