# Phân tích lỗi và đặc trưng của Lasso cuối

**Người phụ trách:** Dương Hoàng Anh — MSSV 0364169.

**Phạm vi:** Notebook 02 Mục 7, phần việc hạn 10/12/2026, sau khi Mục 6 đã merge.

Phân tích dùng đúng Lasso đã chốt ở Mục 6: `alpha=0.0006812920690579609`,
`ordinal="passthrough"`, fit trên 1.165 căn train sau khi lọc ngoại lai.
Mô hình và các kết quả đánh giá test chính thức được giữ nguyên.

## 1 Nội dung đã hoàn thiện

| Phần notebook | Nội dung | Kết quả |
|---|---|---|
| 7.1 | Ghép tên cột sau tiền xử lý với hệ số Lasso | Danh sách đầy đủ, hệ số khác 0/bằng 0 và biểu đồ |
| 7.2 | Permutation importance qua toàn bộ Pipeline đã cố định | 79 biến gốc, 10 lần xáo trộn mỗi biến, seed 42, scorer âm RMSLE |
| 7.3 | Dùng dự đoán Mục 6 để tính phần dư và sai số theo nhóm | 292 căn, nhóm khu phố/chất lượng/khoảng giá và top 20 sai USD |
| 7.4 | Ghép bối cảnh năm căn sai log lớn nhất | Đặc điểm gốc, giá thật/dự đoán, tỷ lệ dự đoán/giá thật |
| 7.5 | Giải thích lựa chọn mô hình và giới hạn | Đối chiếu CV đã có, tránh quy kết nhân quả hoặc khẳng định quá mức |

Các hàm mới trong [src/analysis.py](../../03_SourceCode/src/analysis.py):

```python
coefficients = lasso_coefficients(final_model)
importance = permutation_errors(final_model, X_test, y_test, n_repeats=10)
```

Hai hàm nhận mô hình đã fit, không gọi `fit` và không lưu mô hình.
Các hàm `residual_table`, `group_errors`, `worst_predictions` của phần 07/12
được dùng lại để phân tích dự đoán cuối. Cách tạo dự đoán OOF phục vụ phát triển
trên train vẫn nằm trong [bàn giao phần 07/12](Phan_tich_OOF_Lasso.md).

## 2 Cách đọc hệ số Lasso

Lấy `final_model.regressor_.named_steps["prep"].get_feature_names_out()`
và ghép cùng thứ tự với `final_model.regressor_.named_steps["model"].coef_`.
Kết quả gồm **283 cột sau tiền xử lý, 103 hệ số khác 0 và 180 hệ số bằng 0**.

| Cột kết quả | Ý nghĩa |
|---|---|
| `encoded_feature` | Tên cột sau tiền xử lý; `num__`, `cat__`, `log__` chỉ nhánh xử lý |
| `coefficient` | Hệ số của mô hình học trên `log1p(SalePrice)` |
| `abs_coefficient` | Trị tuyệt đối của hệ số, dùng sắp bảng và chọn cột để vẽ |
| `selected` | Hệ số khác 0 hay bằng 0 trong nghiệm Lasso hiện tại |

Các hệ số có trị tuyệt đối lớn gồm `num__TotalSF` (0,079144),
`cat__Neighborhood_Crawfor` (0,078271), `cat__Exterior1st_BrkFace` (0,077890),
`log__GrLivArea` (0,075261) và `cat__Functional_Typ` (0,073268).
`cat__SaleCondition_Abnorml` có hệ số âm khoảng −0,060457.

Hệ số ở thang log của biến mục tiêu, không phải giá tiền USD. Các cột số đã
chuẩn hóa, cột nhãn là các cờ one-hot; không diễn giải một đơn vị của chúng giống
nhau hoặc lấy biểu đồ hệ số làm thứ hạng ảnh hưởng chung. Hệ số dương/âm mô tả
chiều thay đổi dự đoán khi tăng cột đã biến đổi và giữ các cột khác cố định.

Số cột bằng 0 không đồng nghĩa loại từng đó biến gốc khỏi Pipeline. Một biến gốc
có thể sinh nhiều cột one-hot hoặc đi vào công thức tạo đặc trưng; các biến tương
quan cũng có thể thay thế thông tin cho nhau. Không dùng kết quả này để chọn lại
biến sau khi đã xem test.

## 3 Cách đọc permutation importance

Phân tích chạy trên **292 căn test của mô hình đã cố định**, theo nghĩa hậu kiểm
sau Mục 6. Không tuning hoặc chọn lại mô hình theo các phép xáo trộn. Nếu dùng các
phát hiện để thay mô hình, không được tiếp tục coi điểm trên test này là độc lập.

`permutation_importance` nhận toàn bộ Pipeline và `X_test` thô. Xáo trộn một cột
gốc sẽ đi qua lại các phép biến đổi và tạo đặc trưng có dùng cột đó, thay vì xáo
trộn một cột one-hot rồi bỏ qua ảnh hưởng của các đặc trưng tự tạo.

Với scorer `neg_root_mean_squared_log_error`, chênh lệch điểm được chuyển thành:

```text
rmsle_increase = RMSLE sau xáo trộn - RMSLE ban đầu
```

Giá trị dương lớn nghĩa mất thông tin của cột đó làm tăng lỗi nhiều hơn trong
phép thử này. `shuffle_std` là độ lệch chuẩn giữa 10 lần xáo trộn, không phải
khoảng tin cậy. Giá trị gần 0 hoặc âm không chứng minh biến vô ích hoặc cần bỏ.
Các biến tương quan và tổ hợp dữ liệu không tự nhiên do xáo trộn có thể ảnh hưởng
kết quả; importance không chứng minh tác động nhân quả lên giá bán.

Kết quả lần chạy này có năm biến đứng đầu:

| Biến gốc | Mức tăng RMSLE trung bình | Độ lệch chuẩn xáo trộn |
|---|---:|---:|
| `GrLivArea` | 0,048048 | 0,004540 |
| `OverallQual` | 0,037068 | 0,004052 |
| `YearBuilt` | 0,025109 | 0,003370 |
| `1stFlrSF` | 0,019480 | 0,002299 |
| `TotalBsmtSF` | 0,018094 | 0,001755 |

Mô hình đang dựa nhiều vào thông tin diện tích, chất lượng và năm xây trong phép
thử này. Xáo trộn `YearBuilt` còn làm đổi các đặc trưng tuổi sử dụng nó; vì vậy đây
là ảnh hưởng qua cả Pipeline, không chỉ của một hệ số năm xây riêng lẻ.

## 4 Phân tích phần dư và các trường hợp sai nhiều

Mục 7 dùng `y_pred_test` từ Mục 6, giữ toàn bộ 292 căn, không lọc ngoại lai ở test.
Phần dư được định nghĩa là `giá thật - giá dự đoán`: dương là dự đoán thấp,
âm là dự đoán cao. Các bảng nhóm ghi `n`, giá thật/dự đoán trung bình, bias có dấu,
MAE và RMSE theo USD. Khoảng giá dựa vào giá thật, không phải giá mô hình dự đoán.

| Nhóm giá thật | Số căn | Bias | MAE |
|---|---:|---:|---:|
| Dưới 100.000 USD | 26 | −12.949,63 USD | 16.018,57 USD |
| Từ 100.000 đến dưới 150.000 USD | 113 | +404,22 USD | 9.488,52 USD |
| Từ 150.000 đến dưới 200.000 USD | 71 | −1.610,09 USD | 11.177,73 USD |
| Từ 200.000 đến dưới 300.000 USD | 58 | +2.235,02 USD | 16.521,08 USD |
| Từ 300.000 USD trở lên | 24 | +27.488,65 USD | 34.855,11 USD |

Nhóm giá thấp có bias âm, nghĩa là dự đoán cao hơn giá thật trung bình; nhóm giá
cao có bias dương, nghĩa là dự đoán thấp. Sai số trung vị của toàn test khoảng
9.231,71 USD. Đây là mô tả lỗi của mô hình cố định, không phải quy tắc điều chỉnh giá.

Năm căn có sai số log lớn nhất vẫn là Id **31, 813, 589, 917, 1433**, chiếm khoảng
41,3% tổng sai số log bình phương trên test. Ba căn thuộc IDOTRR; Id 917 có
`OverallQual=2` và `OverallCond=3`. Điều kiện giao dịch không giống nhau:
Id 813 là `Alloca`, Id 589 là `Partial`, Id 917 là `Abnorml`, Id 31 và 1433 là `Normal`.

Đây là đặc điểm quan sát để giải thích bối cảnh; chưa xác định nguyên nhân cụ thể
của giá giao dịch. Không có dữ liệu đầy đủ về động cơ bán hoặc mọi hư hỏng thực tế
của từng căn. Cũng không loại các căn này khỏi test chỉ vì dự đoán lệch lớn.
Top 20 theo USD và top 5 theo log là hai cách nhìn khác nhau về lỗi.

## 5 Giải thích vì sao lựa chọn Lasso

Mục 4 đã chọn theo RMSLE CV: Lasso khoảng **0,1073**, Ridge **0,1080** và HistGB
**0,1113**. Lasso có trung bình thấp nhất, nhưng chênh lệch với Ridge khoảng 0,0007
nhỏ hơn độ dao động giữa các fold. Chưa có kiểm định hoặc bằng chứng để khẳng định
Lasso vượt trội thống kê so với Ridge. Các mô hình ở Mục 3 cũng chưa đều được tuning
với ngân sách giống nhau.

Log giá, log một số biến diện tích và điều chuẩn L1 là các cách biểu diễn/kiểm soát
độ phức tạp phù hợp để giải thích giả thuyết vì sao mô hình tuyến tính hoạt động tốt
trong thí nghiệm. Đối chứng ordinal/one-hot và tuning đã có kết quả; chưa có thử
nghiệm loại bỏ từng bước log hoặc FE để đo riêng đóng góp của mỗi bước.

Chỉ số test chính thức vẫn lấy từ Mục 6: **RMSE 21.865,81 USD, MAE 13.962,50 USD,
R² 0,9377 và RMSLE 0,1282**. Mục 7 bổ sung cách đọc lỗi và thông tin mô hình dùng,
không thay thế hoặc làm đẹp lại điểm test bằng cách bỏ các căn khó.

## 6 File kết quả và cách xem

Mở [notebook 02](../../03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb),
cuộn tới Mục 7 để đọc bảng và hình đã lưu. Chọn **Restart & Run All** để thực thi
các mục theo thứ tự từ đầu đến cuối.

Các bảng nằm trong `01_Report/HoangAnh/Phan_tich_cuoi/`:

| File | Nội dung |
|---|---|
| [he_so_lasso.csv](Phan_tich_cuoi/he_so_lasso.csv) | Đủ 283 hệ số theo tên cột sau mã hóa |
| [he_so_khac_0.csv](Phan_tich_cuoi/he_so_khac_0.csv) | 103 cột có hệ số khác 0 |
| [he_so_bang_0.csv](Phan_tich_cuoi/he_so_bang_0.csv) | 180 cột có hệ số bằng 0 |
| [permutation_test.csv](Phan_tich_cuoi/permutation_test.csv) | Importance của 79 cột gốc, 10 lần xáo trộn |
| [phan_du_test.csv](Phan_tich_cuoi/phan_du_test.csv) | Giá thật, dự đoán, phần dư USD/log theo Id của 292 căn |
| [sai_so_neighborhood.csv](Phan_tich_cuoi/sai_so_neighborhood.csv) | Sai số theo khu phố |
| [sai_so_overallqual.csv](Phan_tich_cuoi/sai_so_overallqual.csv) | Sai số theo điểm chất lượng |
| [sai_so_khoang_gia.csv](Phan_tich_cuoi/sai_so_khoang_gia.csv) | Sai số theo khoảng giá thật |
| [top20_sai_usd.csv](Phan_tich_cuoi/top20_sai_usd.csv) | Top 20 theo sai số tuyệt đối USD |
| [top5_sai_log_boi_canh.csv](Phan_tich_cuoi/top5_sai_log_boi_canh.csv) | Đặc điểm gốc của năm căn sai log lớn nhất |

Ba hình cho báo cáo nằm trong `01_Report/figures/`:

- [20 hệ số có trị tuyệt đối lớn nhất](../figures/model_04_he_so_lasso.png).
- [Permutation importance](../figures/model_05_permutation_lasso.png).
- [Phần dư theo dự đoán và phân phối phần dư log](../figures/model_06_phan_du_lasso_cuoi.png).

CSV dùng UTF-8 có BOM để Excel đọc đúng tiếng Việt. Bảng có số mẫu ít cần đọc cột
`n` trước khi kết luận; ví dụ một nhóm chỉ một căn không cho ước lượng ổn định.

## 7 Kiểm tra và nguồn đối chiếu

Từ `03_SourceCode`, chạy:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m black --check --no-cache src\analysis.py src\__init__.py tests\test_analysis.py
.venv\Scripts\python.exe -m flake8 --config .flake8 src\analysis.py src\__init__.py tests\test_analysis.py
```

Kiểm thử phần mới đối chiếu dự đoán tái dựng từ hệ số và tên cột, cột có hệ số 0,
dấu tăng RMSLE khi xáo trộn biến có thông tin, cột hằng và bảo đảm không gọi `fit`
trong phân tích permutation. Các kiểm thử OOF và bảng sai số của phần 07/12 vẫn được giữ.

- [README phân công và quy tắc notebook](../../README.md).
- [Pipeline của nhóm](../../03_SourceCode/src/pipeline.py).
- [scikit-learn Lasso](https://scikit-learn.org/stable/modules/linear_model.html#lasso): điều chuẩn L1 và nghiệm có hệ số bằng 0.
- [scikit-learn Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html): cách đọc ảnh hưởng và giới hạn với biến tương quan.

## 8 Chuẩn bị vấn đáp

**Vì sao tính permutation importance trên test?**

Mô hình đã được chọn và chốt bằng CV trên train trước khi đánh giá test ở Mục 6.
Permutation importance ở Mục 7 là hậu kiểm để giải thích mô hình cố định:
xáo trộn từng cột đầu vào rồi đo mức tăng RMSLE, không gọi `fit`. Các kết quả này
không được dùng để chọn lại mô hình, chọn tham số hoặc giữ/bỏ đặc trưng; điểm test
chính thức của Mục 6 vẫn giữ nguyên trên đủ 292 căn.

Nếu dùng phát hiện này để thay đổi mô hình, cần kiểm tra thay đổi bằng CV trên
train và dùng một tập đánh giá độc lập mới cho kết luận cuối. Khi đó không tiếp
tục coi tập test đã phân tích là một lần kiểm tra hoàn toàn mới và độc lập.
