# Chương 1. Giới thiệu bài toán và mục tiêu nghiên cứu

## 1.1. Bối cảnh và ý nghĩa thực tiễn

Định giá nhà ở là bước bắt buộc trong hầu hết giao dịch bất động sản: người bán cần đặt giá chào hợp lý, người mua cần
biết giá chào có sát thị trường không, ngân hàng cần ước tính giá trị tài sản thế chấp, cơ quan thuế cần căn cứ tính
thuế tài sản. Cách làm truyền thống dựa vào thẩm định viên so sánh căn nhà với vài giao dịch tương tự gần đó, vừa tốn
thời gian vừa phụ thuộc kinh nghiệm cá nhân. Học máy cho phép học trực tiếp quan hệ giữa đặc điểm căn nhà (diện tích,
chất lượng xây dựng, vị trí, tuổi nhà…) và giá bán từ hàng nghìn giao dịch đã xảy ra, cho ra mức giá tham chiếu tức
thời, nhất quán và kiểm tra lại được. Mô hình không thay thế thẩm định viên nhưng giúp khoanh vùng giá nhanh hơn và
phát hiện giao dịch có giá bất thường.

## 1.2. Dữ liệu

Nhóm sử dụng bộ dữ liệu **Ames Housing** do De Cock (2011) thu thập từ hồ sơ của Văn phòng Thẩm định Tài sản thành
phố Ames, bang Iowa (Hoa Kỳ), gồm các giao dịch nhà ở giai đoạn 2006–2010; tác giả đề xuất bộ dữ liệu này như một bài
toán hồi quy thay thế cho bộ Boston Housing. Nhóm dùng tệp `train.csv` của cuộc thi Kaggle *House Prices: Advanced
Regression Techniques*, gồm **1.460 căn × 81 cột**: cột định danh `Id`, biến mục tiêu `SalePrice` và **79 biến đầu
vào**. Tệp `test.csv` của Kaggle không có giá bán nên không dùng để đánh giá được; nhóm tự chia `train.csv` **một lần
duy nhất** bằng `train_test_split(test_size=0.2, random_state=42)`:

- **Tập huấn luyện: 1.168 căn (80%)**, dùng cho EDA, chọn tiền xử lý, cross-validation và tinh chỉnh siêu tham số.
- **Tập kiểm tra: 292 căn (20%)**, danh sách `Id` lưu ở `data/processed/test_ids.csv` để cả nhóm dùng chung; chỉ
  dùng một lần ở bước đánh giá cuối (Chương 4).

## 1.3. Phát biểu bài toán

Đây là bài toán **học có giám sát dạng hồi quy**: từ vectơ đặc trưng $\mathbf{x}$ của một căn nhà, dự đoán giá bán
$y > 0$.

**Biến mục tiêu** $y$ = `SalePrice`, giá bán tính bằng USD. Trên tập train, giá từ 34.900 đến 745.000 USD, trung vị
165.000 USD. Do phân phối lệch phải (Mục 2.2), mô hình học trên $z = \log(1+y)$ và dự đoán được đổi lại về USD bằng
$\hat{y} = e^{\hat{z}} - 1$.

**Biến độc lập** $X$ gồm 79 biến. Theo kiểu lưu trữ có 36 biến số và 43 biến chữ, nhưng theo ý nghĩa cần phân biệt kỹ
hơn: `MSSubClass` lưu bằng số nhưng là mã loại nhà (15 mã); `OverallQual`, `OverallCond` là điểm thứ bậc 1–10; nhiều
biến chữ như `ExterQual`, `KitchenQual` là thang chất lượng có thứ tự Po < Fa < TA < Gd < Ex. Bảng 1.1 chia 79 biến
thành 12 nhóm; ý nghĩa từng cột theo tệp `data_description.txt` đi kèm dữ liệu. Diện tích tính bằng feet vuông
(1 ft² ≈ 0,093 m²).

**Bảng 1.1. Các nhóm biến đầu vào**

| Nhóm | Số biến | Ví dụ tiêu biểu |
|---|---:|---|
| Vị trí và lô đất | 12 | `Neighborhood` (khu phố), `LotArea` (diện tích lô), `LotFrontage` (mặt tiền), `MSZoning` |
| Loại hình nhà | 3 | `MSSubClass`, `BldgType`, `HouseStyle` |
| Chất lượng và kết cấu | 11 | `OverallQual`, `OverallCond`, `ExterQual`, `RoofMatl`, `Foundation` |
| Thời gian | 5 | `YearBuilt`, `YearRemodAdd`, `GarageYrBlt`, `MoSold`, `YrSold` |
| Diện tích và phòng trên mặt đất | 8 | `GrLivArea` (diện tích ở), `1stFlrSF`, `2ndFlrSF`, `TotRmsAbvGrd`, `KitchenQual` |
| Tầng hầm | 11 | `TotalBsmtSF`, `BsmtQual`, `BsmtExposure`, `BsmtFinType1` |
| Phòng tắm trên mặt đất | 2 | `FullBath`, `HalfBath` |
| Hệ thống và tiện nghi | 8 | `HeatingQC`, `CentralAir`, `Fireplaces`, `FireplaceQu` |
| Garage và lối xe | 7 | `GarageCars`, `GarageArea`, `GarageFinish`, `GarageQual` |
| Không gian ngoài trời | 8 | `WoodDeckSF`, `OpenPorchSF`, `PoolArea`, `PoolQC`, `Fence` |
| Hạng mục khác | 2 | `MiscFeature`, `MiscVal` |
| Điều kiện giao dịch | 2 | `SaleType`, `SaleCondition` |
| **Tổng** | **79** | Không gồm `Id` và `SalePrice` |

## 1.4. Chỉ số đánh giá

Với $y_i$ là giá thật, $\hat{y}_i$ là giá dự đoán của căn thứ $i$ trong $n$ căn:

$$\text{RMSE} = \sqrt{\tfrac{1}{n}\textstyle\sum_i (y_i - \hat{y}_i)^2}, \qquad
\text{MAE} = \tfrac{1}{n}\textstyle\sum_i |y_i - \hat{y}_i|,$$

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}, \qquad
\text{RMSLE} = \sqrt{\tfrac{1}{n}\textstyle\sum_i \big(\log(1+\hat{y}_i) - \log(1+y_i)\big)^2}.$$

RMSE và MAE đo sai số bằng USD (RMSE phạt nặng sai số lớn); $R^2$ là tỷ lệ biến động của giá được mô hình giải thích.
RMSLE đo sai số theo **tỷ lệ**: lệch 20.000 USD ở căn 100.000 USD bị phạt nặng hơn nhiều so với cùng mức lệch ở căn
500.000 USD. Nhóm chọn **RMSLE làm chỉ số chính** để so sánh và chọn mô hình, vì trong định giá nhà sai số tương đối
quan trọng hơn sai số tuyệt đối, chỉ số không bị vài căn rất đắt chi phối, và đây cũng là chỉ số chấm điểm của cuộc thi
Kaggle.

## 1.5. Mục tiêu nghiên cứu và phạm vi

Nhóm xây dựng quy trình học máy hoàn chỉnh, từ dữ liệu thô đến mô hình dự đoán được cho căn nhà mới:

1. Khám phá dữ liệu để hiểu phân phối giá, ý nghĩa giá trị khuyết, ngoại lai, các yếu tố ảnh hưởng đến giá, và đề xuất
   chiến lược tiền xử lý có căn cứ (Chương 2).
2. Đóng gói tiền xử lý và mô hình vào một `Pipeline` của scikit-learn để không rò rỉ dữ liệu (Chương 3).
3. So sánh nhiều dòng thuật toán bằng 5-Fold CV, tinh chỉnh siêu tham số, đánh giá mô hình cuối một lần trên tập test
   độc lập, phân tích lỗi và mức độ quan trọng của đặc trưng (Chương 4).
4. Xuất mô hình `best_model.joblib`, hàm dự đoán `predict.py` và ứng dụng demo Streamlit (Chương 5).

**Phạm vi:** chỉ dùng dữ liệu có trong `train.csv`, không bổ sung dữ liệu kinh tế vĩ mô hay bản đồ; kết quả phản ánh
thị trường Ames giai đoạn 2006–2010.

---

# Chương 2. Khám phá dữ liệu (EDA) và tiền xử lý

Mọi thống kê trong chương này chỉ tính trên **tập train** (1.168 căn); từ Mục 2.5 dùng tập train đã loại 3 căn ngoại
lai (1.165 căn, Mục 2.4). Tập test không được xem trong EDA để tránh chọn tiền xử lý theo dữ liệu đánh giá. Mã nguồn và
kết quả đầy đủ ở notebook `01_EDA_Preprocessing.ipynb`.

## 2.1. Tổng quan dữ liệu

Tập train có 1.168 căn × 79 biến, không có dòng trùng lặp. Hàm `read_csv` của pandas mặc định coi chuỗi `"None"` là
giá trị khuyết, nhưng trong Ames Housing `"None"` là giá trị hợp lệ của `MasVnrType` (nhà không ốp đá trang trí), còn
khuyết thật được ghi là `"NA"`. Đọc mặc định, cột này có 683 ô khuyết; đọc đúng thì 677 căn là `"None"` và chỉ 6 căn
khuyết thật. Cách đọc đúng được đặt trong hàm dùng chung `src/data.py` để mọi notebook và `predict.py` nhất quán. Một
số cột gần như hằng số, ít mang thông tin: `Utilities` (1.167/1.168 căn là `AllPub`), `Street` (99,7% `Pave`),
`Condition2` (99,1%), `RoofMatl` (98,4%).

## 2.2. Biến mục tiêu `SalePrice`

`SalePrice` lệch phải rõ rệt (Hình 2.1): độ lệch (skewness) 1,74, độ nhọn (kurtosis) 5,48; trung bình 181.442 USD lớn
hơn trung vị 165.000 USD do một số căn rất đắt. Sau biến đổi $\log(1+y)$, độ lệch còn 0,13, độ nhọn còn 0,70 và biểu
đồ Q-Q gần như thẳng hàng với phân phối chuẩn.

![Hình 2.1](../figures/eda_01_saleprice_phan_phoi.png)

**Hình 2.1.** Phân phối và biểu đồ Q-Q của `SalePrice` trước (trên) và sau biến đổi `log1p` (dưới).

Nhóm huấn luyện trên $\log(1+y)$ vì: (1) sai số trên thang log phân phối đối xứng hơn, phù hợp giả định của mô hình
tuyến tính; (2) quan hệ giữa giá và nhiều đặc trưng gần tuyến tính hơn trên thang log (Mục 2.5); (3) tối thiểu bình
phương sai số trên thang log chính là tối ưu RMSLE, chỉ số chính của nhóm. Phép biến đổi được cài bằng
`TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` nên dự đoán vẫn trả về USD.

## 2.3. Giá trị khuyết

Tập train có **19 cột** chứa giá trị khuyết, chia làm hai loại:

- **NA mang nghĩa "không có"** (14 cột chữ): theo `data_description.txt`, `PoolQC = NA` là nhà không có hồ bơi,
  `GarageType = NA` là không có garage… Tỷ lệ NA có thể rất cao (`PoolQC` 99,5%, `MiscFeature` 96,1%, `Alley` 93,7%,
  `Fence` 80,1%) nhưng đây là thông tin, không phải dữ liệu bị mất.
- **Khuyết thật** (4 cột): `LotFrontage` (217 căn, 18,6%), `MasVnrType` và `MasVnrArea` (cùng 6 căn), `Electrical`
  (1 căn). Riêng `GarageYrBlt` (64 căn) khuyết vì nhà không có garage nên không có năm xây garage.

**Kiểm chứng "NA = không có" bằng dữ liệu.** Nhóm đối chiếu tập dòng bị NA với tập dòng có diện tích hoặc số lượng
bằng 0 ở cột số tương ứng (Bảng 2.1): ở garage, tầng hầm, lò sưởi và hồ bơi, hai tập **trùng khớp 100%**;
`MiscFeature` chỉ lệch 2 căn (có ghi tiện ích nhưng giá trị quy đổi bằng 0).

**Bảng 2.1. Đối chiếu dòng NA với dòng "không có hạng mục"**

| Nhóm cột | Điều kiện "không có" | Số dòng NA | Số dòng "không có" | Lệch |
|---|---|---:|---:|---:|
| Garage (5 cột) | `GarageArea = 0` | 64 | 64 | 0 |
| Tầng hầm (5 cột) | `TotalBsmtSF = 0` | 28 | 28 | 0 |
| `FireplaceQu` | `Fireplaces = 0` | 547 | 547 | 0 |
| `PoolQC` | `PoolArea = 0` | 1.162 | 1.162 | 0 |
| `MiscFeature` | `MiscVal = 0` | 1.122 | 1.124 | 2 |

Trạng thái "không có" cũng **liên quan đến giá**: nhà không có garage có giá trung vị 98.950 USD so với 169.250 USD
của nhà có garage; với tầng hầm là 99.150 so với 167.000 USD. Vì vậy nhóm **không xóa dòng hay cột** vì khuyết, mà giữ
trạng thái "không có" thành một mức riêng `"None"`.

Với `LotFrontage` (khuyết thật), trung vị mặt tiền chênh lệch rất lớn giữa các khu phố, từ khoảng 21 feet ở khu nhà
liền kề (`BrDale`, `MeadowV`) đến khoảng 90 feet ở khu cao cấp (`NoRidge`, `NridgHt`), nên nhóm điền **trung vị theo
`Neighborhood`** thay vì một trung vị chung. Bảng 2.2 tổng hợp chiến lược; sau khi điền `"None"` cho 14 cột "không có",
chỉ còn đúng 5 cột khuyết và cả 5 đều đã có cách xử lý, tức chiến lược không bỏ sót cột nào.

**Bảng 2.2. Chiến lược xử lý giá trị khuyết**

| Cột | Bản chất NA | Cách xử lý | Học từ dữ liệu? |
|---|---|---|---|
| `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, 4 cột `Garage*`, 5 cột `Bsmt*` | Không có hạng mục | Điền `"None"` | Không |
| Cột số của garage, tầng hầm | Không có hạng mục | Điền 0 | Không |
| `GarageYrBlt` | Không có garage | Điền `YearBuilt` (năm 0 sẽ thành ngoại lai cực lớn) | Không |
| `MasVnrType`, `MasVnrArea` | Khuyết thật, 6 căn trùng nhau | `"None"` và 0 | Không |
| `LotFrontage` | Khuyết thật (18,6%) | Trung vị theo `Neighborhood` | **Có** |
| `Electrical` | Khuyết thật (1 căn) | Giá trị phổ biến nhất (mode) | **Có** |
| Các cột khác | Có thể khuyết ở dữ liệu mới | Số: trung vị; chữ: `"None"` | **Có** |

Trên tập train, NA ở các cột `Bsmt*` luôn đi cùng "không có tầng hầm", nhưng dữ liệu mới vẫn có thể có nhà có tầng hầm
mà thiếu `BsmtExposure`; Pipeline chỉ điền `"None"` khi nhà không có tầng hầm, còn lại điền mode.

## 2.4. Ngoại lai

Diện tích ở `GrLivArea` có quan hệ gần tuyến tính với giá, trừ 3 căn trên 4.000 ft² (Hình 2.2). Hai căn rất rộng
(4.676 và 5.642 ft², chất lượng 10/10) chỉ bán được 184.750 và 160.000 USD; cả hai ở khu `Edwards` với điều kiện bán
`Partial` (nhà chưa hoàn thiện khi bán), nên giá không phản ánh giá trị thị trường. Căn thứ ba (4.476 ft², 745.000 USD)
có giá tương xứng, nhưng cả tập train chỉ có 3 căn trên 4.000 ft², quá ít để mô hình học được phân khúc này.

![Hình 2.2](../figures/eda_05_ngoai_lai_grlivarea.png)

**Hình 2.2.** Diện tích ở và giá bán trên tập train; điểm đỏ là 3 căn có `GrLivArea > 4000`.

Nhóm loại cả 3 căn theo khuyến nghị của tác giả bộ dữ liệu (De Cock, 2011). Ngưỡng dựa trên diện tích, dễ giải thích
và **không dựa vào giá**. Ngược lại, loại ngoại lai máy móc theo quy tắc IQR trên `SalePrice` (ngưỡng trên
342.312 USD) sẽ bỏ 48 căn đắt nhưng hợp lệ, làm mô hình mất khả năng dự đoán phân khúc cao cấp. Các giá trị lớn khác
như `LotArea` tới 215.245 ft² là nhà thật nên không loại, mà xử lý bằng biến đổi log (Mục 2.6).

Ngưỡng này được kiểm chứng bằng cross-validation. Vì bỏ dòng làm thay đổi cả tập đánh giá, nhóm chỉ bỏ ngoại lai ở
phần huấn luyện của mỗi fold, phần đánh giá giữ đủ 1.168 căn (Bảng 2.3): quy tắc `GrLivArea > 4000` tốt hơn rõ so với
không bỏ, và tốt hơn hoặc ngang quy tắc chỉ bỏ 2 căn giá thấp.

**Bảng 2.3. RMSLE 5-Fold CV theo quy tắc loại ngoại lai**

| Quy tắc | Ridge | Lasso | HistGB |
|---|---:|---:|---:|
| Không bỏ | 0,1499 | 0,1499 | 0,1302 |
| **`GrLivArea > 4000` (3 căn)** | **0,1441** | 0,1429 | **0,1292** |
| `GrLivArea > 4000` và giá < 300.000 USD (2 căn) | 0,1446 | 0,1428 | 0,1313 |

Bước này nằm **ngoài Pipeline** (transformer của scikit-learn không được xóa dòng) và **chỉ áp dụng cho tập train**;
ngưỡng cố định, không học từ tập test nên không gây rò rỉ. Tập test giữ nguyên để đánh giá trung thực.

## 2.5. Tương quan với giá nhà

Bảng 2.4 liệt kê các biến số có hệ số tương quan Pearson (quan hệ tuyến tính) và Spearman (quan hệ đơn điệu theo thứ
hạng) cao nhất với log giá. Ba nhóm yếu tố quyết định giá là **chất lượng** (`OverallQual`, mạnh nhất), **diện tích**
(`GrLivArea`, garage, tầng hầm) và **tuổi nhà** (`YearBuilt`).

**Bảng 2.4. Tương quan với `log1p(SalePrice)` – 8 biến số mạnh nhất**

| Biến | Ý nghĩa | Pearson | Spearman |
|---|---|---:|---:|
| `OverallQual` | Chất lượng tổng thể (1–10) | 0,812 | 0,802 |
| `GrLivArea` | Diện tích ở trên mặt đất | 0,715 | 0,724 |
| `GarageCars` | Sức chứa garage (số xe) | 0,685 | 0,686 |
| `GarageArea` | Diện tích garage | 0,661 | 0,639 |
| `TotalBsmtSF` | Diện tích tầng hầm | 0,637 | 0,595 |
| `1stFlrSF` | Diện tích tầng 1 | 0,606 | 0,566 |
| `FullBath` | Số phòng tắm đầy đủ | 0,582 | 0,625 |
| `YearBuilt` | Năm xây | 0,578 | 0,644 |

Có 9 biến gần như không tương quan tuyến tính với giá (|r| < 0,1), trong đó có `YrSold`, `MoSold` và `OverallCond`
(r = −0,03, trái trực giác, có thể do nhà cũ được chấm tình trạng cao sau khi sửa). Vì tương quan chỉ xét từng biến
riêng lẻ và quan hệ tuyến tính, nhóm **không loại biến chỉ dựa vào hệ số tương quan**.

**Đa cộng tuyến.** Có 4 cặp biến tương quan rất cao, thực chất là cùng một thông tin đo hai lần: `GarageCars`–
`GarageArea` (r = 0,89), `GrLivArea`–`TotRmsAbvGrd` (0,83), `YearBuilt`–`GarageYrBlt` (0,82), `TotalBsmtSF`–`1stFlrSF`
(0,81). Với hồi quy tuyến tính thường, hệ số của hai biến trong cặp không ổn định, có thể đổi dấu; vì vậy nhóm ưu tiên
**Ridge/Lasso** (có điều chuẩn). Với mô hình cây, độ quan trọng bị chia giữa hai biến trong cặp, cần lưu ý khi đọc
feature importance ở Chương 4. Đây cũng là căn cứ cho đặc trưng tổng hợp `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`.

**Giá theo chất lượng tổng thể.** Giá trung vị tăng đều theo bậc `OverallQual`, từ 86.250 USD ở bậc 3 lên
414.431 USD ở bậc 10 (Hình 2.3). Trên thang USD, khoảng cách giữa các bậc ngày càng lớn (bậc 5→6 tăng khoảng
28 nghìn, bậc 8→9 khoảng 76 nghìn USD); trên thang log các bậc tăng gần như đều nhau, thêm một lý do để học trên log
giá. Bậc 1–2 chỉ có 3 căn nên dự đoán cho nhà chất lượng rất thấp sẽ kém tin cậy.

![Hình 2.3](../figures/eda_08_gia_theo_overallqual.png)

**Hình 2.3.** Giá bán theo `OverallQual` trên thang USD (trái) và thang log (phải).

## 2.6. Độ lệch của biến số

Có 18 biến số lệch mạnh (skewness > 0,75), nhưng `log1p` không phù hợp cho tất cả (Bảng 2.5). Với `LotArea`, sau khi
lấy log, tương quan với log giá tăng từ 0,26 lên 0,41. `log1p` không học tham số nên không gây rò rỉ; nhóm vẫn đặt nó
trong Pipeline (`FunctionTransformer`) để `predict.py` áp dụng giống hệt cho dữ liệu mới. Biến đổi này chủ yếu giúp mô
hình tuyến tính và k-NN; mô hình cây chỉ dựa vào thứ tự giá trị nên gần như không bị ảnh hưởng.

**Bảng 2.5. Phân loại biến lệch và cách xử lý**

| Loại | Biến | Tác dụng của `log1p` | Xử lý |
|---|---|---|---|
| Diện tích lệch, tỷ lệ bằng 0 không quá 58% | `LotArea`, `GrLivArea`, `1stFlrSF`, `LotFrontage`, `OpenPorchSF`, `MasVnrArea`, `WoodDeckSF`, `2ndFlrSF` | Độ lệch về gần 0 (`LotArea` 12,35 → −0,06) | Lấy `log1p` |
| Phần lớn bằng 0 (trên 85% số căn) | `PoolArea`, `MiscVal`, `3SsnPorch`, `LowQualFinSF`, `BsmtHalfBath`, `ScreenPorch`, `BsmtFinSF2`, `EnclosedPorch` | Gần như vô tác dụng (`PoolArea` 17,62 → 17,01) | Giữ nguyên; thông tin có/không giữ bằng cờ như `HasPool` |
| Đếm rời rạc, lệch ngược sau log | `KitchenAbvGr`, `BsmtUnfSF` | Không cải thiện (`BsmtUnfSF` 0,91 → −2,19) | Không lấy log |

## 2.7. Biến phân loại

**Mức ảnh hưởng.** Biến phân loại không tính được hệ số Pearson; nhóm dùng tỷ số tương quan
$\eta^2 = \sum_k n_k(\bar{z}_k - \bar{z})^2 / \sum_i (z_i - \bar{z})^2$, với $z = \log(1+y)$, $n_k$ và $\bar{z}_k$ là
số căn và log giá trung bình của nhóm $k$; η² là tỷ lệ phương sai của log giá được giải thích khi chia các căn theo
nhóm của biến. Mạnh nhất là `Neighborhood` (η² = 0,55: riêng vị trí giải thích hơn nửa biến động của log giá), tiếp
đến là các thang chất lượng `BsmtQual`, `KitchenQual` (0,45), `ExterQual` (0,44); yếu nhất là `Utilities`, `Street`
(≈ 0). η² bị thổi phồng ở biến có nhiều nhóm nhỏ nên chỉ dùng để xếp hạng sơ bộ.

**Khu phố.** Giá trung vị chênh 3,5 lần giữa khu rẻ nhất (`MeadowV`, 89.500 USD) và đắt nhất (`NridgHt`,
314.813 USD) (Hình 2.4). 25 khu phố không có thứ tự tự nhiên nên mã hóa **one-hot** (gán số 1…25 sẽ tạo thứ tự giả).
Một số khu rất ít mẫu (`Blueste` chỉ 1 căn) nên khi chia fold có thể gặp khu chưa thấy; bộ mã hóa cần
`handle_unknown="ignore"`. Nhóm không dùng target encoding (thay khu phố bằng giá trung bình của khu) vì dễ rò rỉ nhãn.

![Hình 2.4](../figures/eda_11_gia_theo_neighborhood.png)

**Hình 2.4.** Phân phối giá theo 25 khu phố, sắp xếp theo giá trung vị.

**Thang chất lượng Po < Fa < TA < Gd < Ex.** Năm cột `ExterQual`, `KitchenQual`, `BsmtQual`, `HeatingQC`, `FireplaceQu`
có giá trung vị tăng đều theo bậc (Hình 2.5), ví dụ `KitchenQual`: Fa 111.750 → TA 139.000 → Gd 202.150 → Ex 319.950
USD (Spearman 0,50–0,67); `GarageFinish` và `BsmtExposure` cũng tăng đều. EDA vì vậy đề xuất **mã hóa thứ bậc**
(`None = 0, Po = 1, …, Ex = 5`): mỗi cột chỉ cần một đặc trưng thay vì 5–6 cột one-hot mà vẫn giữ thứ tự.

![Hình 2.5](../figures/eda_12_gia_theo_bac_chat_luong.png)

**Hình 2.5.** Giá trung vị theo bậc chất lượng của 5 cột tăng đều theo bậc.

**Ngoại lệ `BsmtFinType1/2`.** Theo tài liệu, kiểu hoàn thiện tầng hầm có thứ tự Unf < LwQ < Rec < BLQ < ALQ < GLQ,
nhưng tầng hầm chưa hoàn thiện (`Unf`, 345 căn) lại có giá trung vị 167.500 USD, cao hơn `LwQ`–`ALQ` (138–149 nghìn
USD); Spearman chỉ 0,34. Nguyên nhân là nhà có tầng hầm `Unf` thường mới hơn và tốt hơn (năm xây trung vị 1977,
`OverallQual` 6) so với nhà có tầng hầm `LwQ`–`ALQ` (1953–1970, `OverallQual` 5): kiểu hoàn thiện bị lẫn với tuổi và
chất lượng nhà. `BsmtFinType2` gần như không liên quan đến giá (Spearman 0,06). Hai cột này vì vậy dùng **one-hot**.

**Mức hiếm.** One-hot toàn bộ 44 cột phân loại (kể cả `MSSubClass`) tạo khoảng 264 cột trong khi chỉ có 1.165 căn,
thêm một lý do dùng mô hình có điều chuẩn. Có 77 mức hiếm (dưới 1% số căn) ở 29 cột; chúng vừa gây lỗi khi gặp mức lạ ở
fold kiểm tra, vừa dễ gây quá khớp, nên được gộp bằng `min_frequency=0.01` của `OneHotEncoder` (đặt trong Pipeline vì
học từ dữ liệu).

## 2.8. Chiến lược tiền xử lý đã chốt

Các đề xuất từ EDA được kiểm chứng bằng **5-Fold CV chỉ trên tập train** (`KFold(5, shuffle=True, random_state=42)`,
RMSLE), **không dùng tập test**. Mỗi phương án đổi đúng một điểm so với Pipeline ban đầu, thử với Ridge, Lasso và
HistGB; nhận thay đổi khi hai mô hình tuyến tính tốt hơn đều qua các fold và HistGB không kém đi, còn kết quả trái chiều
hoặc không đổi thì giữ cách đơn giản hơn (Bảng 2.6).

**Bảng 2.6. Chênh lệch RMSLE so với Pipeline ban đầu (âm là tốt hơn; trong ngoặc: số fold tốt hơn trên 5)**

| Phương án | Ridge | Lasso | HistGB | Quyết định |
|---|---:|---:|---:|---|
| `BsmtFinType1/2` → one-hot | −0,0001 (3) | −0,0001 (4) | −0,0008 (4) | **Nhận** |
| `log1p` cho 8 biến lệch | −0,0033 (5) | −0,0019 (5) | 0,0000 (2) | **Nhận** |
| Bỏ `PoolQC`, giữ cờ `HasPool` | −0,0005 (4) | −0,0002 (3) | 0,0000 (0) | **Nhận** |
| Bỏ `Utilities`, `Street` | 0,0000 (2) | 0,0000 (2) | 0,0000 (0) | Không đổi → giữ |
| `MoSold`, `YrSold` dạng số | −0,0008 (4) | +0,0001 (1) | −0,0006 (3) | Trái chiều → giữ phân loại |
| Bỏ `GarageYrBlt` | −0,0001 (4) | 0,0000 (3) | +0,0009 (1) | Giữ, điền `YearBuilt` |

Gộp 3 thay đổi được nhận, RMSLE giảm từ 0,1138 xuống 0,1101 (Ridge), từ 0,1106 xuống 0,1086 (Lasso) và từ 0,1231
xuống 0,1223 (HistGB). Câu hỏi mã hóa thứ bậc hay one-hot cho các thang chất lượng cho kết quả trái chiều (one-hot tốt
hơn với Ridge/Lasso, kém hơn với HistGB) nên được đưa vào bước tinh chỉnh siêu tham số; khi tinh chỉnh, cả ba mô hình
đều chọn **one-hot**, vì vậy mô hình cuối dùng one-hot cho các cột này (Chương 4). Bảng 2.7 tổng hợp chiến lược cuối
cùng; thứ tự các bước trong Pipeline trình bày ở Chương 3.

**Bảng 2.7. Chiến lược tiền xử lý cuối cùng**

| Hạng mục | Quyết định | Căn cứ |
|---|---|---|
| Ngoại lai | Bỏ 3 căn `GrLivArea > 4000`, chỉ trên train, ngoài Pipeline | Mục 2.4 |
| Biến mục tiêu | Học trên `log1p(SalePrice)`, trả về USD bằng `expm1` | Mục 2.2 |
| Giá trị khuyết | Theo Bảng 2.2 | Mục 2.3 |
| Biến số lệch | 8 biến diện tích: điền trung vị → `log1p` → `StandardScaler` | Mục 2.6 |
| Biến số còn lại | Điền trung vị → `StandardScaler` | Mục 2.5 |
| Biến phân loại | `MSSubClass`, `MoSold`, `YrSold` coi là nhãn; one-hot với `handle_unknown="ignore"`, `min_frequency=0.01` | Mục 2.7 |
| Thang chất lượng | Ordinal hay one-hot là siêu tham số; mô hình cuối chọn one-hot | Mục 2.7, 2.8 |
| Cột bị bỏ | `PoolQC` (giữ cờ `HasPool`) | Mục 2.8 |
| Đặc trưng mới | `TotalSF`, `HouseAge`, `RemodAge`, `TotalBath`, `TotalPorchSF`; cờ `HasPool`, `Has2ndFloor`, `HasGarage`, `HasFireplace` | Mục 2.5 |

**Chống rò rỉ dữ liệu.** Mọi bước học tham số từ dữ liệu (trung vị `LotFrontage` theo khu phố, mode, trung vị điền
khuyết, trung bình và độ lệch chuẩn của `StandardScaler`, danh mục và ngưỡng gộp của `OneHotEncoder`) nằm trong
Pipeline, nên khi cross-validation chúng được học lại trên phần huấn luyện của từng fold, còn fold kiểm tra chỉ được
biến đổi. Tập test không được dùng để chọn bất kỳ bước tiền xử lý nào.

**Tiểu kết.** Giá nhà lệch phải nên mô hình học trên log giá. Phần lớn giá trị khuyết là thông tin "không có" đã được
kiểm chứng bằng dữ liệu; chỉ 4 cột khuyết thật và không xóa dòng hay cột nào. Chỉ 3 căn diện tích trên 4.000 ft² bị
loại khỏi tập train. Giá phụ thuộc mạnh nhất vào chất lượng, diện tích và khu phố; đa cộng tuyến và số cột lớn sau
one-hot định hướng nhóm dùng mô hình có điều chuẩn. Mọi đề xuất được chốt bằng cross-validation trên tập train và cài
trong Pipeline để không rò rỉ dữ liệu.

---

### Tài liệu tham khảo dùng trong Ch.1–2 (gửi Tiến Quang)

- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.
  *Journal of Statistics Education*, 19(3).
- Kaggle. *House Prices – Advanced Regression Techniques*.
  https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
- scikit-learn developers. *Common pitfalls and recommended practices – Data leakage*.
  https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn developers. *Column Transformer with Heterogeneous Data Sources*.
  https://scikit-learn.org/stable/modules/compose.html

### Ghi chú khi ghép (cho người ghép báo cáo, xóa khi nộp)

- Mọi con số lấy từ output của `03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb` (commit `2d583d4`) và
  `docs/thi_nghiem_25_11/ket_qua_so_sanh_phuong_an.csv`.
- Ch.2 dùng 5 hình. Nếu còn trang, có thể thêm `eda_07_heatmap_da_cong_tuyen.png` vào Mục 2.5; các hình khác trong
  `01_Report/figures/` (eda_02, 03, 04, 06, 09, 10) phù hợp cho phụ lục.
- Sơ đồ Pipeline (`eda_13_so_do_pipeline.png` hoặc `eda_14_pipeline_chot.png`) để ở Ch.3 theo cấu trúc đề bài.
