# Bản nháp Chương 3 và Chương 4 phần Hoàng Anh

**Đề tài:** Dự đoán giá nhà Ames Housing.  
**Người phụ trách:** Dương Hoàng Anh — MSSV 0364169.  
**Hạn bàn giao:** 11/12/2026.

Bản nháp gồm nguyên lý toán học của các mô hình cho Chương 3 và phân tích lỗi, mức độ quan trọng đặc trưng cho Chương 4. Phần thiết kế Pipeline do Hinh phụ trách; phần thiết kế CV và tinh chỉnh do Quang Anh phụ trách. Số mục, bảng và hình dưới đây được đánh lại khi ghép báo cáo chung. Bản Word cùng nội dung: [Ch3_Ch4_nhap.docx](Ch3_Ch4_nhap.docx).

# Chương 3 Cơ sở thuật toán

## 3.1 Biểu diễn bài toán và biến mục tiêu

Gọi $x_i$ là 79 đặc trưng gốc của căn nhà thứ $i$, $y_i$ là giá bán bằng USD. Sau các bước xử lý trong Pipeline, $x_i$ trở thành vectơ số $u_i$ gồm các cột đã tạo đặc trưng, mã hóa và chuẩn hóa. Ký hiệu $m$ là số căn dùng để học ở một lần fit, $p$ là số cột sau xử lý. Số cột có thể khác giữa các fold vì các mức phân loại được học riêng trong mỗi fold; mô hình Lasso cuối có $p=283$.

Mọi mô hình trong thí nghiệm học biến mục tiêu đã biến đổi:

$$z_i=\ln(1+y_i),\qquad \hat y_i=\exp(\hat z_i)-1.$$

Trong code, `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` thực hiện hai chiều biến đổi [1](https://scikit-learn.org/1.9/modules/generated/sklearn.compose.TransformedTargetRegressor.html). Vì vậy `final_model.predict(X)` đã trả về USD. Không lấy `expm1` lần nữa. Khi dự đoán không âm, bình phương RMSLE chính là trung bình bình phương sai số trên thang log; việc học trên log phù hợp với chỉ số chính của nhóm. Tuy nhiên, tối ưu trên log không đồng thời tối ưu MAE hoặc RMSE bằng USD.

Với mô hình tuyến tính, dự đoán trên thang log có dạng:

$$\hat z_i=b+\sum_{j=1}^{p}w_j u_{ij}.$$

Trong đó $b$ là hệ số chặn, $w_j$ là hệ số của cột đã xử lý thứ $j$. Chuẩn hóa các cột số giúp các đại lượng như diện tích và năm xây không chênh lệch thang đo quá lớn khi đưa vào mô hình tuyến tính hoặc phép tính khoảng cách [2](https://scikit-learn.org/stable/modules/linear_model.html). Trung bình và độ lệch chuẩn của scaler chỉ được học từ phần train của mỗi fold.

## 3.2 Baseline DummyRegressor

Nhóm dùng `DummyRegressor(strategy="mean")` bên trong cùng bộ biến đổi mục tiêu. Do đó baseline luôn trả về một giá trị:

$$\bar z=\frac{1}{m}\sum_{i=1}^{m}z_i,\qquad \hat y=\exp(\bar z)-1.$$

Đây là trung bình nhân của $1+y$ rồi trừ 1, không phải trung bình cộng giá bán USD. Baseline không dùng đặc điểm căn nhà để dự đoán; nó giúp kiểm tra mô hình học được thông tin hữu ích hay chỉ đạt mức dự đoán hằng số. Giá trị hằng được tính lại riêng trên phần train của từng fold.

## 3.3 Ridge và Lasso

### 3.3.1 Ridge với điều chuẩn L2

Ridge cân bằng độ khớp dữ liệu với độ lớn các hệ số. Theo quy ước của lớp `Ridge` trong scikit-learn, bài toán tối ưu là:

$$\min_{b,w}\left[\sum_{i=1}^{m}(z_i-b-\sum_{j=1}^{p}w_j u_{ij})^2+\alpha\sum_{j=1}^{p}w_j^2\right].$$

Hạng thứ nhất đo sai số; hạng thứ hai là phạt L2. Khi $\alpha$ tăng, mô hình bị phạt mạnh hơn vì dùng hệ số lớn. Ridge thường co hệ số về gần 0, không chủ động tạo nhiều hệ số đúng bằng 0 [3](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.Ridge.html). Cách này hữu ích khi nhiều cột cùng mang thông tin gần nhau, chẳng hạn các biến diện tích. Hệ số chặn $b$ không nằm trong phần phạt.

Trong `get_models()`, Ridge khởi đầu với `alpha=10`. Kết quả tuning lưu trong notebook chọn `alpha≈17,782794` và `ordinal="passthrough"`, tức các cột chất lượng dạng chữ đi qua nhánh one-hot. Tham số cuối được chọn bằng CV trên train.

### 3.3.2 Lasso với điều chuẩn L1

Lasso thay tổng bình phương hệ số bằng tổng trị tuyệt đối. Theo quy ước của lớp `Lasso`:

$$\min_{b,w}\left[\frac{1}{2m}\sum_{i=1}^{m}(z_i-b-\sum_{j=1}^{p}w_j u_{ij})^2+\alpha\sum_{j=1}^{p}|w_j|\right].$$

Phạt L1 có thể đưa một số hệ số về đúng 0, tạo nghiệm thưa. scikit-learn giải bài toán bằng coordinate descent, tức lần lượt cập nhật từng hệ số trong khi giữ các hệ số khác cố định [4](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.Lasso.html). Hệ số chặn cũng không bị phạt. Vì Ridge và Lasso dùng hệ số nhân trước phần sai số khác nhau, không so trực tiếp hai giá trị `alpha` để kết luận mô hình nào bị phạt mạnh hơn.

Lasso khởi đầu với `alpha=0.001`, `max_iter=20000`. Mô hình cuối chọn `alpha=0.0006812920690579609` và `ordinal="passthrough"`. Trong 283 cột sau xử lý, 103 hệ số khác 0 và 180 hệ số bằng 0. Đây là số cột đã mã hóa, không phải số biến gốc bị xóa. Một biến gốc có thể tạo nhiều cột one-hot hoặc tham gia đặc trưng tổng hợp.

Ridge và Lasso đều vẫn là mô hình tuyến tính theo $u$. Những quan hệ như log diện tích, tuổi nhà hay tổng diện tích được biểu diễn nhờ các bước biến đổi trước mô hình. Điều chuẩn hỗ trợ kiểm soát độ phức tạp; không bảo đảm mọi quan hệ thực tế đã được mô tả đầy đủ.

## 3.4 Hồi quy K láng giềng gần nhất

KNN dự đoán từ các căn train gần căn cần định giá nhất trong không gian đặc trưng đã xử lý. Với khoảng cách Euclid:

$$d(u,v)=\sqrt{\sum_{j=1}^{p}(u_j-v_j)^2}.$$

Code dùng `KNeighborsRegressor(n_neighbors=7, weights="distance")`. Với các khoảng cách khác 0, dự đoán trên log là:

$$\hat z(u)=\frac{\sum_{i\in N_7(u)} z_i/d(u,u_i)}{\sum_{i\in N_7(u)}1/d(u,u_i)}.$$

$N_7(u)$ là tập 7 láng giềng; căn gần hơn có trọng số lớn hơn. Nếu có khoảng cách bằng 0, chỉ các láng giềng trùng vị trí đó đóng góp vào dự đoán [5](https://scikit-learn.org/1.9/modules/generated/sklearn.neighbors.KNeighborsRegressor.html). KNN ít áp đặt dạng hàm toàn cục, nhưng phụ thuộc cách đo khoảng cách và có thể kém hiệu quả khi số chiều lớn [6](https://scikit-learn.org/stable/modules/neighbors.html#nearest-neighbors-regression).

Pipeline chuẩn hóa cột số trước khi tính khoảng cách. Các cột one-hot vẫn góp vào khoảng cách; việc chuẩn hóa không tự bảo đảm các căn gần nhau về số học cũng tương đương hoàn toàn về giá trị bất động sản. KNN trong notebook mới được so sánh ở cấu hình khởi đầu, chưa có kết quả tuning riêng.

## 3.5 Cây quyết định hồi quy

Cây chia dữ liệu bằng các điều kiện dạng $u_j\le t$. Với một cách chia thành hai nút con $L$ và $R$, tiêu chí sai số bình phương chọn phép chia làm nhỏ nhất:

$$Q(L,R)=\sum_{i\in L}(z_i-\bar z_L)^2+\sum_{i\in R}(z_i-\bar z_R)^2.$$

$\bar z_L$, $\bar z_R$ là trung bình log giá trong hai nút. Quá trình tiếp tục cho đến khi đạt điều kiện dừng; căn mới đi theo các nhánh tới một lá và nhận trung bình log giá tại lá đó [7](https://scikit-learn.org/1.9/modules/generated/sklearn.tree.DecisionTreeRegressor.html).

Nhóm dùng `DecisionTreeRegressor(max_depth=8, random_state=42)`. Giới hạn độ sâu giúp hạn chế cây ghi nhớ quá chi tiết dữ liệu train. Cây biểu diễn được quan hệ phi tuyến và tương tác giữa biến, nhưng một cây đơn lẻ có thể thay đổi nhiều khi dữ liệu học thay đổi [8](https://scikit-learn.org/stable/modules/tree.html). Dự đoán cuối vẫn qua `expm1`; trung bình log tại lá không phải trung bình cộng giá USD. Notebook chưa có tuning riêng cho cây quyết định.

## 3.6 Random Forest

Random Forest kết hợp nhiều cây hồi quy. Mỗi cây thường học trên một mẫu bootstrap: lấy mẫu có hoàn lại từ tập train. Dự đoán là trung bình kết quả các cây:

$$\hat z(u)=\frac{1}{B}\sum_{b=1}^{B}T_b(u),\qquad \hat y(u)=\exp(\hat z(u))-1.$$

$B$ là số cây; $T_b$ dự đoán log giá của cây thứ $b$. Trung bình nhiều cây giúp giảm dao động so với một cây đơn lẻ [9](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.RandomForestRegressor.html). Trong bài này, không lấy trung bình giá USD đã đổi ngược riêng từng cây.

Cấu hình khởi đầu có `n_estimators=300`, `random_state=42`, `n_jobs=-1`. Code không đặt `max_features`, nên theo mặc định của phiên bản đang dùng, giá trị là `1.0`: mỗi nút xét toàn bộ cột khi tìm phép chia. Vì vậy không mô tả cấu hình hiện tại là mỗi nút luôn lấy ngẫu nhiên một tập con đặc trưng. Notebook đã so sánh Random Forest bằng CV, nhưng chưa có kết quả tuning riêng cho mô hình này.

## 3.7 Gradient Boosting và bản histogram

Gradient Boosting xây cây tuần tự. Mỗi cây bổ sung thông tin để giảm lỗi của tổ hợp trước đó, theo dạng:

$$F_0(u)=\bar z,\qquad F_t(u)=F_{t-1}(u)+\eta h_t(u).$$

Với mất mát bình phương $\ell(z,F)=\tfrac12(z-F)^2$, gradient âm theo dự đoán bằng $z-F$. Vì vậy có thể hiểu cây mới đang học cách sửa sai trên thang log. $\eta$ là learning rate, điều khiển mức đóng góp của mỗi cây. Đây là công thức khái quát; bộ học thực tế còn dùng quy tắc chọn nút, giá trị lá và điều chuẩn.

Nhóm dùng `HistGradientBoostingRegressor`, không dùng `GradientBoostingRegressor` thông thường. Bản histogram gom giá trị số vào các khoảng trước khi tìm điểm chia, giảm số ngưỡng phải xét [10](https://scikit-learn.org/1.9/modules/ensemble.html#histogram-based-gradient-boosting). Các tham số như `max_iter`, `max_leaf_nodes`, `min_samples_leaf` và `l2_regularization` kiểm soát số vòng, kích thước cây và độ phức tạp [11](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

Kết quả tuning trong notebook chọn `learning_rate=0.02`, `max_iter=1200`, `max_leaf_nodes=4`, `min_samples_leaf=5`, `l2_regularization=1.0`, `max_features=0.3`, `ordinal="passthrough"`. Mô hình này vẫn dùng Pipeline chung có impute và mã hóa, dù bản histogram có khả năng xử lý missing riêng. Số `max_iter=1200` là giới hạn cấu hình, không phải kết luận rằng mọi lần fit đều chắc chắn xây đủ 1.200 cây. Mô hình cuối được chọn trong thí nghiệm là Lasso.

# Chương 4 Phân tích lỗi và mức độ quan trọng đặc trưng

## 4.1 Phạm vi đánh giá và lựa chọn mô hình cuối

Nhóm chia 1.460 căn thành 1.168 căn train và 292 căn test với `random_state=42`. Quy tắc loại ngoại lai chỉ áp dụng cho train, còn 1.165 căn để huấn luyện và CV. Tập test giữ đủ 292 căn, gồm cả một căn có `GrLivArea > 4000`.

Trong giai đoạn phát triển, phần dư out-of-fold được tạo trên train bằng `cross_val_predict` với toàn bộ Pipeline. Mỗi căn nhận dự đoán từ mô hình không học căn đó trong fold tương ứng. Báo cáo này phân tích dự đoán của mô hình cuối ở Mục 6–7, tách biệt với kết quả OOF trước đó. Không gọi các chỉ số OOF của Lasso khởi đầu là chỉ số test của Lasso đã tuning.

**Bảng 4.1 Kết quả CV sau tuning trên train**

| Mô hình | RMSLE trung bình | Độ lệch chuẩn giữa fold | RMSE (USD) | MAE (USD) | R² |
|---|---:|---:|---:|---:|---:|
| Lasso | 0,1073 | 0,0150 | 19.387,81 | 12.990,20 | 0,9338 |
| Ridge | 0,1080 | 0,0139 | 19.629,48 | 13.145,55 | 0,9322 |
| HistGB | 0,1113 | 0,0153 | 20.900,84 | 13.262,47 | 0,9228 |

Nguồn: notebook 02, Mục 4, output `bang_tuning`. Các chỉ số là trung bình 5 fold, không phải điểm trên 292 căn test; độ lệch chuẩn giữa fold không phải khoảng tin cậy.

Lasso được chọn vì RMSLE CV trung bình thấp nhất trong các cấu hình đã thử. Chênh lệch với Ridge khoảng 0,0007, nhỏ hơn độ dao động giữa fold; kết quả chưa chứng minh Lasso vượt trội có ý nghĩa thống kê. Lasso còn cho phép xem trực tiếp hệ số khác 0 để giải thích mô hình. Bảng so sánh đầy đủ bảy mô hình và quá trình tìm tham số thuộc phần CV, tuning của Chương 4.

Mô hình cuối là Lasso ở Mục 3.3.2, fit trên toàn bộ 1.165 căn train. Sau khi chốt lựa chọn, nhóm đánh giá một lần trên test và lưu `models/best_model.joblib`.

**Bảng 4.2 Chỉ số test chính thức của Lasso cuối**

| Chỉ số | Giá trị | Cách đọc |
|---|---:|---|
| RMSE | 21.865,81 USD | Nhạy với các căn có sai số tuyệt đối lớn |
| MAE | 13.962,50 USD | Trung bình độ lệch tuyệt đối so với giá thật |
| R² | 0,9377 | So sánh tổng bình phương lỗi với dự đoán bằng trung bình giá thật của test |
| RMSLE | 0,1282 | Sai số gốc bình phương trung bình trên thang log, không có đơn vị USD |

Nguồn: notebook 02, Mục 6, output `bang_test`. RMSLE 0,1282 không có nghĩa mọi căn đều sai 12,82%; R² 0,9377 cũng không phải tỷ lệ số căn dự đoán đúng. RMSE lớn hơn MAE cho thấy các sai lệch lớn ảnh hưởng đáng kể đến trung bình bình phương lỗi.

## 4.2 Định nghĩa và biểu đồ phần dư

Đặt phần dư bằng giá thật trừ giá dự đoán:

$$e_i=y_i-\hat y_i,\qquad e_i^{\log}=\ln(1+y_i)-\ln(1+\hat y_i).$$

$e_i>0$ nghĩa mô hình dự đoán thấp; $e_i<0$ nghĩa dự đoán cao. Ví dụ minh họa: giá thật 200.000 USD, dự đoán 180.000 USD thì phần dư là +20.000 USD. Phần dư log thuận tiện để quan sát độ lệch theo tỷ lệ và liên hệ với RMSLE. Đây là bài toán hồi quy giá liên tục nên dùng residual plot; không dùng ROC-AUC dành cho đánh giá phân loại.

![Phần dư trên tập test](../figures/model_06_phan_du_lasso_cuoi.png)

**Hình 4.1 Phần dư theo giá dự đoán và phân phối phần dư log của 292 căn test.** Nguồn: notebook 02, Mục 7.3; `model_06_phan_du_lasso_cuoi.png`.

Ở đồ thị trái, đường ngang 0 là mốc dự đoán khớp giá thật. Nhiều điểm tập trung quanh mốc này, song vẫn có các điểm xa trên 100.000 USD về trị tuyệt đối. Khoảng phân tán USD lớn hơn ở một số căn dự đoán giá cao; đồ thị gợi ý sai số chưa đồng đều theo mức giá. Đây là nhận xét trực quan, chưa phải kết luận từ kiểm định phương sai.

Ở đồ thị phải, phần lớn phần dư log nằm gần 0, nhưng có đuôi âm dài, phù hợp với một số căn bị dự đoán cao hơn giá thật nhiều lần. Không suy ra phần dư có phân phối chuẩn chỉ vì biểu đồ tập trung quanh 0. Bias trung bình trên test là **+1.315,17 USD**, trong khi MAE là **13.962,50 USD** và trung vị sai số tuyệt đối là **9.231,71 USD**. Bias nhỏ hơn nhiều MAE vì lỗi âm và dương có thể triệt tiêu; bias nhỏ không có nghĩa từng căn được dự đoán sát.

## 4.3 Sai số theo nhóm giá khu phố và chất lượng

Với nhóm $G$ gồm $n_G$ căn, các thống kê dùng trong `group_errors` là:

$$\operatorname{Bias}_G=\frac{1}{n_G}\sum_{i\in G}e_i,\qquad \operatorname{MAE}_G=\frac{1}{n_G}\sum_{i\in G}|e_i|.$$

Nhóm giá được tạo từ **giá thật** với khoảng trái đóng, phải mở. Cột số mẫu cần đi cùng chỉ số để tránh kết luận quá mạnh từ nhóm ít căn.

**Bảng 4.3 Sai số theo giá thật trên test**

| Khoảng giá thật (USD) | Số căn | Bias (USD) | MAE (USD) | RMSE (USD) |
|---|---:|---:|---:|---:|
| Dưới 100.000 | 26 | −12.949,63 | 16.018,57 | 21.570,96 |
| Từ 100.000 đến dưới 150.000 | 113 | +404,22 | 9.488,52 | 15.684,28 |
| Từ 150.000 đến dưới 200.000 | 71 | −1.610,09 | 11.177,73 | 13.824,52 |
| Từ 200.000 đến dưới 300.000 | 58 | +2.235,02 | 16.521,08 | 22.943,09 |
| Từ 300.000 trở lên | 24 | +27.488,65 | 34.855,11 | 48.137,81 |

Nguồn: `Phan_tich_cuoi/sai_so_khoang_gia.csv`. Tổng số mẫu là 292.

Nhóm dưới 100.000 USD có bias âm, tức mô hình dự đoán cao hơn giá thật trung bình. Nhóm từ 300.000 USD có bias dương và MAE cao nhất, tức dự đoán thấp hơn giá thật trung bình với lỗi USD lớn. Đây là xu hướng trên tập test hiện tại, không phải công thức cộng hoặc trừ giá để sửa dự đoán. Việc nhóm được chia theo giá thật cũng cần được giữ trong cách diễn giải; giá thật không có sẵn khi triển khai dự đoán căn mới.

**Bảng 4.4 Năm khu phố có MAE lớn nhất trên test**

| Neighborhood | Số căn | Bias (USD) | MAE (USD) |
|---|---:|---:|---:|
| NridgHt | 16 | +17.759,01 | 33.418,39 |
| NoRidge | 8 | +26.058,18 | 31.036,96 |
| StoneBr | 5 | +8.350,60 | 29.101,51 |
| ClearCr | 9 | +2.383,41 | 28.361,55 |
| Crawfor | 7 | +17.894,59 | 27.813,30 |

Nguồn: `Phan_tich_cuoi/sai_so_neighborhood.csv`, lấy năm dòng đầu theo MAE giảm dần. Nhiều nhóm có ít hơn 10 căn; thứ hạng chỉ mô tả mẫu đang có. MAE bằng USD còn phụ thuộc mức giá của nhóm, nên không dùng bảng này để khẳng định khu phố nào luôn khó dự đoán hơn theo tỷ lệ.

Theo `sai_so_overallqual.csv`, nhóm `OverallQual=9` có 7 căn, MAE **39.002,89 USD** và bias **+31.852,85 USD**. Nhóm chất lượng 5 và 6 có nhiều mẫu hơn, lần lượt 89 và 63 căn, MAE **10.721,11 USD** và **10.029,90 USD**. Các nhóm chất lượng cực thấp hoặc cao có ít mẫu nên ước lượng lỗi kém ổn định hơn. Không suy ra chỉ riêng chất lượng đã gây ra chênh lệch lỗi vì các nhóm còn khác về diện tích, vị trí và giá bán.

## 4.4 Các căn dự đoán sai nhiều nhất

Xếp hạng sai số USD và sai số log trả lời hai câu hỏi khác nhau. Theo sai số USD, căn Id **899** có giá thật 611.657 USD, dự đoán 490.137,63 USD, lệch **+121.519,37 USD**; đây là sai số tuyệt đối lớn nhất. Id **775** lệch **+109.432,47 USD**, còn Id **589** lệch **−106.097,59 USD**. Danh sách đủ nằm trong `top20_sai_usd.csv`.

**Bảng 4.5 Năm căn có trị tuyệt đối sai số log lớn nhất**

| Id | Khu phố | Giá thật (USD) | Dự đoán (USD) | Dự đoán / giá thật |
|---|---|---:|---:|---:|
| 31 | IDOTRR | 40.000 | 99.014,27 | 2,4754 |
| 813 | IDOTRR | 55.993 | 103.998,98 | 1,8574 |
| 589 | ClearCr | 143.000 | 249.097,59 | 1,7419 |
| 917 | IDOTRR | 35.311 | 58.791,61 | 1,6650 |
| 1433 | OldTown | 64.500 | 102.090,95 | 1,5828 |

Nguồn: `Phan_tich_cuoi/top5_sai_log_boi_canh.csv`. Cả năm căn đều bị dự đoán cao; tỷ số 2,4754 nghĩa dự đoán bằng khoảng 2,48 lần giá thật, không phải cao hơn 2,48%.

Năm căn này chiếm **41,3% tổng bình phương sai số log** trên 292 căn test. Ba căn thuộc IDOTRR. Id 917 có `OverallQual=2`, `OverallCond=3`, diện tích ở 480 ft². Điều kiện giao dịch cũng khác nhau: Id 813 là `Alloca`, Id 589 là `Partial`, Id 917 là `Abnorml`, còn Id 31 và 1433 là `Normal`.

Các đặc điểm trên cung cấp bối cảnh cho trường hợp sai nhiều; dữ liệu chưa xác định nguyên nhân đầy đủ của giá bán thấp hoặc giao dịch bất thường. Không loại các căn này chỉ vì chúng làm tăng lỗi. Chỉ số test chính thức ở Bảng 4.2 vẫn tính đủ 292 căn.

## 4.5 Diễn giải hệ số của Lasso cuối

Tên cột được lấy từ `prep.get_feature_names_out()` và ghép đúng thứ tự với `model.coef_`. Kết quả có **283 hệ số**, gồm **103 khác 0** và **180 bằng 0**. Biểu đồ sau chọn 20 hệ số có trị tuyệt đối lớn nhất.

![Hệ số Lasso cuối](../figures/model_04_he_so_lasso.png)

**Hình 4.2 Hai mươi hệ số có trị tuyệt đối lớn nhất của Lasso cuối.** Nguồn: notebook 02, Mục 7.1; `model_04_he_so_lasso.png`.

Các hệ số dương lớn gồm `num__TotalSF` (**0,079144**), `cat__Neighborhood_Crawfor` (**0,078271**), `cat__Exterior1st_BrkFace` (**0,077890**) và `log__GrLivArea` (**0,075261**). `cat__SaleCondition_Abnorml` có hệ số âm khoảng **−0,060457**.

Hệ số tác động lên `log1p(SalePrice)` và gắn với đơn vị cột đã xử lý. Các cột số đã chuẩn hóa còn cột one-hot là cờ 0/1, nên không đọc hệ số thành mức tăng USD hoặc so trực tiếp mọi độ lớn như cùng một đơn vị đo. Dấu hệ số cho biết chiều thay đổi dự đoán khi cột đã biến đổi tăng và các cột khác giữ nguyên; với các đặc trưng ràng buộc nhau, giả định giữ nguyên đó chỉ là cách đọc mô hình, chưa phải thay đổi thực tế của căn nhà.

Hệ số 0 không chứng minh biến gốc vô ích. Ví dụ `num__TotalBsmtSF` có hệ số bằng 0 nhưng `TotalBsmtSF` vẫn tham gia `TotalSF`; ở phần tiếp theo, xáo trộn biến gốc này vẫn làm tăng RMSLE. Các biến diện tích tương quan có thể chia sẻ hoặc thay thế thông tin. Nhóm giữ nguyên Pipeline, không dùng danh sách hệ số 0 để chọn lại biến sau khi đã xem test.

## 4.6 Permutation importance trên mô hình đã cố định

Permutation importance đo mức giảm chất lượng dự đoán khi xáo trộn một cột. Với scorer âm RMSLE trong code, importance được đọc thành:

$$I_j=\frac{1}{K}\sum_{k=1}^{K}\left[\operatorname{RMSLE}_{j,k}^{\mathrm{shuffle}}-\operatorname{RMSLE}_{\mathrm{goc}}\right],\qquad K=10.$$

Giá trị dương lớn nghĩa lỗi tăng nhiều khi thông tin cột đó bị phá vỡ. Phép thử được lặp 10 lần với seed 42; thanh sai số trên hình là độ lệch chuẩn giữa các lần xáo trộn, không phải khoảng tin cậy [12](https://scikit-learn.org/1.9/modules/permutation_importance.html).

![Permutation importance](../figures/model_05_permutation_lasso.png)

**Hình 4.3 Permutation importance của Lasso cố định trên test.** Nguồn: notebook 02, Mục 7.2; `model_05_permutation_lasso.png`.

**Bảng 4.6 Năm biến gốc đứng đầu theo mức tăng RMSLE**

| Biến gốc | Tăng RMSLE trung bình | Độ lệch chuẩn xáo trộn |
|---|---:|---:|
| GrLivArea | 0,048048 | 0,004540 |
| OverallQual | 0,037068 | 0,004052 |
| YearBuilt | 0,025109 | 0,003370 |
| 1stFlrSF | 0,019480 | 0,002299 |
| TotalBsmtSF | 0,018094 | 0,001755 |

Nguồn: `Phan_tich_cuoi/permutation_test.csv`, gồm đủ 79 biến gốc. Với `GrLivArea`, RMSLE sau xáo trộn trung bình xấp xỉ **0,1763**, bằng mức gốc khoảng 0,1282 cộng mức tăng 0,048048. Đây là chênh lệch điểm RMSLE, không phải mức tăng 4,8048% giá nhà.

Phép xáo trộn thực hiện trên cột thô rồi dự đoán qua **toàn bộ Pipeline**. Do đó xáo trộn `YearBuilt` còn làm thay đổi `HouseAge`; xáo trộn diện tích còn ảnh hưởng đặc trưng tổng diện tích. Kết quả đo ảnh hưởng qua cả luồng xử lý, không chỉ một hệ số riêng.

Các biến đứng đầu cho thấy mô hình dựa nhiều vào diện tích, chất lượng và năm xây trên mẫu đánh giá này. Biến tương quan có thể làm importance riêng lẻ thấp vì thông tin vẫn còn ở cột khác; xáo trộn cũng có thể tạo tổ hợp đặc trưng ít gặp trong thực tế. Importance không đo tác động nhân quả. Giá trị gần 0 hoặc âm không tự động là lý do bỏ biến.

Mục 7 dùng test để giải thích hậu kiểm **sau khi mô hình đã chốt**, không fit lại hoặc chọn tham số, đặc trưng theo kết quả xáo trộn. Nếu dùng phát hiện này để sửa mô hình, cần đánh giá thay đổi bằng CV trên train và có một tập đánh giá độc lập mới để đưa ra kết luận cuối.

## 4.7 Vì sao Lasso được chọn và giới hạn kết luận

Trong phạm vi thí nghiệm, Lasso đạt RMSLE CV trung bình thấp nhất và có cấu trúc hệ số tương đối dễ xem xét. Log mục tiêu, các phép log diện tích, đặc trưng tổng hợp và phạt L1 là những thành phần có thể giúp mô hình tuyến tính biểu diễn quan hệ giá nhà và kiểm soát số hệ số. Tuy nhiên chưa có thí nghiệm loại bỏ lần lượt từng bước để đo đóng góp riêng, nên đây là cách giải thích phù hợp với cấu trúc mô hình, chưa phải bằng chứng rằng một thành phần duy nhất gây ra kết quả tốt.

Ridge gần ngang Lasso; các mô hình chưa được tuning với ngân sách tương đương. Kết quả không đủ để kết luận mô hình tuyến tính luôn tốt hơn Random Forest hoặc Gradient Boosting trên mọi dữ liệu. Trên test hiện tại, giá cực thấp, giá cao và một số giao dịch đặc biệt vẫn có sai lệch lớn. Dữ liệu Ames giai đoạn 2006–2010 cũng giới hạn khả năng áp dụng trực tiếp sang thị trường hoặc thời điểm khác.

Các hướng phát triển gồm kiểm tra độ ổn định qua các lần chia CV trên train, đánh giá bổ sung sai số tương đối theo nhóm và thiết kế thử nghiệm loại bỏ từng bước biến đổi. Những thử nghiệm mới phải tách khỏi kết quả test đã công bố; không điều chỉnh mô hình rồi tiếp tục báo điểm trên cùng test như một đánh giá hoàn toàn mới và độc lập.

# Tài liệu tham khảo cho hai phần

Các nguồn scikit-learn dưới đây được đối chiếu ngày 11/12/2026. Mã nguồn và số liệu thực nghiệm lấy từ repo của nhóm; công thức được diễn giải theo tài liệu chính thức.

1. [scikit-learn 1.9 TransformedTargetRegressor](https://scikit-learn.org/1.9/modules/generated/sklearn.compose.TransformedTargetRegressor.html).
2. [scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html).
3. [scikit-learn 1.9 Ridge](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.Ridge.html).
4. [scikit-learn 1.9 Lasso](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.Lasso.html).
5. [scikit-learn 1.9 KNeighborsRegressor](https://scikit-learn.org/1.9/modules/generated/sklearn.neighbors.KNeighborsRegressor.html).
6. [scikit-learn Nearest Neighbors Regression](https://scikit-learn.org/stable/modules/neighbors.html#nearest-neighbors-regression).
7. [scikit-learn 1.9 DecisionTreeRegressor](https://scikit-learn.org/1.9/modules/generated/sklearn.tree.DecisionTreeRegressor.html).
8. [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html).
9. [scikit-learn 1.9 RandomForestRegressor](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.RandomForestRegressor.html).
10. [scikit-learn 1.9 Histogram Based Gradient Boosting](https://scikit-learn.org/1.9/modules/ensemble.html#histogram-based-gradient-boosting).
11. [scikit-learn 1.9 HistGradientBoostingRegressor](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).
12. [scikit-learn 1.9 Permutation Feature Importance](https://scikit-learn.org/1.9/modules/permutation_importance.html).

Nguồn thực nghiệm nội bộ:

- [Notebook 02](../../03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb), Mục 3–7: mô hình, CV, tham số đã chọn, đánh giá test và phân tích.
- [src/pipeline.py](../../03_SourceCode/src/pipeline.py): `get_models`, `build_pipeline`, bộ biến đổi mục tiêu.
- [src/transformers.py](../../03_SourceCode/src/transformers.py): đặc trưng tổng hợp được dùng trong Pipeline thật.
- [src/analysis.py](../../03_SourceCode/src/analysis.py): định nghĩa phần dư, sai số theo nhóm, hệ số và permutation importance.
- [Bảng kết quả cuối](Phan_tich_cuoi/): mười CSV; [bàn giao Mục 7](Phan_tich_mo_hinh_cuoi.md): diễn giải và bản đồ file.
- [Bàn giao OOF trên train](Phan_tich_OOF_Lasso.md): kết quả giai đoạn phát triển, tách biệt với test cuối.
