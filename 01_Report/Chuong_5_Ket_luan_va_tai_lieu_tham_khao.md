# Chương 5. Kết luận, hạn chế và hướng phát triển

> Bản nháp dựa trên kết quả đã lưu trong notebook 02 Mục 4–6 và các tài liệu bàn
> giao hiện có trong repo. Số liệu test được chép từ lần đánh giá cuối đã lưu;
> không dùng lại tập test để chọn hay chỉnh mô hình.

## 5.1. Kết luận

Đề tài xây dựng một quy trình dự đoán giá bán nhà Ames Housing từ các đặc trưng
về diện tích, chất lượng, vị trí và tình trạng căn nhà. Nguồn dữ liệu ban đầu là
các giao dịch tại Ames, Iowa trong giai đoạn 2006–2010; phiên bản Kaggle dùng
trong đề tài có 1.460 căn và 81 cột, trong đó `SalePrice` là mục tiêu [1, 2].

Nhóm so sánh bảy mô hình bằng 5-fold cross-validation trên train và chọn siêu
tham số bằng tìm kiếm chéo [6–9]. Cấu hình có RMSLE trung bình thấp nhất là
Lasso với
`alpha ≈ 0,0006813` và các biến chất lượng được one-hot mã hóa. Pipeline học
trên `log1p(SalePrice)` rồi chuyển dự đoán ngược về USD [3, 4]. Tách tiền xử lý
và mô hình trong Pipeline giúp các bước học tham số chỉ fit trên phần train của
từng fold [5].

Tập dữ liệu được chia cố định thành 1.168 căn train và 292 căn test. Ba căn có
`GrLivArea > 4.000 ft²` bị loại khỏi train theo quy tắc đã chốt; tập test được
giữ nguyên. Sau khi chọn mô hình bằng cross-validation, nhóm đánh giá test một
lần. Bảng dưới ghi lại kết quả đã lưu ở notebook 02 Mục 6.

| Chỉ số | 5-fold CV trên train sạch | Test độc lập, 292 căn | Đơn vị |
|---|---:|---:|---|
| RMSE | 19.387,81 | 21.865,81 | USD |
| MAE | 12.990,20 | 13.962,50 | USD |
| R² | 0,9338 | 0,9377 | Không thứ nguyên |
| RMSLE | 0,1073 | 0,1282 | Không thứ nguyên |

Trên tập test, RMSE có cùng đơn vị USD với giá và phạt sai số lớn mạnh hơn MAE;
MAE là trung bình độ lệch tuyệt đối. R² mô tả mức phù hợp với biến thiên giá
trong tập này, không phải phần trăm “độ chính xác”; RMSLE đo sai số trên thang
log và nhấn mạnh chênh lệch tương đối [9]. Vì các chỉ số đo những khía cạnh khác
nhau, R² test nhỉnh hơn CV trong khi RMSLE test cao hơn CV không mâu thuẫn. Các
giá trị này là kết quả trên một phép chia cố định, không phải cam kết cho mọi
khu vực hay giai đoạn khác.

Phân tích năm trường hợp có sai số log lớn nhất cho thấy chúng chiếm 41,3% tổng
bình phương sai số log trên test. Bốn căn có giá bán dưới 65.000 USD đều bị dự
đoán cao, với tỉ số giá dự đoán/giá thật từ khoảng 1,58 đến 2,48. Kết quả này
giải thích vì sao RMSLE có thể tăng đáng kể dù RMSE và MAE vẫn ở mức khác: sai
lệch vài chục nghìn USD tạo ra sai số theo tỉ lệ lớn hơn đối với nhà giá thấp.
Đây là dấu hiệu cần nghiên cứu thêm trên train hoặc trên một tập độc lập mới,
không phải căn cứ để loại các căn test hay chỉnh mô hình sau khi đã xem test.

Repo cũng có [phân tích phần dư OOF trên train](HoangAnh/Phan_tich_OOF_Lasso.md)
để xem sai số theo nhóm và từng căn. Đây là chẩn đoán bổ sung; không thay bảng
CV trung bình hay kết quả test.
Mỗi dự đoán OOF đến từ mô hình fit trên fold train tương ứng, nên chỉ số gộp
trên các dự đoán này có thể khác trung bình các chỉ số theo fold [10].

Mã nguồn đóng gói bước xử lý missing, tạo đặc trưng, mã hóa, chuẩn hóa và Lasso
trong cùng một Pipeline. `best_model.joblib` có thể được nạp qua `predict.py`;
ứng dụng Streamlit hỗ trợ nhập một căn hoặc tải CSV để dự đoán hàng loạt. Kết quả
được hiển thị theo USD và có thể tải về dưới dạng CSV [11, 12].

## 5.2. Hạn chế

1. **Phạm vi dữ liệu hẹp theo địa lý và thời gian.** Dữ liệu gốc mô tả các giao
   dịch nhà ở tại Ames, Iowa trong giai đoạn 2006–2010 [1]. Bộ Kaggle dùng ở đây
   là một tập con 1.460 căn [2], nên kết quả không thể tự động suy rộng sang thị
   trường hiện tại, địa phương khác hoặc phân khúc nhà khác.
2. **Đánh giá dựa trên một holdout cố định.** Tập test gồm 292 căn và chỉ được
   dùng một lần. Kết quả chưa thay thế được kiểm định theo thời gian hoặc kiểm
   định trên dữ liệu ngoài Ames. Việc giữ test tách biệt làm ước lượng cuối
   khách quan hơn, nhưng một phép chia vẫn có độ bất định lấy mẫu [5].
3. **Sai số không đồng đều giữa các nhóm.** Phân tích test nêu trên cho thấy một
   số căn giá thấp bị dự đoán cao đáng kể. Các chỉ số tổng hợp không mô tả đầy đủ
   rủi ro của từng nhóm giá hoặc từng căn nhà.
4. **Một số đặc trưng chỉ có sau giao dịch.** Những trường như năm bán và một số
   tình trạng giao dịch có thể chưa biết khi cần ước tính trước khi bán. Khi
   chuyển sang bài toán triển khai thực tế, nhóm phải xác định rõ thời điểm dự
   đoán và chỉ sử dụng thông tin có thể biết tại thời điểm đó.
5. **Giá trị mặc định của giao diện làm giảm mức cá nhân hóa.** Form đơn căn chỉ
   cho nhập 15 đặc trưng; các cột còn lại được điền bằng trung vị/mode của train.
   Đây là cách hoàn thiện demo, không thay thế bộ thông tin đầy đủ của căn nhà.
    Với CSV, giá trị phân loại chưa thấy trong train hoặc số ngoài khoảng train
    được cảnh báo; `YearRemodAdd > YrSold` cũng được cảnh báo nhưng không chặn dự đoán.
    Kết quả ngoài phạm vi train vẫn cần được diễn giải thận trọng.

## 5.3. Hướng phát triển

1. **Kiểm định ngoài mẫu theo thời gian và địa bàn.** Bổ sung dữ liệu giao dịch
   mới, thống nhất đơn vị và định nghĩa biến, sau đó đánh giá trên một tập độc
   lập phù hợp với nơi dự định sử dụng.
2. **Điều tra sai số của nhóm giá thấp.** Dùng dự đoán OOF trên train để tìm
   đặc trưng hoặc tình trạng thiếu dữ liệu liên quan đến các trường hợp bị dự
   đoán cao. Có thể so sánh các cách biến đổi mục tiêu, mô hình có trọng số hoặc
   mô hình theo phân khúc bằng cross-validation; chỉ mở tập test mới khi đã chốt
   quy trình.
3. **Báo cáo sai số theo nhóm cùng chỉ số tổng thể.** Theo dõi MAE, RMSE, RMSLE
   và bias theo khoảng giá, khu vực, chất lượng nhà; ghi rõ số mẫu mỗi nhóm để
   tránh kết luận từ nhóm quá nhỏ.
4. **Cải thiện hỗ trợ quyết định trong demo.** Giữ cảnh báo cho ô thiếu ở các
   trường pipeline có thể xử lý, hạng phân loại chưa thấy và giá trị ngoài khoảng
   train; từ chối ô thiếu ở đầu vào cần để tạo đặc trưng nhằm tránh coi thiếu là
   0. Ở phiên bản tiếp theo có thể bổ sung khoảng dự đoán sau khi xây dựng và
   kiểm định phương pháp định lượng bất định riêng.

## 5.4. Luồng sử dụng ứng dụng

Ứng dụng nạp `best_model.joblib` và tạo mặc định từ train split cố định sau khi
lọc ba ngoại lai; tập test không được dùng để tạo các mặc định. Ở tab **Ước tính
một căn**, người dùng nhập 15 đặc trưng và nhận giá dự đoán theo USD. Ở tab
**Dự đoán hàng loạt từ CSV**, tệp UTF-8 cần có đủ 79 đặc trưng như schema của
`train.csv`; `Id` được phép có hoặc không và `SalePrice` không được có. App kiểm
tra schema, ID, kiểu và miền giá trị, cảnh báo ô thiếu pipeline có thể xử lý,
giá trị ngoài phạm vi train và `YearRemodAdd > YrSold`; từ chối ô thiếu ở đầu vào
cần cho feature engineering cùng các thứ tự năm bất khả thi. App hiển thị phần xem
trước và cho tải kết quả. Quy trình này giúp
nhận biết lỗi đầu vào; nó không loại bỏ sai số vốn có của mô hình.

**Nguồn số liệu nội bộ:** [Notebook 02, Mục 4–6](../03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb),
[biểu đồ đánh giá test](figures/model_03_danh_gia_test_lasso.png),
[mô tả dữ liệu dự án](../03_SourceCode/data/README.md).

## Tài liệu tham khảo

[1] De Cock, D. (2011). “Ames, Iowa: Alternative to the Boston Housing Data as
an End of Semester Regression Project.” *Journal of Statistics Education*,
19(3). https://doi.org/10.1080/10691898.2011.11889627

[2] Kaggle. *House Prices: Advanced Regression Techniques — Data*.
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
(truy cập 10/12/2026).

[3] scikit-learn Developers. *Lasso — scikit-learn 1.9.1 API Reference*.
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html

[4] scikit-learn Developers. *TransformedTargetRegressor — scikit-learn 1.9.1
API Reference*.
https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html

[5] scikit-learn Developers. *Common pitfalls and recommended practices —
scikit-learn 1.9.1 User Guide*.
https://scikit-learn.org/stable/common_pitfalls.html

[6] scikit-learn Developers. *Pipelines and composite estimators — scikit-learn
1.9.1 User Guide*.
https://scikit-learn.org/stable/modules/compose.html

[7] scikit-learn Developers. *Cross-validation: evaluating estimator performance —
scikit-learn 1.9.1 User Guide*.
https://scikit-learn.org/stable/modules/cross_validation.html

[8] scikit-learn Developers. *Tuning the hyper-parameters of an estimator —
scikit-learn 1.9.1 User Guide*.
https://scikit-learn.org/stable/modules/grid_search.html

[9] scikit-learn Developers. *Metrics and scoring: quantifying the quality of
predictions — scikit-learn 1.9.1 User Guide*.
https://scikit-learn.org/stable/modules/model_evaluation.html

[10] scikit-learn Developers. *cross_val_predict — scikit-learn 1.9.1 API
Reference*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html

[11] Streamlit. *st.file_uploader API Reference*.
https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader

[12] Streamlit. *st.download_button API Reference*.
https://docs.streamlit.io/develop/api-reference/widgets/st.download_button

> Danh mục trên gộp nguồn dữ liệu và tài liệu kỹ thuật đã được ghi nhận trong
> repo. Khi ghép Chương 1–4, chỉ giữ các nguồn thực sự được trích trong nội dung
> cuối và bổ sung tài liệu nhóm đã dùng nhưng chưa được lưu trong repo.
