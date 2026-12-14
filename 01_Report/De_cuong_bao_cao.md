# Đề cương báo cáo: Dự đoán giá nhà Ames Housing

Đề cương này bám theo rubric, cấu trúc notebook và phân công trong `README.md`.
Khi viết báo cáo chính thức, số liệu và hình phải lấy từ output đã lưu trong
notebook hoặc các tài liệu bàn giao bên dưới; không tự điền số chưa có nguồn.

## Chương 1. Giới thiệu bài toán và dữ liệu

1. Bối cảnh và lý do chọn bài toán định giá nhà.
2. Mục tiêu: dự đoán `SalePrice` từ thông tin đặc trưng của căn nhà.
3. Phạm vi: Ames Housing, đơn vị giá USD, bài toán hồi quy có giám sát.
4. Nguồn và mô tả dữ liệu: Kaggle House Prices; dẫn nguồn bộ dữ liệu gốc De Cock (2011).
5. Các chỉ số sử dụng: RMSE, MAE, R² và RMSLE; giải thích ngắn ý nghĩa của từng chỉ số.
6. Bố cục các chương.

**Nguồn nội bộ:** `03_SourceCode/data/README.md`, phần tổng quan trong `README.md`.
**Phụ trách nội dung:** Lưu Ngọc Tuấn Anh.

## Chương 2. Khám phá dữ liệu và tiền xử lý

1. Quy mô, kiểu dữ liệu và nhóm biến của bộ dữ liệu.
2. Phân phối `SalePrice`, biến số/phân loại và các quan hệ nổi bật với giá.
3. Phân tích giá trị thiếu: phân biệt NA mang nghĩa “không có” với thiếu dữ liệu thật.
4. Nhận diện ngoại lai `GrLivArea > 4000` và lý do chỉ loại các mẫu này khỏi train.
5. Chia train/test cố định 80/20 (`random_state=42`); giữ nguyên test cho đánh giá cuối.
6. Chiến lược xử lý missing, mã hóa, chuẩn hóa và biến đổi log.
7. Đặc trưng tạo thêm: `TotalSF`, `HouseAge`, `RemodAge`, `TotalBath`, `TotalPorchSF` và các cờ hiện diện.

**Hình/bảng lấy từ:** `03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb` và
`01_Report/figures/eda_*.png`.
**Phụ trách nội dung:** Lưu Ngọc Tuấn Anh.

## Chương 3. Cơ sở mô hình và kiến trúc Pipeline

1. Bài toán hồi quy và mục tiêu học trên `log1p(SalePrice)`.
2. Nguyên lý các mô hình: Dummy, Ridge, Lasso, KNN, Decision Tree, Random Forest,
   HistGradientBoosting.
3. Sơ đồ Pipeline: `MissingHandler` → `OrdinalMapper` → `FeatureAdder` →
   `ColumnTransformer` → mô hình; nêu vai trò của từng bước.
4. Các nhánh tiền xử lý số thường, phân loại và biến lệch phải.
5. Vì sao đặt các bước học từ dữ liệu trong Pipeline giúp tránh rò rỉ giữa các fold.
6. Cách mô hình trả dự đoán về USD qua `TransformedTargetRegressor`.

**Nguồn nội bộ:** `03_SourceCode/src/transformers.py`,
`03_SourceCode/src/pipeline.py`, `03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb`.
**Phụ trách:** Dương Hữu Hinh (kiến trúc Pipeline), Dương Hoàng Anh (nguyên lý mô hình).

## Chương 4. Thiết kế thực nghiệm, kết quả và phân tích

1. Giao thức so sánh: train sạch, 5-Fold CV, cùng cách tính bốn chỉ số.
2. Bảng kết quả CV của bảy mô hình và nhận xét mô hình tốt nhất.
3. Tuning bằng GridSearchCV/RandomizedSearchCV; giải thích không dùng test để chọn tham số.
4. Validation curve và learning curve của Lasso đã tuning.
5. Kết quả đánh giá cuối trên tập test độc lập, thực hiện đúng một lần.
6. Feature importance/hệ số Lasso, permutation importance và biểu đồ phần dư.
7. Phân tích sai số theo nhóm và các trường hợp dự đoán sai lớn; phân biệt kết quả
   OOF trên train với đánh giá test.

**Nguồn nội bộ:** Mục 3–7 của `03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb`,
`01_Report/HoangAnh/Phan_tich_OOF_Lasso.md` và các tệp trong
`01_Report/HoangAnh/OOF_Lasso/`.
**Phụ trách:** Ngô Quang Anh (CV, tuning, đánh giá test), Dương Hoàng Anh
(feature importance và phân tích lỗi).

## Chương 5. Kết luận, hạn chế và hướng phát triển

1. Tóm tắt kết quả và mô hình được chọn.
2. Hạn chế: dữ liệu Ames có phạm vi địa lý/thời gian cụ thể; sai số theo nhóm giá;
   mô hình không thay thế thẩm định bất động sản thực tế.
3. Hướng phát triển dựa trên kết quả phân tích, chẳng hạn bổ sung dữ liệu hoặc cải thiện
   xử lý các căn giá thấp; chỉ nêu các hướng được nhóm chấp thuận.
4. Giới thiệu luồng demo Streamlit: nhập đặc trưng, điền mặc định từ train và gọi
   `predict.py`.

**Phụ trách nội dung:** Phạm Tiến Quang.

**Bản nháp Chương 5 và tài liệu tham khảo:**
[`Chuong_5_Ket_luan_va_tai_lieu_tham_khao.md`](Chuong_5_Ket_luan_va_tai_lieu_tham_khao.md).

## Tài liệu tham khảo và phụ lục

- Ghi đầy đủ nguồn bộ dữ liệu Ames Housing/De Cock (2011) và tài liệu kỹ thuật thực sự
  được trích dẫn trong nội dung.
- Phụ lục có thể gồm bảng phân công, cấu hình chạy, câu hỏi vấn đáp và bảng số liệu chi tiết.
- Báo cáo chính dài 15–25 trang; thống nhất cách đánh số hình/bảng và đơn vị USD.
