# BTL Học máy – Dự đoán giá nhà Ames Housing

> Học phần: **Học máy** – Khoa CNTT, Trường ĐH Xây dựng Hà Nội · Lớp **69CS1** · **Nhóm 6**
> Giảng viên hướng dẫn: Đào Việt Cường
> Đề tài: **Đề 3 – Định giá Bất động sản (Real Estate Valuation)**, dữ liệu Ames Housing

---

## 1. Tổng quan bài toán

| Mục | Nội dung |
|---|---|
| Loại bài toán | Học có giám sát – **Hồi quy** |
| Dữ liệu | Kaggle *House Prices: Advanced Regression Techniques* – `train.csv` (1.460 căn × 81 cột). Nguồn gốc: De Cock (2011), *Journal of Statistics Education* |
| Biến đầu vào X | 79 đặc trưng gốc (số và phân loại) + đặc trưng tự tạo |
| Biến mục tiêu y | `SalePrice` (USD), huấn luyện trên `log1p(SalePrice)` qua `TransformedTargetRegressor` |
| Chỉ số đánh giá | RMSE, MAE, R², RMSLE (trên thang giá gốc) |
| Chia dữ liệu | 80% train / 20% test (`random_state=42`), tập test chỉ dùng một lần để đánh giá cuối |

Toàn bộ bước học từ dữ liệu (xử lý thiếu, mã hóa thứ bậc, tạo đặc trưng, chuẩn hóa,
one-hot) nằm trong `Pipeline` + `ColumnTransformer` để tránh rò rỉ dữ liệu. Các mô hình
được so sánh bằng 5-Fold CV, gồm baseline `DummyRegressor`, mô hình tuyến tính, KNN,
cây quyết định và các mô hình ensemble. Kết quả chi tiết xem trong báo cáo.

---

## 2. Cấu trúc thư mục

```
BTL_DinhGiaNhaAmes/
├── 01_Report/
│   ├── Bao_cao_BTL_Nhom6.pdf      # Báo cáo
│   ├── figures/                   # Hình xuất từ notebook
│   └── ket_qua_phan_tich/         # Bảng kết quả phân tích lỗi (OOF trên train, phân tích cuối)
├── 02_Slide/
│   └── Slide_Thuyet_trinh_Nhom6.pdf
├── 03_SourceCode/
│   ├── data/                      # raw/train.csv (tải theo data/README.md), processed/test_ids.csv
│   ├── notebooks/
│   │   ├── 01_EDA_Preprocessing.ipynb
│   │   └── 02_Modeling_Evaluation.ipynb
│   ├── src/                       # Custom transformer, build_pipeline(), hàm phân tích
│   ├── train/                     # Huấn luyện mô hình cuối, phân tích OOF
│   ├── tests/                     # Kiểm thử predict.py và hàm phân tích
│   ├── app/app.py                 # Demo Streamlit
│   ├── models/best_model.joblib   # Mô hình cuối (Lasso đã tinh chỉnh)
│   ├── predict.py                 # Suy luận dữ liệu mới
│   ├── requirements.txt
│   └── README.md                  # Hướng dẫn chi tiết mã nguồn
└── 04_Video_Demo/
    └── videodemoapp.mp4           # Video demo app
```

---

## 3. Thành viên

| # | Họ tên | MSSV | Nội dung chính |
|---|---|---|---|
| 1 | Ngô Quang Anh (nhóm trưởng) | 0364469 | Chia train/test, CV + RandomizedSearchCV, Learning/Validation Curve, đánh giá cuối trên test |
| 2 | Dương Hữu Hinh | 0367869 | Kiến trúc Pipeline + ColumnTransformer, custom transformer, huấn luyện các mô hình |
| 3 | Lưu Ngọc Tuấn Anh | 1644069 | EDA, chiến lược tiền xử lý |
| 4 | Dương Hoàng Anh | 0364169 | Phân tích lỗi, mức độ quan trọng của đặc trưng |
| 5 | Phạm Tiến Quang | 0371969 | Demo Streamlit, slide, video demo |

---

## 4. Cài đặt và chạy

```bash
git clone https://github.com/QuangAnh312/BTL_DinhGiaNhaAmes.git
cd BTL_DinhGiaNhaAmes/03_SourceCode
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Tải train.csv vào data/raw/ (xem data/README.md)
jupyter notebook notebooks/
python predict.py --input <file.csv>
streamlit run app/app.py
```

Chi tiết từng lệnh (huấn luyện lại mô hình, kiểm thử, phân tích OOF) xem
[`03_SourceCode/README.md`](03_SourceCode/README.md).
