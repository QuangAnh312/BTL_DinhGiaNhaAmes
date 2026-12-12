# BTL Học máy – Dự đoán giá nhà Ames Housing

> Học phần: **Học máy (608807)** – Khoa CNTT, Trường ĐH Xây dựng Hà Nội · Lớp **69CS1**
> Đề tài: **Đề 3 – Định giá Bất động sản (Real Estate Valuation)**, dữ liệu Ames Housing
> Đề bài & rubric đầy đủ: [`docs/De_bai_va_Rubric_Bai_tap_lon.pdf`](docs/De_bai_va_Rubric_Bai_tap_lon.pdf)
> 👉 **Thành viên mới: đọc [`HUONG_DAN_BAT_DAU.md`](HUONG_DAN_BAT_DAU.md) trước tiên.**

---

## 1. Tổng quan bài toán

| Mục | Nội dung |
|---|---|
| Loại bài toán | Học có giám sát – **Hồi quy** |
| Dữ liệu | Kaggle *House Prices: Advanced Regression Techniques* – `train.csv` (1.460 căn × 81 cột). Nguồn gốc: De Cock (2011), *Journal of Statistics Education* |
| Biến đầu vào X | 79 đặc trưng (≈36 số, ≈43 phân loại): diện tích, chất lượng, vị trí, năm xây, số phòng, tiện ích… + đặc trưng tự tạo |
| Biến mục tiêu y | `SalePrice` (USD), huấn luyện trên `log1p(SalePrice)` |
| Chỉ số đánh giá | RMSE, MAE, R², RMSLE |
| Chia dữ liệu | 80% train / 20% test (`random_state=42`), **test chỉ dùng 1 lần ở cuối** |

**Đặc điểm dữ liệu cần xử lý:** nhiều giá trị khuyết (NA ở `PoolQC`, `Alley`, `Fence`, `GarageX`, `BsmtX`… nghĩa là *"không có"*); `SalePrice` lệch phải; ngoại lai `GrLivArea > 4000`.

**Mô hình dự kiến:** `DummyRegressor` (baseline) → Ridge/Lasso → KNN → Decision Tree → Random Forest → Gradient Boosting (HistGradientBoosting).

---

## 2. Yêu cầu bắt buộc (tóm tắt từ đề)

1. EDA & tiền xử lý: làm sạch, missing, ngoại lai, tương quan, chuẩn hóa, mã hóa.
2. Feature Engineering + phân tích mức độ quan trọng của đặc trưng.
3. ≥ 3 dòng thuật toán khác nhau (+ baseline).
4. `Pipeline` + `ColumnTransformer` – **chống rò rỉ dữ liệu**.
5. K-Fold CV + `GridSearchCV` / `RandomizedSearchCV`.
6. Bảng so sánh đa chỉ số, biểu đồ phần dư, giải thích vì sao mô hình tốt nhất vượt trội.
7. Xuất `best_model.joblib` + hàm dự đoán dữ liệu mới (`predict.py`).

### Thang điểm (rubric)

| Tiêu chí | Điểm | Để đạt Xuất sắc |
|---|---|---|
| EDA & Tiền xử lý | 2.0 | FE độc đáo, xử lý ngoại lai thông minh, code sạch |
| Pipeline & Thử nghiệm mô hình | 2.5 | Đa dạng tuyến tính → ensemble, Pipeline tự động hoàn toàn |
| CV & Tinh chỉnh | 2.0 | Learning/Validation Curve, đánh giá trên Test Set độc lập |
| Báo cáo & Mã nguồn | 1.5 | Báo cáo như bài báo, PEP8, README chuyên nghiệp, có `.joblib` |
| Thuyết trình & Vấn đáp | 2.0 | Demo Webapp (Streamlit), trả lời tốt phản biện |

### ⚠️ Quy định trừ điểm

- **Rò rỉ dữ liệu: −1.0 đến −2.0 điểm** (fit scaler/imputer trên toàn bộ dữ liệu, lộ test trong CV).
- **Đạo code / chép Kaggle-GitHub: cả nhóm 0 điểm.** Tham khảo ý tưởng được, **tự viết code**.
- **Điểm cá nhân = Điểm nhóm × Hệ số đóng góp ± Điểm vấn đáp.** Ai cũng phải hiểu **toàn bộ** code, không chỉ phần mình.

---

## 3. Cấu trúc thư mục

```
BTL_DinhGiaNhaAmes/
├── HUONG_DAN_BAT_DAU.md           # Hướng dẫn cài đặt & quy trình làm việc
├── docs/                          # Tài liệu nội bộ (đề bài, rubric, biên bản họp) – KHÔNG nộp
│   └── De_bai_va_Rubric_Bai_tap_lon.pdf
├── 01_Report/                     # Bao_cao_BTL_[TenNhom].pdf (15–25 trang)
├── 02_Slide/                      # Slide_Thuyet_trinh_[TenNhom].pdf (12–15 trang)
├── 03_SourceCode/
│   ├── data/
│   │   ├── raw/                   # train.csv (không commit, xem data/README.md)
│   │   ├── processed/             # train/test đã chia (nếu cần lưu)
│   │   └── README.md              # Hướng dẫn tải dữ liệu + trích dẫn nguồn
│   ├── notebooks/
│   │   ├── 01_EDA_Preprocessing.ipynb
│   │   ├── 02_Modeling_Evaluation.ipynb
│   │   └── drafts/                # Notebook nháp cá nhân (xóa trước khi nộp)
│   ├── src/                       # Code dùng chung: custom transformer, hàm build pipeline
│   ├── app/                       # Demo Streamlit (app.py)
│   ├── models/                    # best_model.joblib
│   ├── predict.py                 # Suy luận dữ liệu mới
│   ├── requirements.txt           # Phiên bản chính xác (pip freeze)
│   └── README.md                  # Hướng dẫn cài đặt & chạy
└── 04_Video_Demo/                 # Video demo 3 phút (khuyến khích)
```

> Khi nộp LMS: chép ra thư mục tên `[TenNhom]_69CS1_DinhGiaNhaAmes` theo quy định của đề, bỏ thư mục `docs/`.

---

## 4. Thành viên & phân công

| # | Họ tên | MSSV | Vai trò | Phụ trách chính | Chương báo cáo |
|---|---|---|---|---|---|
| 1 | **Ngô Quang Anh** | 0364469 | **Nhóm trưởng** | Quản lý tiến độ, repo & review code (kiểm tra leakage); chia train/test; **CV + RandomizedSearchCV**, Learning/Validation Curve; đánh giá cuối trên test | Ghép báo cáo, trang bìa + bảng phân công, Ch.4 (phần CV & tuning) |
| 2 | **Dương Hữu Hinh** | 0367869 | Kỹ thuật chính | **Kiến trúc Pipeline + ColumnTransformer**, custom transformer cho FE/missing (`src/`), huấn luyện ≥5 mô hình, xuất `best_model.joblib`, lõi `predict.py` | Ch.3 (sơ đồ Pipeline) |
| 3 | Lưu Ngọc Tuấn Anh | 1644069 | Dữ liệu | EDA (phân phối, tương quan, missing, ngoại lai), chiến lược tiền xử lý → notebook 01 | Ch.1, Ch.2 |
| 4 | Dương Hoàng Anh | 0364169 | Phân tích | Đề xuất đặc trưng mới; bảng so sánh mô hình, **phân tích lỗi** (residual plot), feature importance / permutation importance | Ch.3 (nguyên lý toán), Ch.4 (phân tích lỗi) |
| 5 | Phạm Tiến Quang | 0371969 | Sản phẩm | **Demo Streamlit**, `requirements.txt`, README mã nguồn, slide, video demo | Ch.5, Tài liệu tham khảo, Slide |

- Hinh phụ trách phần khó nhất (Pipeline, 2.5đ); Quang Anh phụ trách phần khó thứ hai (CV & tuning, 2đ) và cùng review với Hinh.
- Tỷ lệ đóng góp mặc định 20%/người, chốt lại trước khi nộp dựa trên commit + công việc thực tế, **cả nhóm ký xác nhận**.
- Mỗi người phải tự chạy lại được 2 notebook và giải thích được mọi bước để chuẩn bị vấn đáp.
- Tài liệu tham khảo: ai dùng nguồn nào (bài báo, tài liệu scikit-learn…) thì gửi Tiến Quang ghi vào danh sách chung ngay khi dùng.
- Đề xuất đặc trưng và bảng nhóm biến của Hoàng Anh: [tài liệu bàn giao](01_Report/HoangAnh/De_xuat_dac_trung_va_nhom_bien.md), [notebook nháp](03_SourceCode/notebooks/drafts/03_Feature_Proposal_HoangAnh.ipynb).

---

## 5. Lịch trình (theo milestone của đề)

Lớp học **thứ 4 hằng tuần**: Buổi 2 = 18/11 · Buổi 3 = 25/11 · Buổi 4 = 02/12 · Buổi 5 = 09/12 · Buổi 6 = 16/12.
**Buổi báo cáo cuối: T6 18/12.** Mọi việc phải **xong trước T4 16/12** (Checkpoint 2), xem Giai đoạn 2.

### Giai đoạn 1 – Hoàn thành yêu cầu Buổi 4 sớm: **hạn nội bộ T6 27/11**

| Ngày | Việc | Người |
|---|---|---|
| T6–T7 20–21/11 | Tạo repo GitHub, mời thành viên; tải `train.csv`; chia train/test cố định (lưu index) | Quang Anh |
| T6–CN 20–22/11 | EDA: tổng quan, phân phối `SalePrice` (log), missing (NA = "không có" hay khuyết thật), ngoại lai | Tuấn Anh |
| T7–T2 21–23/11 | Khung `Pipeline` + `ColumnTransformer` (num: impute + scale; cat: impute + one-hot) | Hinh |
| T7–T2 21–23/11 | Đề xuất đặc trưng mới (TotalSF, HouseAge, TotalBath…), soạn bảng nhóm biến | Hoàng Anh |
| T2–T3 23–24/11 | EDA: tương quan, biểu đồ theo `Neighborhood`/`OverallQual`; chốt chiến lược tiền xử lý | Tuấn Anh |
| **T4 25/11 (Buổi 3)** | Họp trên lớp: review EDA, chốt chiến lược tiền xử lý → [biên bản + việc phát sinh](docs/Bien_ban_hop_25_11.md) | Cả nhóm |
| T4–T5 25–26/11 | Baseline `DummyRegressor` + `Ridge` trong Pipeline, 5-Fold CV, bảng RMSE/MAE/R²/RMSLE | Hinh |
| T4–T5 25–26/11 | Báo cáo tiến độ 01 (sơ đồ EDA + chiến lược tiền xử lý, 3–5 trang) | Tiến Quang (tổng hợp từ Tuấn Anh, Hinh) |
| **T6 27/11** | Review leakage, notebook chạy *Restart & Run All*, merge `main` | Quang Anh |
| T4 02/12 (Buổi 4) | **Checkpoint 1** – GV kiểm tra | Cả nhóm |

### Giai đoạn 2 – Hoàn thiện sản phẩm và báo cáo cuối: **xong tất cả trước T4 16/12**

**Đã hoàn tất cho mốc M-b (08/12) trong repo:** tuning và Learning/Validation Curve;
đánh giá test một lần ở notebook 02 Mục 6; `best_model.joblib` là Lasso đã tuning;
script huấn luyện lại đúng cấu hình cuối; app Streamlit có form 15 đặc trưng với
mặc định lấy từ train split; [đề cương 5 chương](01_Report/De_cuong_bao_cao.md).
Notebook 01 đã chạy lại đủ 36 ô code, không có lỗi.

**Đã hoàn tất các đầu việc app và Ch.5 hạn 11/12 trong repo:** app có tab dự đoán
CSV hàng loạt, kiểm tra schema/giá trị và tải kết quả; cài đặt `requirements.txt`
đã được xác nhận trong môi trường ảo mới; [nháp Ch.5 và tài liệu tham khảo](01_Report/Chuong_5_Ket_luan_va_tai_lieu_tham_khao.md).
Rà soát app kiểm tra ô trống ở 14 đầu vào tạo đặc trưng, số lẻ ở mã/năm và quan
hệ diện tích ở với tầng 1. `YearRemodAdd > YrSold` được cảnh báo nhưng vẫn dự đoán;
các thứ tự năm bất khả thi bị từ chối. Kiểm tra app gồm dự đoán lẻ, CSV hợp lệ và
các trường hợp thiếu cột, sai kiểu, Id lặp, ô trống quan trọng.

**Còn lại theo rubric/kế hoạch:** feature importance và phân tích lỗi ở notebook 02
Mục 7; bản nháp Ch.3–4 và ghép với Ch.1–2, Ch.5 thành báo cáo cuối 15–25 trang; slide 12–15 trang,
video demo.

#### Các mốc chung

| Mốc | Hạn | Phải xong |
|---|---|---|
| **M-a** | **CN 06/12** | Tuning xong, có bộ tham số tốt nhất (notebook 02 Mục 4 đã merge) |
| **M-b** | **T3 08/12** | Mô hình cuối + đánh giá test **một lần** (Mục 5–6); `best_model.joblib` cuối; app Streamlit bản chạy được; dàn ý từng chương |
| Buổi 5 | T4 09/12 | Báo tiến độ trên lớp, hỏi GV các điểm chưa chắc |
| **M-c** | **T6 11/12** | Notebook 02 đủ Mục 4–7; app hoàn chỉnh; **bản nháp đủ 5 chương** gửi Quang Anh ghép |
| **Hoàn thành** | **T3 15/12** | Báo cáo PDF, slide, video demo, code **bản cuối**; mọi người đã chạy thử trên máy mình và tập thuyết trình |
| Checkpoint 2 | T4 16/12 (Buổi 6) | Mang bản cuối lên lớp; ghi góp ý của GV |
| Nộp LMS | T5 17/12 (trước 24h buổi báo cáo) | Sửa theo góp ý (nếu có) rồi nộp: PDF báo cáo, slide, source code, `.joblib` |
| Báo cáo cuối | T6 18/12 | Thuyết trình, live demo, vấn đáp cá nhân |

#### Việc chi tiết từng người

**Ngô Quang Anh** – nhánh `tuning`

| Hạn | Việc | Kết quả |
|---|---|---|
| CN 06/12 | Notebook 02 **Mục 4 – Tuning**: `RandomizedSearchCV` trên toàn bộ Pipeline, `KFold(5, shuffle, 42)`, chấm RMSLE. Ridge/Lasso: `regressor__model__alpha` + `regressor__ordinal` ∈ {`OrdinalMapper()`, `"passthrough"`}; HistGB: `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`; RandomForest: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | Bảng trước/sau tuning đủ RMSE/MAE/R²/RMSLE |
| T2 07/12 | **Mục 5 – Learning Curve** (mô hình tốt nhất) và **Validation Curve** (`alpha` của Lasso/Ridge, `max_depth` của cây) | Nhận xét over/underfitting |
| T3 08/12 | **Mục 6 – Đánh giá test một lần**: chọn mô hình cuối bằng CV, fit trên toàn train, đo 4 chỉ số trên test, vẽ `plot_model_evaluation`; xuất `best_model.joblib` cuối | Bảng test + biểu đồ 4 góc |
| T6 11/12 | Báo cáo **Ch.4 (CV & tuning)**; trang bìa; bảng phân công + tỷ lệ đóng góp | Nháp chương |
| CN 13/12 | Ghép 5 chương thành PDF; soạn **bộ câu hỏi vấn đáp** (tổng hợp từ mọi người) | Báo cáo bản 1 |
| T3 15/12 | Sửa báo cáo theo góp ý của nhóm, chốt bản cuối; dọn repo | Báo cáo bản cuối |
| Xuyên suốt | Review mọi PR (rò rỉ dữ liệu, Restart & Run All); T5 17/12 đóng gói và nộp LMS | |

**Dương Hữu Hinh** – nhánh `hinh`

| Hạn | Việc | Kết quả |
|---|---|---|
| T3 08/12 | Sửa `train/train_demo.py` để huấn luyện mô hình cuối với tham số tốt nhất từ M-a và xuất `best_model.joblib` (cùng kết quả với notebook 02 Mục 6) | Script chạy lại được mô hình cuối |
| T4 09/12 | Kiểm thử `predict.py` với mô hình cuối: CSV, dict, thiếu cột, nhãn lạ, giá trị NaN; hỗ trợ Tiến Quang gọi `predict()` trong app | Danh sách ca kiểm thử đã chạy |
| T5 10/12 | Báo cáo **Ch.3 (kiến trúc Pipeline)**: sơ đồ, 3 custom transformer, vì sao không rò rỉ dữ liệu, bảng CV 7 mô hình | Nháp chương |
| T6 11/12 | 8–10 câu hỏi vấn đáp phần Pipeline kèm trả lời, gửi Quang Anh | Danh sách câu hỏi |
| T7 12/12 | Slide phần Pipeline (2–3 slide) | Gửi Tiến Quang |

**Lưu Ngọc Tuấn Anh** – nhánh `eda`

| Hạn | Việc | Kết quả |
|---|---|---|
| T3 08/12 | Notebook 01: sửa theo góp ý Checkpoint 1 (nếu có), Restart & Run All, nhận xét khớp số | PR `eda` |
| T4 09/12 | Báo cáo **Ch.1** (bài toán, nguồn dữ liệu De Cock 2011, mục tiêu, chỉ số đánh giá) và **Ch.2** (EDA + tiền xử lý: lấy từ notebook 01, báo cáo tiến độ, hình trong `01_Report/figures/`) | Nháp 2 chương |
| T6 11/12 | 8–10 câu hỏi vấn đáp phần EDA/tiền xử lý kèm trả lời, gửi Quang Anh | Danh sách câu hỏi |
| T7 12/12 | Slide phần dữ liệu và EDA (3 slide) | Gửi Tiến Quang |

**Dương Hoàng Anh** – nhánh `phan-tich`

| Hạn | Việc | Kết quả |
|---|---|---|
| T2 07/12 | Viết hàm phân tích trong `src/analysis.py`: phần dư từ dự đoán out-of-fold (`cross_val_predict` trên **train**, không dùng test), sai số theo nhóm (`Neighborhood`, `OverallQual`, khoảng giá), danh sách căn dự đoán sai nhiều nhất | Hàm dùng chung, chạy thử trên Lasso hiện tại; [bàn giao và kết quả OOF](01_Report/HoangAnh/Phan_tich_OOF_Lasso.md) |
| T5 10/12 | Notebook 02 **Mục 7 – Phân tích lỗi và mức độ quan trọng đặc trưng** (làm **sau** khi Mục 6 đã merge): hệ số Lasso (biến giữ/loại), permutation importance trên mô hình cuối, biểu đồ phần dư, giải thích vì sao mô hình tốt nhất vượt trội | PR `phan-tich`; [bàn giao Mục 7](01_Report/HoangAnh/Phan_tich_mo_hinh_cuoi.md) |
| T6 11/12 | Báo cáo **Ch.3 (nguyên lý toán**: Ridge/Lasso, cây, Random Forest, Gradient Boosting, KNN) và **Ch.4 (phân tích lỗi**, residual plot thay cho ROC-AUC) | [Nháp 2 phần](01_Report/HoangAnh/Ch3_Ch4_nhap.md) |
| T7 12/12 | Slide phần kết quả và phân tích (2–3 slide) | Gửi Tiến Quang |

**Phạm Tiến Quang** – nhánh `demo`

| Hạn | Việc | Kết quả |
|---|---|---|
| T3 08/12 | `app/app.py` (Streamlit) bản chạy được: form nhập ~10–15 đặc trưng quan trọng (`OverallQual`, `GrLivArea`, `Neighborhood`, `YearBuilt`, `TotalBsmtSF`, `GarageCars`…), các cột còn lại lấy giá trị mặc định tính **từ tập train** (trung vị/mode); gọi `predict()` từ `predict.py`, hiển thị giá | PR `demo` |
| T6 11/12 | Hoàn thiện app: tab tải CSV dự đoán hàng loạt, kiểm tra đầu vào; `03_SourceCode/README.md` phần chạy demo; cài `requirements.txt` trên môi trường mới để chắc chắn đủ thư viện | Hoàn tất: app + README, môi trường mới đã kiểm tra |
| T6 11/12 | Báo cáo **Ch.5** (kết luận, hạn chế, hướng phát triển, demo) và **Tài liệu tham khảo** (tổng hợp nguồn mọi người gửi) | [Nháp Ch.5 + tài liệu tham khảo](01_Report/Chuong_5_Ket_luan_va_tai_lieu_tham_khao.md) |
| CN 13/12 | Ghép **slide 12–15 trang** từ phần mọi người | Slide bản 1 |
| T3 15/12 | Slide bản cuối + video demo 3 phút (dự phòng khi live demo lỗi) | Slide + video |

#### Việc cả nhóm
- **T3 15/12:** mỗi người tự chạy lại 2 notebook và app trên máy mình, đọc toàn bộ code (vấn đáp hỏi cả phần không phải của mình); tối tập thuyết trình, mỗi người trình bày phần mình khoảng 2 phút, hỏi chéo theo bộ câu hỏi vấn đáp.
- **T4 16/12:** Checkpoint 2 trên lớp, ghi lại góp ý của GV; T4–T5 16–17/12 chỉ sửa theo góp ý, không thêm việc mới.
- **T5 17/12:** nộp LMS. **T6 18/12:** báo cáo cuối.

#### Quy tắc phối hợp
- **Notebook 02 chỉ một người sửa tại một thời điểm** (tránh xung đột file `.ipynb`): Quang Anh làm Mục 4–6 và merge trước T3 08/12 → Hoàng Anh tạo nhánh từ `main` mới rồi làm Mục 7. Người khác không sửa notebook 02.
- **Tập test chỉ dùng một lần** ở Mục 6. Không dùng tập test để chọn mô hình, chọn tham số hay chọn đặc trưng.
- Nội dung báo cáo (chữ, hình, bảng) gửi Quang Anh để ghép; số liệu phải lấy từ output thật của notebook.
- Ai dùng tài liệu tham khảo nào thì gửi Tiến Quang ngay khi dùng.
- Trễ hạn việc nào thì báo nhóm ngay trong ngày để dồn việc kịp, không để đến mốc sau mới báo.

---

## 6. Quy tắc làm việc

**Kỹ thuật (bắt buộc):**
- Chia train/test **một lần duy nhất**, `random_state=42`, trước mọi bước fit.
- **Mọi** bước học từ dữ liệu (impute, scale, encode, tạo đặc trưng, chọn đặc trưng) phải nằm **trong Pipeline**. Chỉ bỏ ngoại lai trên tập train, trước khi đưa vào Pipeline.
- Custom transformer đặt trong `03_SourceCode/src/` (không định nghĩa trong notebook), nếu không `predict.py` sẽ không load được `.joblib`.
- Code theo PEP8 (`black` + `flake8`), comment tiếng Việt cho các bước quan trọng.
- Không commit dữ liệu gốc, file lớn, hoặc `CLAUDE.md`.

**Git:**
- Nhánh `main` luôn chạy được. Mỗi người làm trên nhánh riêng (`eda`, `pipeline`, `tuning`, `demo`…) rồi tạo Pull Request.
- Nhóm trưởng (hoặc Hinh) review trước khi merge.
- Commit message rõ ràng: `eda: thêm biểu đồ tương quan`, `pipeline: thêm custom transformer TotalSF`.
- Notebook: *Restart & Run All* trước khi commit để output đúng thứ tự.

---

## 7. Cài đặt nhanh

```bash
git clone https://github.com/QuangAnh312/BTL_DinhGiaNhaAmes.git
cd BTL_DinhGiaNhaAmes/03_SourceCode
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Tải train.csv vào data/raw/ (xem data/README.md)
jupyter notebook notebooks/
streamlit run app/app.py
python predict.py --input <file.csv>
```

---

## 8. Checklist trước khi nộp

- [ ] 2 notebook *Restart & Run All* không lỗi, kết quả trùng báo cáo
- [ ] Không có bước `fit` nào trên toàn bộ dữ liệu / tập test
- [ ] Có baseline, ≥3 dòng thuật toán, bảng so sánh RMSE/MAE/R²/RMSLE
- [ ] Có Learning Curve / Validation Curve, residual plot, feature importance
- [ ] `best_model.joblib` + `predict.py` chạy trên máy sạch
- [ ] `requirements.txt` ghi phiên bản chính xác
- [ ] Báo cáo 15–25 trang, Times New Roman 13, giãn dòng 1.3–1.5, bảng phân công + % + chữ ký
- [ ] MSSV trên trang bìa đã được từng người tự kiểm tra lại
- [ ] Ch.4: ghi rõ bài hồi quy nên dùng Residual Plot thay cho ROC-AUC (ROC-AUC chỉ dành cho phân loại)
- [ ] Trích dẫn nguồn dữ liệu và tài liệu tham khảo
- [ ] Gói nộp LMS có kèm `data/raw/train.csv` để GV chạy lại notebook ngay (repo GitHub thì không commit)
- [ ] Slide 12–15 trang, video demo dự phòng
- [ ] Đặt tên thư mục đúng `[TenNhom]_69CS1_[TenDeTai]`
