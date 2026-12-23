# Đồ án 2: Nhận dạng khuôn mặt với LBP, PCA, LDA và phân cụm

Môn Nhận dạng mẫu, Khoa Toán - Tin học, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM.

Kho mã này chứa toàn bộ đồ án: tiền xử lý, LBP, PCA, LDA, k-NN, SVM tuyến tính, K-Means, DBSCAN,
kernel PCA và các độ đo, tất cả tự cài bằng NumPy, kèm phần đối chiếu với thư viện
(xem mục "Trạng thái cài đặt").

## Cài đặt

Cần Python 3.10 trở lên.

```bash
pip install -r requirements.txt
```

## Cách chạy

Chạy mọi lệnh từ thư mục gốc của dự án.

```bash
# 1. Đối chiếu mã tự cài với scikit-learn / scikit-image / OpenCV (30 phép kiểm tra)
python scripts/verify_sklearn.py

# 2. Chạy các bước cơ bản, lưu hình vào outputs/figures và số liệu vào outputs/results_basic.json
python scripts/run_basic.py

# 3. Mở notebook tái tạo kết quả
jupyter notebook notebooks/01_cac_buoc_co_ban.ipynb

# 4. Web app trực quan (xem mục "Web app" bên dưới)
python app/train_models.py
streamlit run app/app.py
```

## Cấu trúc thư mục

```
data/orl/             Tập ORL/AT&T: s1..s40, mỗi thư mục 10 ảnh PGM 92x112
src/
  data.py             Đọc dữ liệu
  preprocess.py       Chuyển xám, cân bằng histogram, chuẩn hoá kích thước
  lbp.py              LBP cơ bản, LBP uniform, histogram theo lưới ô
  pca.py              PCA (mẹo ma trận Gram khi số chiều > số mẫu)
  lda.py              LDA và Fisherfaces (PCA rồi LDA)
  classifiers.py      k-NN (Euclid, Chi-square, cosine); SVM tuyến tính one-vs-rest
  clustering.py       K-Means (k-means++); DBSCAN; k-distance để chọn eps;
                      Agglomerative (phân cụm phân cấp gộp, Ward; nhóm tự cài, dùng cho bài toán 2 và trong app)
  kernel_pca.py       Kernel PCA (nâng cao 4.2): kernel RBF, chọn gamma theo trung vị; KernelPCA
  occlusion.py        Che khuất (nâng cao 4.4, nhóm tự cài): che ngẫu nhiên 10/20/30%, kính râm, khẩu trang;
                      cross_validate_corrupt, run_experiment, summarize, drop_table, các hàm vẽ
  metrics.py          accuracy, precision/recall/F1 macro, confusion matrix,
                      silhouette, Rand Index, Adjusted Rand Index, purity
  evaluation.py       Chia fold phân tầng, cross-validation, các luồng đặc trưng
  viz.py              Hàm vẽ hình dùng chung
scripts/
  verify_sklearn.py   Đối chiếu với thư viện
  run_basic.py        Chạy các bước cơ bản
  make_notebook_skeletons.py   Sinh khung notebook 02–07 (ghi đè! dùng: ... 07 để chỉ sinh notebook 07)
app/                  Web app Streamlit 5 trang (chi tiết: app/README_APP.md)
notebooks/
  01_cac_buoc_co_ban.ipynb      các bước cơ bản (đã chạy)
  02_lbp.ipynb                  A: biến thể LBP, khảo sát lưới
  03_giam_chieu.ipynb           B: khảo sát số chiều PCA / LDA
  04_phan_lop.ipynb             C: 4 luồng × 2 bộ phân lớp
  05_phan_cum.ipynb             C: K-Means, DBSCAN và phân cấp Ward
  06_nang_cao_che_khuat.ipynb   nâng cao 4.4: che khuất
  07_nang_cao_khong_gian.ipynb  nâng cao 4.2: kernel PCA, t-SNE, UMAP
outputs/              Hình và số liệu sinh ra khi chạy
tham_khao/            Bản Claude viết cho các phần nhóm đã tự cài; chỉ để tham khảo, không được import
bao_cao/              Dàn ý báo cáo (DAN_Y_BAO_CAO.md): cấu trúc theo đề, số liệu và hình đã có
models/               Sinh ra bởi app/train_models.py (không đưa lên Git)
```

## Web app

```bash
python app/train_models.py     # một lần: huấn luyện trên gallery, lưu models/bank.pkl
python app/test_services.py    # tuỳ chọn: kiểm thử phần logic
python -m streamlit run app/app.py   # mở http://localhost:8501
```

Dữ liệu được chia một lần: mỗi người 8 ảnh vào gallery (dùng để huấn luyện) và 2 ảnh giữ lại
để demo. Năm trang: **Trích đặc trưng trực tiếp** (webcam, mắt·mũi·miệng, pipeline), **Mô hình vận hành (3D)**,
**Phân cụm**, **Giảm chiều & đánh giá**, **Phân tích mô hình**. "SVM tuyến tính" và "DBSCAN" dùng trực tiếp mã
trong `src/`. Chi tiết: `app/README_APP.md`.

## Kết quả nền (ORL, seed = 0)

| Thí nghiệm | Kết quả |
| --- | --- |
| PCA(50) + 1-NN, 5-fold | accuracy 0.955 ± 0.015, F1 macro 0.952 ± 0.013 |
| PCA(50) + 3-NN, 5-fold | accuracy 0.943 ± 0.022, F1 macro 0.936 ± 0.026 |
| K-Means (K = 40) trên PCA(50) | silhouette 0.217, Rand Index 0.976, ARI 0.521, purity 0.673 |
| Phân cấp Ward (K = 40), PCA(50) / LBP | ARI 0.622 / 0.654, purity 0.748 / 0.775 (khớp sklearn, ARI 1.000) |
| PCA: số chiều giữ 90% / 95% phương sai | 136 / 216 |
| (i) LBP uniform 7×7 + 1-NN chi2 / + SVM, 5-fold | accuracy 0.982 ± 0.013 / 0.990 ± 0.005 |
| (iv) LBP + PCA(50) + 1-NN / + SVM, 5-fold | accuracy 0.968 ± 0.013 / 0.983 ± 0.006 |
| (ii) PCA(50) + SVM, 5-fold | accuracy 0.948 ± 0.029 |
| LBP 1-NN chi2: basic / uniform / riu2 | 0.990 / 0.982 / 0.972 (12544 / 2891 / 490 chiều) |
| DBSCAN trên PCA(50) cosine (min_samples 3, eps 0.153) | 53 cụm, nhiễu 37%, silhouette 0.426, ARI 0.436 |
| (iii) LDA: Fisherfaces (PCA 150 → 39 hướng) + 1-NN / + SVM, 5-fold | accuracy 0.970 ± 0.010 / 0.963 ± 0.018 |
| (iii) LDA + 1-NN theo n_pca = 50 / 100 / 150 / 200 / 280 (= N − C) | 0.977 / 0.985 / 0.970 / 0.957 / 0.482 |
| Che khuất (notebook 06, `src/occlusion.py` của nhóm; cân bằng histogram; 1-NN): sạch / ngẫu nhiên 30% / kính râm / khẩu trang | LBP 0.982 / 0.983 / 0.988 / 0.965; LBP+PCA 0.968 / 0.787 / 0.903 / 0.390; LDA 0.970 / 0.355 / 0.395 / 0.148; PCA 0.955 / 0.303 / 0.720 / 0.098 |
| Che khuất, cùng điều kiện, SVM tuyến tính | LBP 0.990 / 0.660 / 0.902 / 0.510; LBP+PCA 0.983 / 0.575 / 0.830 / 0.260; LDA 0.962 / 0.528 / 0.548 / 0.332; PCA 0.948 / 0.372 / 0.438 / 0.173 |
| Căn chỉnh hai mắt, test xoay ±20°, PCA(50) + 1-NN (notebook 01) | sạch 0.955 / xoay 0.738 / `align_face` với `desired_left_eye` theo ORL (0.329, 0.442) 0.953 / với mặc định (0.30, 0.38) 0.338 |
| Phân cụm theo số chiều PCA, 40 người (notebook 05 §6a) | K-Means: ARI cao nhất 0.587 ở k = 20 (0.357 ở k = 5, 0.424 ở k = 200); DBSCAN: ARI 0.52–0.59 với k ≥ 20; Ward: cao nhất 0.661 ở k = 30, 0.60–0.64 với k ≥ 20 |
| Phân cụm 12 người chưa thấy, PCA / LDA học trên 28 người (§6b), K-Means ARI ở 27 chiều | PCA 0.612 / LDA 0.779 (LDA hơn PCA ở mọi số chiều); Ward: PCA 0.710 / LDA 0.815 |
| Khảo sát số chiều, 1-NN Euclid, 5-fold (notebook 03) | PCA tốt nhất 0.963 ở k = 100–150; LDA tăng dần tới 0.970 ở 39 hướng |

## Trạng thái cài đặt

Mọi khung hàm trước đây đã được cài; `scripts/verify_sklearn.py` đạt 32/32 phép đối chiếu.

| Việc | Nơi cài | Kiểm chứng |
| --- | --- | --- |
| Luồng (iii) LDA (Fisherfaces) | `src/evaluation.py`: `LDAStream` (mặc định `n_pca=150`) | notebook 03, 04 |
| Khảo sát số chiều PCA / LDA | `src/evaluation.py`: `survey_dimensions` | notebook 03 |
| Nâng cao 4.2: Kernel PCA | `src/kernel_pca.py`: `KernelPCA` | khớp sklearn tới 4e-15; notebook 07 |
| Nâng cao 4.4: che khuất | `src/occlusion.py` (nhóm tự cài) | notebook 06 |

Ghi chú về LDA: nếu để `n_pca = N − C` (280 với 5-fold ORL), ma trận tán xạ trong lớp gần suy biến
và 1-NN chỉ còn 0.48, nên `LDAStream` mặc định dùng 150 chiều PCA giống app.

## Đối chiếu với đề (Đồ án 2)

| Yêu cầu của đề | Ở đâu |
| --- | --- |
| Tiền xử lý: xám, cân bằng sáng, chuẩn hoá kích thước, căn chỉnh | `src/preprocess.py`; notebook 01 mục 1 (có thí nghiệm căn chỉnh) |
| LBP cơ bản + uniform + rotation-invariant, histogram theo lưới | `src/lbp.py`; notebook 02 |
| PCA, LDA tự cài; trực quan Eigenfaces / Fisherfaces | `src/pca.py`, `src/lda.py`; notebook 01, 03 |
| Bài toán 1: 4 luồng × (k-NN, SVM), accuracy / F1 macro / confusion, 5-fold CV | notebook 04 |
| Bài toán 2: K-Means + DBSCAN + phân cụm phân cấp (Ward, nhóm tự cài); silhouette, Rand Index, purity (thêm ARI) | `src/clustering.py`, `src/metrics.py`; notebook 05 |
| Khảo sát số chiều PCA/LDA cho phân lớp **và** phân cụm | notebook 03 (phân lớp), notebook 05 mục 6 (phân cụm) |
| Đối chiếu với scikit-learn | `scripts/verify_sklearn.py` (32/32) và các ô "Đối chiếu" |
| Nâng cao: kernel PCA / t-SNE / UMAP | `src/kernel_pca.py`; notebook 07; trang ② của app |
| Nâng cao: demo webcam | `app/` (Streamlit) |
| Nâng cao: che khuất | `src/occlusion.py`; notebook 06 |
| Nâng cao: so với đặc trưng học sâu (FaceNet/ArcFace) | **chưa làm** (cần tải mô hình pretrained) |
| Báo cáo PDF 15–20 trang, slide, phân công, khai báo AI | nhóm tự làm, ngoài kho mã |

## Thư viện được dùng ở đâu

- **Tự cài bằng NumPy:** toàn bộ `src/` trừ ba việc sau.
- **Pillow:** đọc file ảnh và resize (`src/data.py`, `src/preprocess.py`).
- **Matplotlib:** vẽ hình (`src/viz.py`).
- **scikit-learn, scikit-image, OpenCV:** trong `scripts/verify_sklearn.py` và các ô
  "Đối chiếu" của notebook. Ngoài ra, theo hướng dẫn mục 4.2: **t-SNE** (`sklearn.manifold.TSNE`) và
  **UMAP** (gói `umap-learn`, tuỳ chọn) chỉ dùng để VẼ ở notebook 07; kernel PCA thì tự cài.
- **Web app:** xem `app/README_APP.md` và mục 3.10 của PDF hướng dẫn.

## Khai báo sử dụng AI

Phần mã nền trong kho này được viết với sự hỗ trợ của trợ lý AI (Claude). Nhóm đã đọc, chạy,
đối chiếu với thư viện và chịu trách nhiệm về toàn bộ mã nộp. *(Nhóm cập nhật đoạn này cho
đúng với thực tế trước khi nộp, và ghi cùng nội dung vào báo cáo.)*

## Nguồn dữ liệu

AT&T Database of Faces (ORL), Olivetti Research Laboratory, Cambridge. Tham khảo:
F. Samaria, A. Harter, "Parameterisation of a stochastic model for human face identification",
IEEE Workshop on Applications of Computer Vision, 1994.
