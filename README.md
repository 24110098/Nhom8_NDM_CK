# Đồ án 2: Nhận dạng khuôn mặt với LBP, PCA, LDA và phân cụm

Môn Nhận dạng mẫu, Khoa Toán - Tin học, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM.

Kho mã này chứa toàn bộ đồ án: tiền xử lý, LBP, PCA, LDA, k-NN, SVM tuyến tính, K-Means, DBSCAN,
phân cụm phân cấp Ward, kernel PCA và các độ đo, tất cả tự cài bằng NumPy, kèm phần đối chiếu với thư viện
(xem mục "Trạng thái cài đặt"). FaceNet pretrained (thư viện) chỉ dùng làm baseline học sâu để so với LBP.

## Cài đặt

Dùng Python 3.12 (các phiên bản trong `requirements.txt` được ghim theo bản này).

```bash
pip install -r requirements.txt

# Tuỳ chọn: chỉ cần cho notebook 09 và luồng (v) FaceNet của app
pip install torch torchvision tqdm requests
pip install --no-deps facenet-pytorch
```

## Cách chạy

Chạy mọi lệnh từ thư mục gốc của dự án.

```bash
# 1. Đối chiếu mã tự cài với scikit-learn / scikit-image / OpenCV (48 phép kiểm tra khi có FaceNet)
python scripts/verify_sklearn.py

# 2. Chạy các bước cơ bản, lưu hình vào outputs/figures và số liệu vào outputs/results_basic.json
python scripts/run_basic.py

# 3. Mở notebook tái tạo kết quả (chạy theo số thứ tự: notebook 05 và 07 cần siêu tham số do notebook 04 chọn)
jupyter notebook notebooks/01_cac_buoc_co_ban.ipynb

# 4. Web app trực quan (xem mục "Web app" bên dưới)
python app/train_models.py
python -m streamlit run app/app.py
```

## Cấu trúc thư mục

```
data/orl/             Tập ORL/AT&T: s1..s40, mỗi thư mục 10 ảnh PGM 92x112
src/
  data.py             Đọc dữ liệu
  preprocess.py       Chuyển xám, cân bằng histogram, chuẩn hoá kích thước, căn chỉnh hai mắt
  lbp.py              LBP cơ bản, uniform, bất biến xoay riu2; histogram theo lưới ô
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
  model_selection.py  Chọn siêu tham số của phần nhận dạng bằng tập validation (nested cross-validation)
  facenet.py          FaceNet pretrained (nâng cao 4.1): InceptionResnetV1, VGGFace2, embedding 512 chiều
  viz.py              Hàm vẽ hình dùng chung
scripts/
  verify_sklearn.py   Đối chiếu với thư viện
  run_basic.py        Chạy các bước cơ bản
  make_notebook_skeletons.py   Sinh khung notebook 02, 03, 05–08 (ghi đè! dùng: ... 08 để chỉ sinh notebook 08)
app/                  Web app Streamlit 5 trang (chi tiết: app/README_APP.md)
notebooks/
  01_cac_buoc_co_ban.ipynb      các bước cơ bản (đã chạy)
  02_lbp.ipynb                  A: biến thể LBP, khảo sát lưới
  03_giam_chieu.ipynb           B: khảo sát số chiều PCA / LDA
  04_chon_sieu_tham_so.ipynb    chọn siêu tham số của phần nhận dạng bằng tập validation (chạy trước 05 và 07, khoảng 8 phút)
  05_phan_lop.ipynb             C: 4 luồng × 2 bộ phân lớp
  06_phan_cum.ipynb             C: K-Means, DBSCAN và phân cấp Ward
  07_nang_cao_che_khuat.ipynb   nâng cao 4.4: che khuất
  08_nang_cao_khong_gian.ipynb  nâng cao 4.2: kernel PCA, t-SNE, UMAP
  09_so_sanh_lbp_va_facenet.ipynb   nâng cao 4.1: LBP so với FaceNet
outputs/              Hình và số liệu sinh ra khi chạy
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
**Phân cụm**, **Giảm chiều & đánh giá**, **Phân tích mô hình**. Phần nhận dạng dùng siêu tham số notebook 04 đã chọn
(`outputs/tables/04_sieu_tham_so.csv`, dòng fold 0). SVM tuyến tính, K-Means, DBSCAN và phân cấp Ward dùng trực tiếp mã
trong `src/`. Máy đã cài `facenet-pytorch` thì app có thêm luồng (v) FaceNet. Chi tiết: `app/README_APP.md`.

## Kết quả (ORL, seed = 0)

Mọi số làm tròn 3 chữ số thập phân, số 5 ở cuối làm tròn lên (0.9825 → 0.983); số gốc nằm trong `outputs/tables/`.
Số trên app khác các bảng này vì app chỉ dùng một lần chia (xem `app/README_APP.md`).

### Nhận dạng: siêu tham số do validation chọn

k, learning rate, lưới LBP và số chiều chọn ở notebook 04, riêng cho từng luồng × bộ phân lớp và từng fold: 240 ảnh train / 80 ảnh validation,
rồi học lại trên 320 ảnh và đo một lần trên 80 ảnh test. Accuracy test, 5 fold (notebook 05):

| Luồng | k-NN | SVM tuyến tính |
| --- | --- | --- |
| (i) LBP | 0.993 ± 0.006 | 0.995 ± 0.006 |
| (ii) PCA | 0.960 ± 0.015 | 0.955 ± 0.026 |
| (iii) LDA (Fisherfaces) | 0.970 ± 0.013 | 0.955 ± 0.020 |
| (iv) LBP + PCA | 0.975 ± 0.014 | **0.998 ± 0.005** |
| Validation chọn cả tổ hợp | | **0.995 ± 0.006** |

Số chính là **0.995 ± 0.006** (validation chọn cả siêu tham số lẫn tổ hợp). 0.998 là ô cao nhất trong 8 ô, chỉ hơn LBP + SVM 1 ảnh.

Che khuất, cùng siêu tham số (notebook 07, `src/occlusion.py` của nhóm; có cân bằng histogram). Mỗi ô: sạch / ngẫu nhiên 30% / kính râm / khẩu trang.

| Luồng | k-NN | SVM tuyến tính |
| --- | --- | --- |
| **LBP** | **0.993 / 0.918 / 0.990 / 0.893** | 0.995 / 0.280 / 0.358 / 0.190 |
| LBP + PCA | 0.975 / 0.400 / 0.688 / 0.185 | 0.998 / 0.175 / 0.230 / 0.103 |
| LDA | 0.970 / 0.255 / 0.540 / 0.113 | 0.955 / 0.398 / 0.428 / 0.203 |
| PCA | 0.960 / 0.293 / 0.695 / 0.103 | 0.955 / 0.305 / 0.378 / 0.103 |
| LBP, lưới 7×7 cố định | 0.983 / 0.983 / 0.988 / 0.965 | 0.990 / 0.660 / 0.903 / 0.510 |

Validation chỉ có ảnh sạch nên hay chọn lưới thô (3×3, 5×5); lưới thô kém bền hơn 7×7 khi ảnh bị che.

### Cấu hình cố định

Lưới 7×7, PCA 50, LDA có n_pca = 150 và 39 hướng, k = 1, learning rate 0.1. Dùng để so với kết quả validation, và cho khảo sát, phân cụm, không gian 2D, FaceNet.
Hàng "LDA theo n_pca" đo riêng bằng `cross_validate` với `LDAStream(n_pca=...)`, chưa có ô tương ứng trong notebook.

| Thí nghiệm | Kết quả |
| --- | --- |
| Nhận dạng, 5-fold (notebook 05): LBP / PCA / LDA / LBP+PCA | k-NN 0.983 / 0.955 / 0.970 / 0.968; SVM 0.990 / 0.948 / 0.963 / 0.983 |
| PCA(50) + 1-NN, 5-fold | accuracy 0.955 ± 0.015, F1 macro 0.952 ± 0.013 |
| PCA(50) + 3-NN, 5-fold | accuracy 0.943 ± 0.022, F1 macro 0.936 ± 0.026 |
| K-Means (K = 40) trên PCA(50) | silhouette 0.217, Rand Index 0.975, ARI 0.521, purity 0.673 |
| Phân cấp Ward (K = 40), PCA(50) / LBP | ARI 0.622 / 0.654, purity 0.748 / 0.775 (khớp sklearn, ARI 1.000) |
| PCA: số chiều giữ 90% / 95% phương sai | 136 / 216 |
| LBP 1-NN chi2: basic / uniform / riu2 | 0.990 / 0.983 / 0.973 (12544 / 2891 / 490 chiều) |
| DBSCAN trên PCA(50) cosine (min_samples 3, eps 0.153) | 53 cụm, nhiễu 37%, silhouette 0.426, ARI 0.436 |
| (iii) LDA + 1-NN theo n_pca = 50 / 100 / 150 / 200 / 280 (= N − C) | 0.978 / 0.985 / 0.970 / 0.958 / 0.483 |
| Căn chỉnh hai mắt, test xoay ±20°, PCA(50) + 1-NN (notebook 01) | sạch 0.955 / xoay 0.738 / `align_face` với `desired_left_eye` theo ORL (0.329, 0.442) 0.953 / với mặc định (0.30, 0.38) 0.338 |
| Phân cụm theo số chiều PCA, 40 người (notebook 06 §6a) | K-Means: ARI cao nhất 0.587 ở k = 20 (0.357 ở k = 5, 0.424 ở k = 200); DBSCAN: ARI 0.52–0.59 với k ≥ 20; Ward: cao nhất 0.661 ở k = 30, 0.60–0.64 với k ≥ 20 |
| Phân cụm 12 người chưa thấy, PCA / LDA học trên 28 người (§6b), K-Means ARI ở 27 chiều | PCA 0.612 / LDA 0.779 (LDA hơn PCA ở mọi số chiều); Ward: PCA 0.710 / LDA 0.815 |
| Khảo sát số chiều, 1-NN Euclid, 5-fold (notebook 03) | PCA tốt nhất 0.963 ở k = 100–150; LDA cao nhất 0.970 ở 39 hướng (0.885 ở 5 hướng) |
| (v) FaceNet pretrained + 1-NN cosine, 5-fold (notebook 09) | accuracy 1.000 (0/400 ảnh sai; LBP sai 7/400). Với 1 ảnh train mỗi người: FaceNet 1.000 / LBP 0.677 |

## Trạng thái cài đặt

Mọi khung hàm trước đây đã được cài; `scripts/verify_sklearn.py` đạt 48/48 phép đối chiếu
(gồm cả các phép kiểm FaceNet, chỉ chạy khi đã cài `facenet-pytorch`).

| Việc | Nơi cài | Kiểm chứng |
| --- | --- | --- |
| Luồng (iii) LDA (Fisherfaces) | `src/evaluation.py`: `LDAStream` (mặc định `n_pca=150`) | notebook 03, 05 |
| Khảo sát số chiều PCA / LDA | `src/evaluation.py`: `survey_dimensions` | notebook 03 |
| Chọn siêu tham số bằng validation (k, learning rate, lưới LBP, số chiều) | `src/model_selection.py`: `choose_all`, `cross_validate_chosen` | khớp `GridSearchCV` và khớp khi tính lại độc lập; notebook 04, dùng ở notebook 05, 07 và app |
| Nâng cao 4.2: Kernel PCA | `src/kernel_pca.py`: `KernelPCA` | khớp sklearn (sai lệch cỡ 5e-15); notebook 08 |
| Phân cụm phân cấp Ward | `src/clustering.py`: `Agglomerative` (nhóm tự cài) | khớp sklearn và scipy; notebook 06 mục 5b |
| Nâng cao 4.4: che khuất | `src/occlusion.py` (nhóm tự cài) | notebook 07 |
| Nâng cao 4.1: so với FaceNet | `src/facenet.py`; `EmbeddingStream` trong `src/evaluation.py` | notebook 09 |

Ghi chú về LDA: nếu để `n_pca = N − C` (280 với 5-fold ORL), ma trận tán xạ trong lớp gần suy biến
và 1-NN chỉ còn 0.48, nên `LDAStream` mặc định dùng 150 chiều PCA; khi nhận dạng, validation chọn 50 hoặc 75.

## Đối chiếu với đề (Đồ án 2)

| Yêu cầu của đề | Ở đâu |
| --- | --- |
| Tiền xử lý: xám, cân bằng sáng, chuẩn hoá kích thước, căn chỉnh | `src/preprocess.py`; notebook 01 mục 1 (có thí nghiệm căn chỉnh) |
| LBP cơ bản + uniform + rotation-invariant, histogram theo lưới | `src/lbp.py`; notebook 02 |
| PCA, LDA tự cài; trực quan Eigenfaces / Fisherfaces | `src/pca.py`, `src/lda.py`; notebook 01, 03 |
| Bài toán 1: 4 luồng × (k-NN, SVM), accuracy / F1 macro / confusion, 5-fold CV | notebook 05; notebook 04 (chọn siêu tham số bằng validation) |
| Bài toán 2: K-Means + DBSCAN + phân cụm phân cấp (Ward, nhóm tự cài); silhouette, Rand Index, purity (thêm ARI) | `src/clustering.py`, `src/metrics.py`; notebook 06 |
| Khảo sát số chiều PCA/LDA cho phân lớp **và** phân cụm | notebook 03 (phân lớp), notebook 06 mục 6 (phân cụm) |
| Đối chiếu với scikit-learn | `scripts/verify_sklearn.py` (48/48) và các ô "Đối chiếu" |
| Nâng cao: kernel PCA / t-SNE / UMAP | `src/kernel_pca.py`; notebook 08; trang ② của app |
| Nâng cao: demo webcam | `app/` (Streamlit) |
| Nâng cao: che khuất | `src/occlusion.py`; notebook 07 |
| Nâng cao: so với đặc trưng học sâu (FaceNet/ArcFace) | `src/facenet.py`; notebook 09; luồng (v) của app |
| Báo cáo PDF 15–20 trang, slide, phân công, khai báo AI | nhóm tự làm, ngoài kho mã |

## Thư viện được dùng ở đâu

- **Tự cài bằng NumPy:** toàn bộ `src/` trừ các việc sau.
- **Pillow:** đọc file ảnh và resize (`src/data.py`, `src/preprocess.py`).
- **Matplotlib:** vẽ hình (`src/viz.py`).
- **scikit-learn, scikit-image, OpenCV:** trong `scripts/verify_sklearn.py` và các ô
  "Đối chiếu" của notebook. Ngoài ra, theo hướng dẫn mục 4.2: **t-SNE** (`sklearn.manifold.TSNE`) và
  **UMAP** (gói `umap-learn`, tuỳ chọn) chỉ dùng để VẼ ở notebook 08; kernel PCA thì tự cài.
- **PyTorch, facenet-pytorch:** chỉ trong `src/facenet.py`, làm baseline pretrained (không huấn luyện lại trên ORL).
- **Web app:** xem `app/README_APP.md` và mục 3.10 của PDF hướng dẫn.

## Khai báo sử dụng AI

Phần mã nền trong kho này được viết với sự hỗ trợ của trợ lý AI (Claude). Nhóm đã đọc, chạy,
đối chiếu với thư viện và chịu trách nhiệm về toàn bộ mã nộp. *(Nhóm cập nhật đoạn này cho
đúng với thực tế trước khi nộp, và ghi cùng nội dung vào báo cáo.)*

## Nguồn dữ liệu

AT&T Database of Faces (ORL), Olivetti Research Laboratory, Cambridge. Tham khảo:
F. Samaria, A. Harter, "Parameterisation of a stochastic model for human face identification",
IEEE Workshop on Applications of Computer Vision, 1994.
