# Dàn ý báo cáo Đồ án 2: Nhận dạng khuôn mặt với LBP, PCA, LDA và phân cụm

Đề yêu cầu báo cáo **PDF khoảng 15–20 trang**, gồm các phần:
- giới thiệu
- khảo sát ngắn các phương pháp liên quan
- mô tả dữ liệu
- thiết kế hệ thống
- thí nghiệm, kết quả, thảo luận
- kết luận
- tài liệu tham khảo
- phân công công việc (kèm **tỷ lệ đóng góp** từng thành viên)
- **khai báo việc dùng AI trợ lý lập trình**

Dàn ý dưới đây bám theo cấu trúc đó. Mỗi mục ghi:
- số trang gợi ý;
- tiêu chí rubric mà mục đó "ăn điểm" (R1–R8);
- hình / bảng đã có sẵn trong `outputs/`;
- số liệu đã đo (ORL, stratified 5-fold, seed 0).

Phần **[Nhóm viết]** là phần nhận xét / lời văn nhóm cần tự viết.

Rubric (đề, Đồ án 2):

| Mã | Tiêu chí | Điểm |
|---|---|---|
| R1 | Dữ liệu, tiền xử lý, căn chỉnh | 1.0 |
| R2 | LBP | 1.5 |
| R3 | PCA & LDA | 1.5 |
| R4 | Nhận dạng có giám sát | 2.0 |
| R5 | Phân cụm | 1.5 |
| R6 | Báo cáo | 1.0 |
| R7 | Trình bày | 1.5 |
| R8 | Điểm cộng | 0.5–1.5 |

---

## Trang bìa, mục lục (không tính trang)
- Tên trường, khoa, môn; tên đồ án; tên nhóm, MSSV; giảng viên; ngày nộp.
- Mục lục, danh mục hình, danh mục bảng.

## Tóm tắt (khoảng 1/3 trang)
- Một đoạn: bài toán, dữ liệu, các phương pháp, kết quả chính.
- Kết quả chính:
  - LBP + SVM đạt **0.990 ± 0.005**.
  - K-Means K = 40 đạt ARI 0.52.
  - LBP bền nhất khi bị che khuất.
- Phần nâng cao đã làm: so sánh LBP với FaceNet, Kernel PCA / t-SNE / UMAP, app demo webcam, che khuất.

---

## 1. Giới thiệu (khoảng 1 trang)
- 1.1 Bối cảnh: nhận dạng khuôn mặt (xác minh, định danh). Khó khăn: ánh sáng, tư thế, biểu cảm, che khuất, số mẫu ít so với số chiều (D = 10304 ≫ N).
- 1.2 Mục tiêu đồ án: pipeline đầy đủ.
  - (a) Trích đặc trưng LBP.
  - (b) Giảm chiều PCA, LDA.
  - (c) Phân lớp danh tính.
  - (d) Phân cụm ảnh chưa gán nhãn.
- 1.3 Đóng góp / phạm vi:
  - Tự cài lõi bằng NumPy và đối chiếu với scikit-learn (32/32 phép kiểm đạt).
  - Phần nâng cao: 4.2 trực quan hoá, 4.3 app webcam, 4.4 che khuất.
  - Baseline học sâu: so sánh LBP với embedding FaceNet pretrained (notebook 08).
- 1.4 Cấu trúc báo cáo.

## 2. Khảo sát ngắn các phương pháp liên quan (khoảng 1.5 trang)
- **Eigenfaces:** Turk & Pentland (1991). PCA trên ảnh mặt; nhược điểm là nhạy ánh sáng.
- **Fisherfaces:** Belhumeur, Hespanha & Kriegman (1997). PCA rồi LDA, cực đại tỉ số tán xạ giữa lớp / trong lớp.
- **LBP:** Ojala, Pietikäinen & Mäenpää (2002) với LBP uniform và bất biến xoay; Ahonen, Hadid & Pietikäinen (2006) với histogram theo lưới ô kèm χ².
- **Phân cụm:** K-Means, k-means++ (Arthur & Vassilvitskii 2007); DBSCAN (Ester và cộng sự 1996); phân cụm phân cấp gộp với tiêu chí Ward (Ward 1963), cập nhật khoảng cách theo công thức Lance–Williams; nhắc ngắn GMM như lựa chọn khác.
- **Trực quan hoá:** Kernel PCA (Schölkopf và cộng sự 1998), t-SNE (van der Maaten & Hinton 2008), UMAP (McInnes và cộng sự 2018).
- **Học sâu (bối cảnh):** FaceNet (Schroff và cộng sự 2015), ArcFace (Deng và cộng sự 2019). FaceNet: học vector nhúng bằng triplet loss, ‖f(a) − f(p)‖² + α < ‖f(a) − f(n)‖². Đồ án dùng FaceNet pretrained làm baseline (mục 6.6e).
- **[Nhóm viết]** Bảng tổng kết ngắn: phương pháp, ý tưởng, ưu, nhược.

## 3. Dữ liệu (khoảng 1 trang) · R1
- **ORL/AT&T:** 40 người × 10 ảnh, xám 8 bit, 92×112. Biến thiên về ánh sáng, biểu cảm, kính, xoay nhẹ.
- **Khám phá dữ liệu (EDA):**
  - Ảnh mẫu: `outputs/figures/01_anh_mau.png`.
  - Thống kê: số ảnh mỗi lớp, phân bố độ sáng.
  - **[Nhóm viết]** nhận xét về độ khó.
- **Chia dữ liệu:**
  - **Stratified 5-fold, seed 0**: mỗi fold có 8 ảnh huấn luyện và 2 ảnh kiểm thử mỗi người.
  - Mọi mô hình `fit` chỉ trên fold huấn luyện (không rò rỉ dữ liệu).
  - App dùng fold 0: 320 ảnh gallery, 80 ảnh giữ lại.

## 4. Thiết kế hệ thống (khoảng 1.5 trang) · R6
- **Sơ đồ pipeline** (vẽ lại hoặc chụp sơ đồ tổng quan trong app, trang ①):

  ```
  ảnh → tiền xử lý → {LBP | PCA | LDA | LBP + PCA} → {k-NN | SVM} → danh tính
                                                   → {K-Means | DBSCAN} → nhóm người
  ```
- **Cấu trúc mã nguồn:**
  - `src/`: data, preprocess, lbp, pca, lda, classifiers, clustering, metrics, evaluation, kernel_pca, occlusion.
  - `notebooks/`: 01–08 (08: baseline FaceNet).
  - `scripts/verify_sklearn.py`.
  - `app/`.
- **Giao diện luồng đặc trưng** `fit` / `transform`:
  - Các lớp `PCAStream`, `LBPStream`, `LDAStream`, `LBPPCAStream`.
  - Hàm `cross_validate(make_stream, make_classifier, ...)` đảm bảo không rò rỉ dữ liệu.
- **Nguyên tắc cài đặt:**
  - Lõi tự cài bằng NumPy.
  - scikit-learn, scikit-image chỉ dùng để đối chiếu.
  - Pillow dùng cho resize / affine.

## 5. Phương pháp (khoảng 5 trang) · R1, R2, R3, R4, R5
Mỗi mục gồm: công thức, mã giả (pseudocode) ngắn, và cách kiểm chứng với thư viện.

### 5.1 Tiền xử lý và căn chỉnh khuôn mặt (R1)
- **Xám:** Y = 0.299R + 0.587G + 0.114B.
- **Resize:** về 92×112.
- **Cân bằng histogram:** s_k = round((cdf(k) − cdf_min)/(HW − cdf_min) · 255).
- **Căn chỉnh hai mắt `align_face`** (bản nhóm tự cài):
  - Phép đồng dạng: xoay quanh trung điểm hai mắt, co giãn, rồi đặt mắt trái ở `desired_left_eye`.
  - Ánh xạ ngược kèm nội suy song tuyến tính `_bilinear_sample`.
  - Công thức: p_gốc = c + R(θ)(p_ra − t)/scale, với scale = (1 − 2x_l)·w / ‖R − L‖.
- **Kiểm chứng:** cân bằng histogram lệch tối đa 1 mức xám so với `cv2.equalizeHist`.
- **Mã giả:** `preprocess_image`, `align_face`.

### 5.2 Trích đặc trưng LBP (R2)
- **LBP cơ bản:** LBP = Σₚ s(gₚ − g_c)·2ᵖ, 256 mã.
- **Uniform:** U ≤ 2 lần chuyển bit, 58 mẫu + 1 nhãn chung = 59 bin.
- **Bất biến xoay riu2:** 10 bin.
- **Histogram theo lưới ô** 7×7: nối các ô. Uniform cho 2891 chiều, basic 12544, riu2 490.
- **Khoảng cách χ²:** d(a, b) = Σ (aⱼ − bⱼ)² / (aⱼ + bⱼ).
- **Kiểm chứng** (`scripts/verify_sklearn.py`):
  - LBP cơ bản: bản vector hoá khớp vòng lặp từng pixel; khớp `skimage.feature.local_binary_pattern` ở 4 láng giềng ngang/dọc. skimage nội suy 4 láng giềng chéo nên không so được cả 8.
  - Uniform: bảng tra có đúng 58 mẫu uniform và 198 mã chung nhãn 58.
  - riu2: bảng tra đúng, khớp tính tay từng pixel, bất biến khi xoay 90/180/270°.
- Hình: `02_ma_lbp.png`.

### 5.3 PCA / Eigenfaces (R3)
- Trừ trung bình; ma trận hiệp phương sai S = X_cᵀX_c/(N − 1).
- **Mẹo Gram khi D > N:** phân rã G = X_cX_cᵀ, rồi w = X_cᵀv/√γ.
- Chiếu z = Wᵀ(x − μ); tái tạo x̂ = μ + Wz.
- Kiểm chứng với `sklearn.decomposition.PCA`; vector riêng chỉ xác định đến dấu.

### 5.4 LDA / Fisherfaces (R3)
- **Ma trận tán xạ:**
  - S_W = Σ_c Σ_{i∈c}(xᵢ − μ_c)(xᵢ − μ_c)ᵀ.
  - S_B = Σ_c n_c(μ_c − μ)(μ_c − μ)ᵀ.
- **Bài toán trị riêng:** S_B w = λS_W w, giải bằng cách làm trắng S_W; tối đa C − 1 = 39 hướng.
- **Fisherfaces:** PCA về n_pca chiều trước, vì hạng của S_W ≤ N − C, nên S_W suy biến khi D lớn.
- Kiểm chứng với `LinearDiscriminantAnalysis`.

### 5.5 Bộ phân lớp (R4)
- **k-NN:** ba khoảng cách (Euclid bình phương, χ², cosine), bỏ phiếu đa số.
- **SVM tuyến tính one-vs-rest:**
  - Hàm mất mát: L = λ/2‖w‖² + 1/N Σ max(0, 1 − tᵢ(w·xᵢ + b)).
  - Gradient descent; chuẩn hoá đặc trưng theo tập huấn luyện.
  - Vẽ đường hội tụ `loss_history_`.
- Kiểm chứng: so với `LinearSVC` (C = 1/(λN)), trùng dự đoán 98% (PCA) và 100% (LBP).

### 5.6 Phân cụm (R5)
- **K-Means** khởi tạo k-means++: tối thiểu J = Σ‖x − μ_c(x)‖².
- **DBSCAN:**
  - Điểm lõi / biên / nhiễu theo eps và min_samples.
  - Chọn eps bằng đồ thị k-distance.
  - Khoảng cách: cosine cho PCA, Euclid cho LBP.
- Kiểm chứng DBSCAN với sklearn: điểm lõi trùng khớp, ARI = 1.000.
- **Phân cụm phân cấp gộp, Ward** (`Agglomerative`, nhóm tự cài):
  - Bắt đầu mỗi điểm là một cụm; mỗi bước gộp hai cụm có khoảng cách Ward nhỏ nhất, tức hai cụm mà khi gộp làm tổng bình phương trong cụm tăng ít nhất: Δ(A, B) = n_A n_B / (n_A + n_B) · ‖μ_A − μ_B‖².
  - Cập nhật khoảng cách sau khi gộp a, b (Lance–Williams, trên d² Euclid): d²(a∪b, k) = [(n_a + n_k) d²(a, k) + (n_b + n_k) d²(b, k) − n_k d²(a, b)] / (n_a + n_b + n_k).
  - Dừng ở n_clusters cụm (chụp nhãn khi còn đúng n_clusters cụm); `merges_` lưu (cụm a, cụm b, khoảng cách gộp, kích thước) để vẽ dendrogram.
  - Độ phức tạp O(N³) thời gian, O(N²) bộ nhớ; với 400 ảnh là chấp nhận được.
  - Kiểm chứng (notebook 05 §5b): so với `sklearn.cluster.AgglomerativeClustering(linkage="ward")`, ARI = 1.000 trên cả PCA 50 và LBP; độ cao các lần gộp trùng `scipy.cluster.hierarchy.linkage(method="ward")`.

### 5.7 Độ đo đánh giá
- **Phân lớp:** accuracy, precision / recall / F1 macro, ma trận nhầm lẫn.
- **Phân cụm:**
  - silhouette s(i) = (b − a)/max(a, b);
  - Rand Index; ARI;
  - purity = 1/N Σₖ maxⱼ |cụm k ∩ lớp j|.
- Nêu rõ: **Rand Index gần 1 kể cả khi phân cụm kém** khi có 40 cụm, nên báo kèm ARI.

## 6. Thí nghiệm và kết quả (khoảng 5–6 trang)

### 6.1 Thiết lập chung
- Môi trường: Python, NumPy.
- Đánh giá: 5-fold, seed 0, báo mean ± std.
- Siêu tham số mặc định:
  - LBP uniform, lưới 7×7.
  - PCA 50.
  - LDA với n_pca = 150.
  - 1-NN.
  - SVM: λ, lr, n_iters (ghi theo notebook 04).

### 6.2 Khảo sát LBP (R2), notebook 02
**Bảng 1. Biến thể LBP** (1-NN χ², lưới 7×7; `02_so_sanh_bien_the.csv`)

| Biến thể | Số chiều | Accuracy | F1 macro |
|---|---|---|---|
| basic | 12544 | 0.990 ± 0.012 | 0.989 |
| uniform | 2891 | 0.982 ± 0.013 | 0.981 |
| riu2 | 490 | 0.972 ± 0.018 | 0.969 |

**Bảng 2. Kích thước lưới** (uniform; `02_khao_sat_luoi.csv`, hình `02_khao_sat_luoi.png`)

| Lưới | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| Accuracy | 0.993 | 0.985 | 0.982 | 0.980 |

- **[Nhóm viết]** nhận xét:
  - Đánh đổi giữa số chiều và accuracy.
  - Vì sao vẫn chọn uniform 7×7: chuẩn của Ahonen, gọn hơn basic 4 lần.
  - Lưới thô tốt nhất trên ORL, có thể vì ảnh đã cắt và căn khá chuẩn.

### 6.3 Giảm chiều PCA / LDA (R3), notebook 03
- **Hình:**
  - Eigenfaces `03_eigenfaces.png`, fisherfaces `03_fisherfaces.png`.
  - Phương sai tích luỹ `03_phuong_sai_tich_luy.png`.
  - Tái tạo theo k `07_tai_tao.png`.
- **Khảo sát số chiều** (`03_khao_sat_so_chieu.png`, `.csv`):
  - PCA tốt nhất **0.963 ở k = 100–150**.
  - LDA tăng dần tới **0.970 ở 39 hướng**.
- **n_pca của Fisherfaces** (LDA + 1-NN):

| n_pca | 50 | 100 | 150 | 200 | 280 = N − C |
|---|---|---|---|---|---|
| Accuracy | 0.977 | 0.985 | 0.970 | 0.957 | **0.482** |

  Nhận xét: n_pca = N − C làm S_W gần suy biến.
- **[Nhóm viết]** giải thích eigenface đầu thường mang thông tin ánh sáng; fisherface thì tập trung vào vùng mắt, mũi, miệng.

### 6.4 Bài toán 1: Nhận dạng danh tính (R4), notebook 04
**Bảng 3. 4 luồng × 2 bộ phân lớp** (`04_bang_ket_qua.csv`)

| Luồng | 1-NN | SVM tuyến tính |
|---|---|---|
| (i) LBP | 0.982 ± 0.013 (F1 0.981) | **0.990 ± 0.005** (F1 0.989) |
| (ii) PCA 50 | 0.955 ± 0.015 (F1 0.952) | 0.948 ± 0.029 (F1 0.939) |
| (iii) LDA (PCA 150) | 0.970 ± 0.010 (F1 0.968) | 0.963 ± 0.018 (F1 0.960) |
| (iv) LBP + PCA 50 | 0.968 ± 0.013 (F1 0.966) | 0.983 ± 0.006 (F1 0.981) |

- Ma trận nhầm lẫn của cấu hình tốt nhất: `04_confusion_tot_nhat.png`.
- Phân tích siêu tham số: k của k-NN, khoảng cách (Euclid / χ² / cosine), λ và lr của SVM, kèm đường hội tụ. **[Nhóm bổ sung hình từ notebook 04 nếu có.]**
- **[Nhóm viết]** các cặp người hay bị nhầm, xem ảnh và giải thích.

### 6.5 Bài toán 2: Phân cụm (R5), notebook 05
**Bảng 4. K-Means, DBSCAN và phân cấp Ward** (`05_so_sanh_kmeans_dbscan.csv`)

| Đặc trưng | Thuật toán | Số cụm | Nhiễu | Silhouette | RI | ARI | Purity |
|---|---|---|---|---|---|---|---|
| PCA 50 | K-Means K = 40 | 40 | 0% | 0.217 | 0.976 | 0.521 | 0.673 |
| PCA 50 | DBSCAN (cosine, eps 0.153, ms 3) | 53 | 37% | 0.426 | 0.984 | 0.436 | 0.610 |
| LBP | K-Means K = 40 | 40 | 0% | 0.102 | 0.975 | 0.514 | 0.673 |
| LBP | DBSCAN (Euclid, eps 0.81, ms 3) | 44 | 40% | 0.229 | 0.986 | 0.527 | 0.600 |
| PCA 50 | Phân cấp Ward, 40 cụm | 40 | 0% | 0.244 | 0.982 | **0.622** | 0.748 |
| LBP | Phân cấp Ward, 40 cụm | 40 | 0% | 0.124 | 0.983 | **0.654** | 0.775 |

- Ward cho ARI và purity cao nhất ở cả hai đặc trưng (hơn K-Means khoảng 0.10–0.14 ARI), không bỏ điểm nào là nhiễu.
- Hình: `05_dendrogram_ward.png` (dendrogram PCA 50, cắt ở 40 cụm); `05_ward_theo_k.png` cùng bảng `05_ward_theo_k.csv`: ARI của Ward trên PCA 50 là 0.222 / 0.401 / 0.522 / 0.622 / 0.698 / 0.677 / 0.628 ở K = 10 / 20 / 30 / 40 / 50 / 60 / 80 (cao nhất ở K = 50), luôn trên K-Means (0.179 … 0.602).
- Theo số chiều PCA (§6a, 40 người, K = 40): Ward ARI 0.39 (k = 5), 0.55 (10), 0.64 (20), cao nhất 0.661 ở k = 30, rồi giữ 0.60–0.64 tới k = 200; K-Means giảm từ 0.587 (k = 20) xuống 0.424 (k = 200).
- 12 người chưa thấy (§6b, K = 12): Ward ARI ở 27 chiều: PCA 0.710 / LDA 0.815 (cao nhất 0.843 ở 15 chiều LDA); LDA vẫn hơn PCA với mọi thuật toán.

- **Hình:**
  - k-distance `05_k_distance.png`; khảo sát eps `05_dbscan_theo_eps.png` (`05_dbscan_khao_sat.csv`).
  - Cụm 2D `05_cum_2d.png`; thành viên cụm `05_thanh_vien_cum.png` (so sánh trực quan, R5).
- **Ảnh hưởng số chiều PCA / LDA đến phân cụm** (yêu cầu bắt buộc):
  - Hình `05_so_chieu_pca.png`: K-Means ARI cao nhất **0.587 ở k = 20** (0.357 ở k = 5, 0.424 ở k = 200).
  - Hình `05_so_chieu_pca_lda.png`, 12 người chưa thấy, PCA / LDA học trên 28 người: ở 27 chiều, **LDA ARI 0.779 so với PCA 0.612**.
- **[Nhóm viết]** nhận xét:
  - DBSCAN có silhouette cao vì loại bỏ điểm nhiễu (chỉ tính trên điểm giữ lại).
  - RI ít phân biệt giữa các cấu hình.
  - LDA phân cụm trên chính người đã học nhãn sẽ lạc quan quá mức.

### 6.6 Phần nâng cao (R8)
- **(a) Căn chỉnh hai mắt** (notebook 01): ảnh kiểm thử xoay ±20°, PCA 50 + 1-NN.

| Cấu hình | Accuracy |
|---|---|
| Sạch | 0.955 |
| Xoay, không căn | 0.738 |
| `align_face`, `desired_left_eye` theo hình học ORL (0.329, 0.442) | 0.953 |
| `align_face`, mặc định (0.30, 0.38) | 0.338 |

  Lưu ý khi viết: tham số mặc định lệch hình học gallery ORL. Nên nêu rõ đã dùng giá trị theo ORL.
- **(b) Che khuất** (notebook 06, `06_che_khuat_tong_hop.csv`): che trên ảnh gốc rồi mới tiền xử lý; 1-NN, có cân bằng histogram.

| Luồng | Sạch | Ngẫu nhiên 30% | Kính râm | Khẩu trang |
|---|---|---|---|---|
| LBP | 0.982 | 0.983 | 0.988 | 0.965 |
| LBP + PCA | 0.968 | 0.787 | 0.903 | 0.390 |
| LDA | 0.970 | 0.355 | 0.395 | 0.148 |
| PCA | 0.955 | 0.303 | 0.720 | 0.098 |

  - Hình: `06_minh_hoa_che.png`, `06_vi_tri_dai_che.png`, `06_che_khuat.png`, `06_kinh_ram_khau_trang.png`.
  - Kèm bảng SVM (CLAUDE.md mục 4).
  - Nhận xét: đặc trưng cục bộ (LBP + χ²) bền; đặc trưng toàn cục (PCA, LDA) sụp khi bị che.
- **(c) Trực quan hoá không gian** (notebook 07, `07_khong_gian_2d.csv`): 12 người, không gian học trên 28 người còn lại; mỗi ô là (1-NN 2D / trustworthiness).

| Đặc trưng | PCA 2D | Kernel PCA | t-SNE | UMAP |
|---|---|---|---|---|
| Pixel → PCA 50 | 0.475 / 0.852 | 0.475 / 0.800 | 0.975 / 0.988 | 0.950 / 0.985 |
| LBP → PCA 50 | 0.533 / 0.832 | 0.592 / 0.847 | 0.975 / 0.973 | 0.875 / 0.978 |
| LDA 27 chiều | 0.442 / 0.858 | 0.650 / 0.899 | 0.992 / 0.995 | 0.983 / 0.990 |

  Hình: `07_luoi_khong_gian.png`, `07_kernel_pca_gamma.png`, `07_tsne_perplexity.png`.
- **(d) App demo webcam** (Streamlit, 5 trang): 1–1.5 trang, kèm 3–4 ảnh chụp màn hình.
  - Pipeline theo nguồn ảnh: tìm mặt (MB-LBP cascade chỉ để đề xuất vị trí, chọn bằng LDA mặt / không mặt), căn chỉnh theo DFFS hoặc hai mắt, 4 luồng, ngưỡng người lạ chọn từ dữ liệu.
  - Mô hình 3D: PCA từng bước, K-Means, DBSCAN.
  - Phân tích: FAR / FRR, EER, d′.
  - Kết quả tìm mặt trên ảnh tổng hợp: phát hiện mặt 100%, nhận đúng người 67% (trần 75% khi biết sẵn khung đúng).
  - Tham khảo `app/GIAI_THICH_APP.md`.
- **(e) So sánh LBP với đặc trưng học sâu FaceNet** (notebook 08; yêu cầu nâng cao đầu tiên của đề): khoảng 1–1.5 trang.
  - **Thiết lập** [điền theo notebook 08]:
    - Mô hình pretrained: tên thư viện, bộ trọng số (ví dụ VGGFace2 hoặc CASIA-WebFace).
    - Kích thước vector nhúng (embedding), thường 512 chiều; có chuẩn hoá L2 không.
    - Chuẩn bị ảnh cho mạng: ảnh ORL xám nhân thành 3 kênh, resize về kích thước đầu vào của mạng (FaceNet thường dùng 160×160), chuẩn hoá theo cách của mô hình. Có căn chỉnh hay dùng nguyên ảnh ORL đã cắt sẵn.
    - Mạng **chỉ dùng để trích đặc trưng**, không huấn luyện lại (không fine-tune) trên ORL. Ghi rõ điều này để khớp quy định "thư viện chỉ dùng cho baseline".
  - **So sánh công bằng:** cùng stratified 5-fold, seed 0; cùng hai bộ phân lớp tự cài trong `src/`:
    - k-NN: cosine hoặc Euclid cho FaceNet, χ² cho LBP.
    - SVM tuyến tính.
  - **Bảng 5. LBP và FaceNet** [điền số từ notebook 08]:

    | Đặc trưng | Số chiều | 1-NN | SVM tuyến tính | Thời gian trích / ảnh |
    |---|---|---|---|---|
    | LBP uniform 7×7 | 2891 | 0.982 ± 0.013 | 0.990 ± 0.005 | … ms |
    | LBP + PCA 50 | 50 | 0.968 ± 0.013 | 0.983 ± 0.006 | … ms |
    | FaceNet | 512 | … | … | … ms (CPU / GPU) |

  - **Nếu notebook 08 có làm, nên thêm** (mỗi mục một hình hoặc một dòng bảng):
    - Phân cụm K-Means / DBSCAN / Ward trên embedding FaceNet (ARI, purity), so với Bảng 4.
    - Độ bền khi bị che khuất (kính râm, khẩu trang), so với Bảng che khuất ở mục (b).
    - t-SNE của embedding FaceNet, đặt cạnh t-SNE của LBP.
  - **[Nhóm viết] nhận xét gợi ý:**
    - Trên ORL, LBP đã gần trần (0.99), nên khoảng cách với FaceNet nhỏ. FaceNet thường có lợi rõ hơn trên dữ liệu khó (LFW: tư thế, ánh sáng tự nhiên).
    - FaceNet học trên hàng triệu ảnh ngoài; LBP không cần huấn luyện và giải thích được (histogram theo vùng).
    - Chi phí: vài MB tham số, cần PyTorch / TensorFlow, chậm hơn trên CPU. LBP chạy bằng NumPy trong vài mili giây.
    - Lệch miền (domain shift): ảnh ORL xám, độ phân giải thấp so với dữ liệu huấn luyện của FaceNet (ảnh màu).

## 7. Thảo luận (khoảng 1.5 trang) · R6
**[Nhóm viết]** Các ý nên có:
- Vì sao LBP tốt nhất: đặc trưng cục bộ, bất biến với thay đổi độ sáng đơn điệu, χ² hợp với histogram. Đổi lại số chiều lớn và khó giải thích theo từng chiều.
- PCA giữ hướng có phương sai lớn (ánh sáng, tư thế), không phải hướng tách người, nên kém LDA. LDA lại phụ thuộc vào n_pca.
- SVM so với k-NN: SVM tốt hơn trên LBP và LBP + PCA, nhưng kém hơn một chút trên PCA và LDA. Thảo luận về chuẩn hoá đặc trưng và số mẫu ít (8 ảnh mỗi người).
- So sánh K-Means, DBSCAN và phân cấp Ward: DBSCAN không cần biết số cụm nhưng bỏ đi khoảng 40% điểm là nhiễu (mật độ của ORL không đều); Ward không cần khởi tạo ngẫu nhiên (kết quả tất định), cho cả cây gộp để chọn số cụm, nhưng tốn O(N³) và gộp rồi không tách lại được.
- Số chiều tối ưu cho phân cụm (khoảng 20) nhỏ hơn số chiều tối ưu cho phân lớp (100–150).
- Đặc trưng thủ công (LBP) so với đặc trưng học sâu (FaceNet): độ chính xác, chi phí, khả năng giải thích, độ bền (theo kết quả mục 6.6e).
- Hạn chế:
  - ORL nhỏ và ít biến thiên; ảnh đã cắt sẵn.
  - Baseline học sâu chỉ dùng mô hình pretrained, không fine-tune trên ORL.
  - Căn chỉnh phụ thuộc vào dò mắt.
  - Kết quả của app chỉ trên một lần chia dữ liệu.
- Thời gian chạy: các luồng đều ở mức mili giây mỗi ảnh (lấy số liệu từ trang ⑤ của app).

## 8. Kết luận và hướng phát triển (khoảng 1/2 trang)
- **Tóm tắt:** đủ 4 luồng × 2 bộ phân lớp; LBP + SVM tốt nhất (0.990); LDA hơn PCA trong phân cụm người mới; LBP bền với che khuất; so sánh với FaceNet [điền kết luận từ notebook 08].
- **Hướng phát triển:**
  - Thêm ArcFace; fine-tune mạng học sâu trên dữ liệu nhóm tự thu thập.
  - Dữ liệu khó hơn (LFW, Yale).
  - LBP có trọng số theo vùng.
  - GMM; thử các liên kết khác cho phân cụm phân cấp (single, complete, average).
  - Căn chỉnh tốt hơn.

## Tài liệu tham khảo
Các bài ở mục 2, cộng tài liệu thư viện (NumPy, scikit-learn, scikit-image, Streamlit) và mô tả tập ORL (AT&T Laboratories Cambridge). Dùng một chuẩn trích dẫn thống nhất, ví dụ IEEE.

## Phụ lục
- **A. Bảng phân công công việc và tỷ lệ đóng góp** (bắt buộc). Mẫu:

  | Thành viên | MSSV | Công việc | Tỷ lệ |
  |---|---|---|---|
  | … | … | tiền xử lý, `align_face`, che khuất (notebook 01, 06) | …% |
  | … | … | LBP, PCA, LDA, `LDAStream` (02, 03) | …% |
  | … | … | phân lớp, phân cụm, app (04, 05, 07) | …% |

- **B. Khai báo sử dụng AI trợ lý lập trình** (bắt buộc theo quy định chung):
  - Công cụ đã dùng.
  - Phần được hỗ trợ: khung code, app, kiểm thử, tài liệu.
  - Phần nhóm tự cài / tự viết: ví dụ `align_face`, `src/occlusion.py`, `LDAStream`, `Agglomerative`, nhận xét trong notebook.
  - Cách nhóm kiểm tra lại: đối chiếu sklearn 32/32, chạy test.
  - Cam kết chịu trách nhiệm về mã đã nộp.
- **C. Bảng đối chiếu với scikit-learn:** kết quả `scripts/verify_sklearn.py`.
- **D. Hướng dẫn chạy:** cài môi trường, chạy notebook, chạy app (`python app/train_models.py`, rồi `python -m streamlit run app/app.py`).

---

## Gợi ý phân bổ trang (khoảng 19 trang)

| Mục | Trang |
|---|---|
| Tóm tắt + 1. Giới thiệu | 1.5 |
| 2. Khảo sát | 1.5 |
| 3. Dữ liệu | 1 |
| 4. Thiết kế hệ thống | 1.5 |
| 5. Phương pháp | 5 |
| 6. Thí nghiệm, kết quả (gồm 6.6e FaceNet) | 6.5 |
| 7. Thảo luận | 1.5 |
| 8. Kết luận | 0.5 |
| Tham khảo + phụ lục | ngoài số trang chính |

## Dàn ý slide kèm theo (khoảng 15 phút, 12–15 slide)
1. Tên đề tài, nhóm.
2. Bài toán và pipeline.
3. Dữ liệu ORL, tiền xử lý, căn chỉnh.
4. LBP (hình mã LBP, biến thể).
5. PCA / LDA (eigenfaces, fisherfaces).
6. Khảo sát số chiều.
7. Bảng 4 luồng × 2 bộ phân lớp.
8. Ma trận nhầm lẫn và lỗi điển hình.
9. Phân cụm K-Means / DBSCAN / phân cấp Ward (kèm dendrogram).
10. Số chiều cho phân cụm.
11. Che khuất.
12. Trực quan t-SNE / UMAP.
12b. LBP so với FaceNet (bảng 5).
13. **Live demo app** (webcam).
14. Kết luận, hạn chế.
15. Phân công, khai báo AI.
