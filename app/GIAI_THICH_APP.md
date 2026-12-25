# Giải thích code app demo: từng file, từng hàm, công thức

Tài liệu này giải thích toàn bộ thư mục `app/`: mỗi hàm làm gì, dùng công thức nào, gọi phần nào của `src/`.
Quy tắc chung của app:

- **App không tự cài lại thuật toán lõi.** Tiền xử lý, LBP, PCA, LDA, k-NN, SVM, K-Means, DBSCAN, phân cấp Ward (`Agglomerative`), Kernel PCA và các độ đo đều gọi từ `src/`. App chỉ giữ lại kết quả trung gian để vẽ, đo thời gian, và ghép các bước thành luồng.
- **Thư viện ngoài chỉ dùng cho việc phụ:**
  - Streamlit: giao diện.
  - Plotly: hình 3D.
  - Pillow: đọc, resize, biến đổi affine ảnh.
  - MB-LBP cascade (scikit-image) và Haar (OpenCV): **chỉ đề xuất vị trí** khuôn mặt.
  - t-SNE (sklearn) và UMAP: **chỉ để vẽ**.
- **Tách tính toán khỏi giao diện.** Mọi file trừ `app.py` đều không phụ thuộc Streamlit, nên kiểm thử được bằng `test_services.py` và `test_pipeline.py`.

Ký hiệu dùng xuyên suốt:
- Ảnh ORL đã tiền xử lý có kích thước 112×92 (cao × rộng).
- x là ảnh duỗi thành vector D = 10304 chiều, chia 255.
- N = 320 ảnh gallery, C = 40 người.

---

## 0. Luồng tổng thể

```
train_models.py ──► services.build_bank() ──► models/bank.pkl
                    facefind.load_or_train() ──► models/facefind.pkl

app.py (Streamlit)
  ├─ nạp bank, bộ tìm mặt, bộ dò mắt·mũi·miệng (cache một lần)
  ├─ ① Trích đặc trưng trực tiếp
  │     ảnh vào ─► facefind (tìm + căn mặt) ─► pipeline.trace_preprocess
  │            ─► services.extract (4 luồng) ─► pipeline.classify / query_cluster
  │            ─► analysis (thông số) ─► figures3d / animations / flow / pipeline_flow (vẽ)
  ├─ ② Mô hình vận hành (3D): PCA từng bước, PCA vs LDA, k-NN, K-Means, DBSCAN, Ward, không gian 4.2
  ├─ ③ Phân cụm gallery
  ├─ ④ Giảm chiều và đánh giá
  └─ ⑤ Phân tích mô hình
```

| File | Vai trò |
|---|---|
| `services.py` | "Bank": huấn luyện, lưu, nạp mô hình; trích đặc trưng 4 luồng (+ FaceNet nếu đã cài torch); nhận dạng; phân cụm |
| `pipeline.py` | Ghi vết từng bước (tiền xử lý, LBP, PCA, phân lớp, phân cụm); dữ liệu cho các hình 3D |
| `facefind.py` | Tìm và căn chỉnh khuôn mặt trên ảnh bất kỳ (webcam, ảnh tải lên) |
| `parts.py` | Dò mắt, mũi, miệng bằng eigenfeatures (PCA từng bộ phận) và mô hình hình học |
| `analysis.py` | Thông số phân tích: chất lượng ảnh, PCA, độ tin cậy, người quen/lạ, báo cáo phân lớp |
| `embedding.py` | Mục 4.2: PCA, Kernel PCA, t-SNE, UMAP xuống 2D/3D |
| `pipeline_flow.py`, `flow.py` | Sơ đồ pipeline có ảnh thật ở trang ① |
| `figures3d.py`, `animations.py` | Hình Plotly (dạng dict) và hoạt ảnh |
| `app.py` | Giao diện 5 trang |
| `train_models.py` | Huấn luyện một lần trước khi mở app |
| `test_services.py`, `test_pipeline.py` | Kiểm thử không cần giao diện |

---

## 1. `train_models.py`: huấn luyện một lần

`main()` làm bốn việc:
1. Gọi `services.build_bank()` và lưu kết quả ra `models/bank.pkl`.
2. In accuracy và F1 của 1-NN trên 80 ảnh giữ lại cho từng luồng.
3. Xoá `models/facefind.pkl` cũ, vì gallery mới thì bộ tìm mặt phải học lại.
4. Gọi `facefind.load_or_train()` để học bộ tìm mặt mới.

Chạy: `python app/train_models.py`.

---

## 2. `services.py`: mô hình và nhận dạng

### Lớp `Bank`
Gói mọi thứ app cần sau khi huấn luyện:
- Ảnh gallery (gốc và đã tiền xử lý) kèm nhãn.
- Ảnh giữ lại (gốc và đã tiền xử lý) kèm nhãn.
- Ba mô hình đã fit: `pca` (PCA 200 trên pixel), `fisher` (Fisherfaces, PCA 150 rồi LDA 39), `lbp_pca` (PCA 200 trên histogram LBP).
- `gallery`: đặc trưng của gallery theo từng luồng, tính sẵn.

### `build_bank(n_pca=200, n_pca_fisher=150, grid=(7,7), seed=0)`
1. `load_orl`, rồi `preprocess_dataset` cho cả 400 ảnh.
2. Chia dữ liệu bằng **fold 0 của `stratified_kfold(5, seed 0)`**: mỗi người 8 ảnh vào gallery, 2 ảnh giữ lại. Ảnh giữ lại không dùng khi huấn luyện, nên demo là nhận dạng thật trên ảnh chưa thấy.
3. Fit ba mô hình **chỉ trên gallery**:
   - PCA: z = Wᵀ(x − μ), W là các vector riêng của ma trận hiệp phương sai. Vì D > N, `src.pca` dùng mẹo Gram: phân rã G = X_c X_cᵀ (N×N), rồi lấy w = X_cᵀv / √γ.
   - Fisherfaces: z = W_LDAᵀ W_PCAᵀ (x − μ). LDA giải S_B w = λ S_W w bằng cách làm trắng S_W.
   - LBP + PCA: PCA trên histogram LBP 2891 chiều.
4. Tính sẵn đặc trưng gallery ở số chiều lớn nhất. Khi người dùng chọn k chiều, chỉ cần lấy k cột đầu. Điều này hợp lệ vì PCA và LDA xếp hướng theo trị riêng giảm dần.

### `save_bank` / `load_bank`
Lưu và nạp bằng pickle. Chỉ nạp file do chính nhóm tạo ra, vì pickle có thể chạy mã tuỳ ý khi nạp.

### `extract(bank, stream, images, k)`: trích đặc trưng các luồng
| Luồng | Công thức | Số chiều |
|---|---|---|
| LBP | h = nối các histogram uniform 59 bin của lưới 7×7 ô | 2891 (không giảm chiều, bỏ qua k) |
| PCA | z = W_kᵀ(x − μ) | k ≤ 200 |
| LDA | z = W_LDA,kᵀ W_PCAᵀ(x − μ) | k ≤ 39 = C − 1 |
| LBP + PCA | z = W_kᵀ(h − μ_h) | k ≤ 200 |
| FaceNet (tuỳ chọn) | e = f(x̃) / ‖f(x̃)‖, f = InceptionResnetV1 (VGGFace2), x̃ = (đệm vuông + resize 160×160 − 127.5)/128 | 512 (bỏ qua k) |

### Luồng FaceNet (nâng cao 4.1)
- `facenet_available()`: kiểm tra đã cài `torch` và `facenet_pytorch` bằng `importlib.util.find_spec`, không import torch. `STREAMS` chỉ có `"FaceNet"` khi đã cài, nên máy chưa cài vẫn chạy app với 4 luồng.
- `stream_images(bank, stream, split)`:
  - FaceNet trả ảnh gốc `images_raw_train` / `images_raw_test`, vì mạng học trên ảnh tự nhiên nên không cân bằng histogram;
  - các luồng khác trả `images_train` / `images_test`.
  - `holdout_scores`, `analysis.holdout_report`, `analysis.genuine_impostor` và `pipeline.calibrate_threshold` đều lấy ảnh qua hàm này.
- `_facenet_precompute`: tính embedding của 400 ảnh theo đúng thứ tự `load_orl` và lưu `models/facenet_orl_pad.npz`. Notebook 08 dùng chung file này.
- `gallery_features(bank, "FaceNet")`: nếu `bank.pkl` cũ chưa có FaceNet thì tính bổ sung một lần.
- `default_metric("FaceNet")` = cosine. FaceNet không học gì từ ORL (TH1 = TH2), nên không có rò rỉ khi dùng chung gallery.

### Các hàm nhỏ
- `max_dim`: số chiều lớn nhất chọn được (None với LBP).
- `gallery_features`: lấy k cột đầu của đặc trưng gallery.
- `default_metric(stream)`: LBP dùng khoảng cách **Chi-square** χ²(a, b) = Σⱼ (aⱼ − bⱼ)² / (aⱼ + bⱼ + ε), hợp với histogram. Các luồng khác dùng **Euclid bình phương** ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b.
- `prepare_query`: gọi `src.preprocess.preprocess_image`.

### `identify(...)`
Nhận dạng một ảnh đã tiền xử lý:
- k-NN: `KNN(k, metric).predict`, tức bỏ phiếu đa số trong k ảnh gần nhất.
- SVM: `LinearSVM` one-vs-rest.

Hàm luôn trả kèm 5 ảnh gần nhất để hiển thị, kể cả khi dùng SVM.

### `fitted_svm(G, y)`: cache SVM
`src.classifiers.LinearSVM` huấn luyện bằng gradient descent trên hinge loss:
- L(w, b) = λ/2 ‖w‖² + 1/N Σᵢ max(0, 1 − tᵢ(w·xᵢ + b)), với tᵢ ∈ {−1, +1}, một bộ cho mỗi người.
- Dự đoán: argmax_c (w_c·x + b_c).

Streamlit chạy lại script mỗi lần kéo thanh trượt, nên mô hình được lưu theo **mã băm md5 của (G, y)**. Chỉ khi dữ liệu thật sự đổi mới huấn luyện lại. Cache giữ tối đa 8 mô hình.

### Đánh giá nhanh
- `holdout_scores`: accuracy và F1 macro của k-NN trên 80 ảnh giữ lại.
- `accuracy_vs_dim`: accuracy theo số chiều. Đây là **một lần chia** để app phản hồi nhanh; báo cáo phải dùng CV 5 fold.
- `reconstruct(bank, x, k)`: tái tạo x̂ = μ + Σᵢ₌₁ᵏ zᵢ wᵢ, cắt về [0, 1].

### Phân cụm
- `cluster_metric`: cosine d = 1 − a·b / (‖a‖‖b‖) cho PCA/LDA (tốt hơn Euclid trên ORL); Euclid cho LBP.
- `kdistance_curve`: khoảng cách từ mỗi điểm tới láng giềng thứ min_samples (tính cả chính nó), sắp tăng dần. Đây là đồ thị để chọn eps ở "khuỷu tay".
- `cluster(...)`:
  - K-Means: `KMeans(K, n_init=5)`, tối thiểu J = Σ‖x − μ_c(x)‖².
  - DBSCAN: eps mặc định = trung vị của k-distance.
  - Phân cấp Ward (`sv.WARD`): `Agglomerative(K)` của nhóm, luôn Euclid. Mỗi bước gộp hai cụm có
    Δ(A, B) = n_A n_B / (n_A + n_B) · ‖μ_A − μ_B‖² nhỏ nhất; khoảng cách cập nhật theo Lance–Williams.
    Trả thêm `merges` (N − 1 hàng: cụm a, cụm b, khoảng cách gộp, kích thước) để vẽ dendrogram.
  - Trả về nhãn, điểm (`metrics.clustering_scores`) và 2 trục PCA đầu để vẽ.

---

## 3. `pipeline.py`: ghi vết từng bước

### B1. Phát hiện khuôn mặt (bản đơn giản, dự phòng)
- `_load_cascade`, `detector_available`: nạp Haar cascade của OpenCV nếu máy có file XML.
- `detect_face`: lấy khuôn mặt lớn nhất của `detectMultiScale`. Không thấy mặt thì dùng `default_box`.
- `fit_box_to_aspect(box, scale=1.25)`: nới khung Haar thành khung kiểu ORL:
  - Tâm dời xuống 0.05h để lấy cằm.
  - Cao h' = 1.25h, rộng w' = h' · 92/112.
  - Kẹp khung trong ảnh.
- `default_box`: khung giữa ảnh, cao 90% ảnh, tỉ lệ 92:112.
- `crop`: cắt ảnh theo khung.

### B2. Tiền xử lý: `trace_preprocess(face)`
Đúng thứ tự của `src.preprocess.preprocess_image`, có giữ ảnh từng bước:
1. **Xám:** Y = 0.299R + 0.587G + 0.114B.
2. **Resize** về 92×112, song tuyến tính.
3. **Cân bằng histogram:** s_k = round((cdf(k) − cdf_min) / (HW − cdf_min) · 255), làm CDF gần tuyến tính.

Hàm trả thêm histogram và CDF trước và sau cân bằng để vẽ.

### B3. LBP
- `lbp_pixel(img, r, c)`: giải thích mã LBP tại một pixel.
  - LBP = Σₚ₌₀⁷ s(gₚ − g_c) 2ᵖ, với s(z) = 1 nếu z ≥ 0.
  - Số lần chuyển bit U = số lần đổi 0↔1 trên vòng tròn 8 bit. U ≤ 2 là mẫu uniform (nhãn 0..57); còn lại chung nhãn 58.
  - Hàm có `assert` để kiểm tra mã tự dựng lại khớp với `src.lbp.lbp_basic`.
- `trace_lbp(img, grid)`: trả ảnh mã basic, ảnh mã uniform, histogram từng ô (49×59) và vector nối (2891).

### B4–B5. PCA và không gian 3D
- `trace_pca(bank, img, ks)`:
  - Mặt trung bình μ, ảnh đã trừ trung bình x − μ.
  - Hệ số z = Wᵀ(x − μ).
  - Ảnh tái tạo với k = 1, 5, …, 200 và sai số MSE_k = mean((x̂_k − x)²).
- `embed3d(bank, stream, img)`: lấy 3 toạ độ đầu của gallery và của ảnh truy vấn trong không gian của luồng. LBP không giảm chiều nên được vẽ trong không gian LBP + PCA.

### B6. Phân lớp
- `gallery_with_enrolled`: gallery ORL cộng các mặt người dùng "đăng ký". Mô hình **không học lại**; ảnh mới chỉ được chiếu vào không gian sẵn có, giống thêm người vào cơ sở dữ liệu.
- `stream_input(pre, stream)`: FaceNet nhận `pre["resized"]` (đã resize, chưa cân bằng); các luồng khác nhận `pre["equalized"]`.
- `enrolled_names`, `enrolled_images(enrolled, stream)`: app lưu mỗi khuôn mặt đăng ký là (tên, ảnh đã cân bằng, ảnh chưa cân bằng). FaceNet dùng ảnh thứ ba, các luồng khác dùng ảnh thứ hai.
- `embed3d(bank, "FaceNet", img)`: PCA 3 chiều (`src.pca`) của 320 embedding gallery, chỉ để vẽ. Phân lớp vẫn dùng đủ 512 chiều.
- `classify(...)`:
  - k-NN: dự đoán và "phiếu bầu" của k láng giềng.
  - SVM: dự đoán và 5 điểm w·x + b cao nhất.
  - **Người lạ** nếu d₁ (khoảng cách tới ảnh gần nhất) > ngưỡng.
- `calibrate_threshold(bank, stream, k)`: chọn ngưỡng người lạ từ dữ liệu.
  - Người quen: d₁ của 80 ảnh giữ lại tới gallery đủ 40 người.
  - Người lạ (mô phỏng): với mỗi người p, bỏ hết ảnh của p khỏi gallery rồi đo d₁ của ảnh giữ lại của p.
  - Ngưỡng t* = argmax_t [P(quen ≤ t) + P(lạ > t)] / 2, tức cực đại balanced accuracy.

### B7. Phân cụm một ảnh mới: `query_cluster`
- K-Means: cụm có tâm gần nhất (`KMeans.predict`).
- Ward: không có `predict`, nên xếp ảnh mới vào cụm mà thêm vào làm tổng bình phương trong cụm tăng ít nhất:
  Δ_c = n_c / (n_c + 1) · ‖q − μ_c‖² (cùng tiêu chí Ward, với cụm thứ hai là một điểm).
- DBSCAN: đếm số ảnh gallery trong bán kính eps của điểm mới.
  - ≥ min_samples (tính cả nó): điểm **lõi**.
  - Nằm trong eps của một điểm lõi: điểm **biên** của cụm đó.
  - Còn lại: **nhiễu**.

### Dữ liệu cho trang ②
- `pca_toy`: PCA thật nhưng chỉ 3 chiều để nhìn được.
  - 3 chiều là cường độ của 3 pixel: (hàng 40, cột 30) mắt trái, (40, 62) mắt phải, (85, 46) miệng, trên ảnh của 6 người.
  - Trả về điểm gốc, điểm đã trừ trung bình, 3 trục chính, độ lệch chuẩn √λ.
  - Kèm hình chiếu xuống mặt phẳng PC1–PC2 (Z[:, :2]·W[:2]) và đường PC1.
- `pca_vs_lda`: 3 trục đầu của PCA và LDA cho 8 người, kèm tỉ số tán xạ.
  - Tỉ số = Σ_c n_c‖μ_c − μ‖² / Σ_c Σ_{i∈c}‖zᵢ − μ_c‖².
- `knn_3d`: k-NN chạy thẳng trên 3 trục PCA. Bán kính quả cầu = √(khoảng cách bình phương tới láng giềng thứ k).
- `kmeans_history`: trạng thái thật của K-Means sau từng vòng.
  - Chạy `KMeans(max_iter=t)` với cùng seed, nên cùng khởi tạo k-means++.
  - Bước 0 là tâm khởi tạo.
  - Dừng khi nhãn không đổi.
- `dbscan_3d`: DBSCAN của src trên toạ độ 3D, phân loại mỗi điểm là lõi, biên hoặc nhiễu.
- `ward_3d(X, K)`: Ward của src trên toạ độ 3D; `merge_steps(merges, n)` dựng lại nhãn sau từng lần gộp
  (nút mới của bước s có số hiệu n + s, như ma trận linkage của scipy).

---

## 4. `facefind.py`: tìm và căn chỉnh khuôn mặt trên ảnh bất kỳ

Ảnh ORL đã cắt sẵn, nhưng ảnh webcam thì mặt có thể nhỏ, lệch khung hoặc nghiêng. File này đưa ảnh bất kỳ về khung 92×112 giống ORL qua bốn bước:

```
ứng viên (MB-LBP / Haar / eigenface) ─► chấm điểm, chọn ứng viên tốt nhất ─► căn chỉnh (DFFS hoặc hai mắt) ─► cắt
```

### Lớp `Affine`: phép đồng dạng ảnh gốc → khung mặt
- p_mặt = A · p_gốc + b.
- `to_face(p)` = pAᵀ + b; `to_orig(p)` = (p − b) A⁻ᵀ.
- `angle` = atan2(A₁₀, A₀₀) (độ); `scale` = √|det A|.
- `from_box(x, y, w, h)`: A = diag(92/w, 112/h), b = −A·(x, y).

### `warp(img, affine, scale=2)`
Cắt vùng mặt ra ảnh 224×184 (OUT_SCALE = 2 để đỡ mất chi tiết; tiền xử lý sau đó thu về 92×112).
- PIL cần ánh xạ **ngược** từ ảnh ra về ảnh gốc: p_gốc = A⁻¹(p_ra / scale − b).
- Nội suy song tuyến tính; ngoài ảnh tô đen.

### Bộ tìm mặt `FaceFinder`, hàm `train(bank)`
1. **Eigenface nhỏ 23×28:**
   - PCA 20 thành phần trên 320 ảnh gallery cộng 320 ảnh lật ngang.
   - Mỗi cửa sổ được chuẩn hoá (trừ trung bình, chia độ dài) để bất biến độ sáng và tương phản.
2. **Điểm "giống mặt"** của một cửa sổ (`_small_score`, thấp = giống mặt):
   - DFFS = ‖x − μ‖² − ‖z‖²: phần dư ngoài không gian mặt.
   - DIFS = Σᵢ zᵢ² / λᵢ: khoảng cách Mahalanobis bên trong không gian mặt.
   - Điểm = DFFS / ρ + DIFS, với ρ = (phần dư trung bình) / (D − k).
   - ρ đưa hai đại lượng về cùng thang (Moghaddam & Pentland).
3. **`dffs_ref`:** DFFS của 80 ảnh ORL thật với PCA 50 của bank. Dùng để chuẩn hoá điểm về sau.
4. **`_train_lda`: LDA hai lớp "mặt / không phải mặt"** (`src.lda.LDA`, 1 hướng Fisher, reg 1e-3):
   - Đặc trưng: LBP uniform lưới 4×4 (16 × 59 = 944 chiều).
   - Mẫu dương (960): 320 ảnh gallery, cộng mỗi ảnh 2 bản lệch nhẹ (xoay ±10°, co giãn 0.92–1.08, dời ±6/±7 px, hàm `_jitter`).
   - Mẫu âm: 1300 cửa sổ ngẫu nhiên trên ảnh nền của scikit-image; 320 khung lệch hẳn khỏi mặt (chỉ chứa một phần mặt); các ảnh không phải mặt của LFW.
   - Điểm chuẩn hoá: `lda_score` = (z − mid) / spread.
     - mid = trung bình của hai trung vị (mặt, không mặt).
     - spread = trung vị mặt − trung vị không mặt.
     - > 0 nghiêng về mặt; khoảng +0.5 là mặt điển hình; khoảng −0.5 là không mặt điển hình.
- `load_or_train`: nạp `models/facefind.pkl` nếu khoá (phiên bản, số ảnh gallery, độ sáng trung bình gallery) khớp; nếu không thì học lại và lưu.

### Bước 1: tìm ứng viên
- `lbp_candidates(gray)`: MB-LBP cascade của scikit-image.
  - Chạy không gộp khung, rồi tự gom các khung chồng nhau (IoU > 0.3).
  - Đếm số lần bắt: mặt thật bị bắt nhiều lần, nền chỉ lẻ tẻ. Giữ nhóm có ≥ 2 lần bắt.
  - Khung cascade chỉ ôm mặt, nên được nới theo quy tắc học từ 320 ảnh ORL (`LBP_TO_ORL`): x' = x − 0.022w, y' = y − 0.235w, rộng 1.07w, cao 1.302w.
- `scan(finder, gray)`: dự phòng khi không có scikit-image hoặc cascade không thấy mặt.
  - Quét **kim tự tháp ảnh**: chiều cao mặt từ 40 px, mỗi tầng ×1.15.
  - Trượt cửa sổ 23×28 (`sliding_window_view`), chấm `_small_score`.
  - Bỏ vùng phẳng (độ lệch chuẩn < 6).
  - **Non-maximum suppression:** giữ các khung tốt nhất có IoU < 0.3 với nhau.
- `iou(a, b)` = diện tích giao / diện tích hợp.
- Haar cascade (OpenCV, nếu có) bổ sung thêm ứng viên.
- Ảnh lớn được thu nhỏ để cạnh dài ≤ 720 px khi quét; toạ độ vẫn trả về theo ảnh gốc.

### Bước 2: chấm điểm, chọn ứng viên: `evaluate(...)`
Cắt ứng viên, tiền xử lý về 92×112, rồi tính tổng (thấp = tốt):

  **điểm = −8 · LDA + 0 · z_DFFS + 0.5 · điểm bộ phận + 0.5 · hình học**

- z_DFFS = (DFFS − trung vị ref) / IQR(ref), với DFFS = ‖x − x̂₅₀‖ theo PCA của bank.
- Điểm bộ phận: trung bình điểm eigen-part đã chuẩn hoá của 4 bộ phận (`parts.py`).
- Hình học: Mahalanobis² của cấu hình 4 bộ phận, chia 8.
- Ứng viên của LBP cascade được thưởng thêm −2 · log(số lần bắt).
- Người dùng có thể chọn ứng viên khác ở giao diện (tham số `pick`).

### Bước 3a: căn chỉnh bằng không gian mặt: `refine(...)`
- Dò theo từng toạ độ (coordinate descent). Mỗi vòng thử 8 bước: dời trái/phải/lên/xuống, phóng/thu, xoay ±.
- Bước nào làm điểm giảm thì nhận; không bước nào giảm thì thu nhỏ bước.
- Ba mức bước: (6% khung, ×1.06, 6°) → (3%, ×1.03, 3°) → (1.5%, ×1.015, 1.5°), mỗi mức tối đa 4 vòng.
- Điểm dùng ở bước này chỉ là z_DFFS (`REFINE_W = (0, 1, 0, 0)`): phép đồng dạng làm ảnh cắt **giống không gian mặt nhất**.
- `compose(J, aff)` ghép phép biến đổi thêm J sau aff: A' = J_A A, b' = J_A b + J_b.

### Bước 3b: căn chỉnh theo hai mắt: `align_by_eyes(...)`
Dùng hàm `align_face` của nhóm (`src/preprocess.py`):
1. Dò hai mắt trên mặt đã căn (`parts.detect`), đổi toạ độ về ảnh gốc bằng `affine.to_orig`.
2. Nếu khoảng cách hai mắt ngoài [18, 48] px hoặc nghiêng quá 35° thì bỏ, giữ kết quả DFFS.
3. Chọn đích:
   - Mặc định: giữ độ cao và khoảng cách mắt như kết quả DFFS, chỉ sửa góc nghiêng.
   - Bật "ép 31.5 px": mắt cách nhau 31.5 px ở độ cao 49.5 px (trung bình ORL).
4. `desired_left_eye_for(eye_y, eye_dist)` đổi sang tham số tương đối của `align_face`: x_l = (1 − eye_dist/92)/2, y_l = eye_y/112.
5. `eye_affine(L, R, desired)`: phép **xuôi** khớp với `align_face`, để vẽ khung lên ảnh gốc.
   - θ = atan2(R_y − L_y, R_x − L_x).
   - scale = (1 − 2x_l) · 92 / ‖R − L‖.
   - A = scale · R(−θ), b = t − A·(L + R)/2, với t = (46, y_l · 112).
   - `align_face` của nhóm dùng ánh xạ ngược: p_gốc = c + R(θ)(p_ra − t)/scale.

### `find(...)` và `manual(img, box)`
- `find`: chạy cả bốn bước, trả về `FaceResult`. Kết quả gồm ảnh mặt, phép biến đổi, khung (có thể nghiêng), các ứng viên kèm ảnh nhỏ, và thông số `info` (thời gian quét, góc xoay, co giãn, độ phóng, số ứng viên...).
- `manual(img, box)`: khung người dùng chỉnh tay, không căn chỉnh.

---

## 5. `parts.py`: mắt, mũi, miệng bằng eigenfeatures

Ý tưởng: "View-based and modular eigenspaces" (Pentland, Moghaddam & Starner, 1994).

- `PARTS`: tâm, kích thước cửa sổ và bán kính tìm của từng bộ phận trên khung 92×112, lấy từ mặt trung bình.
  - Mắt phải được **lật ngang** để dùng chung mô hình với mắt trái.
  - Cửa sổ mắt cao 22 px để chứa cả lông mày, nhờ vậy không nhầm lông mày thành mắt.
- `normalize_patches`: mỗi vùng trừ trung bình rồi chia độ dài, để bất biến độ sáng và tương phản.
- `_windows`: mọi cửa sổ có tâm trong vùng tìm kiếm.
- `_fit_model`: PCA 8 thành phần cho mỗi loại bộ phận ("eigen-eye", "eigen-nose", "eigen-mouth"), kèm ρ.
- `_score`: điểm = DFFS / ρ + DIFS, với DFFS = ‖x − x̂‖² và DIFS = Σ zᵢ²/λᵢ.
- `locate`: vị trí có điểm + 0.02 · (khoảng cách tới vị trí trung bình)² nhỏ nhất.
  - Độ tin cậy = tỉ lệ vùng huấn luyện có điểm tệ hơn vùng này.
- `train(bank)`: ORL không có nhãn vị trí, nên **tự căn chỉnh**.
  - Bắt đầu từ vị trí trung bình, học PCA, dò lại trong bán kính 3 px trên từng ảnh, học lại (3 vòng).
  - Sau mỗi vòng, kéo vị trí trung bình về như ban đầu để mô hình không trôi dần lên lông mày.
- `shape_model`: mô hình hình học (constellation).
  - Vector 8 số là toạ độ (x, y) của 4 bộ phận.
  - Lưu trung bình μ và Σ⁻¹, với Σ = hiệp phương sai + 1·I để ổn định khi nghịch đảo.
- `detect(img, pb)`:
  1. Mỗi bộ phận lấy 12 ứng viên tốt nhất (`_candidates`, cách nhau ≥ 3 px).
  2. Xét đủ 12⁴ = 20736 tổ hợp. Chi phí = Σ điểm đã chuẩn hoá + α · (v − μ)ᵀ Σ⁻¹ (v − μ).
     - Điểm chuẩn hoá (`_norm_score`) = (điểm − trung vị huấn luyện) / IQR.
     - Nhờ số hạng Mahalanobis, hai mắt phải ngang nhau, mũi ở giữa, miệng ở dưới.
  3. `refine_eye_y`: tinh chỉnh độ cao mắt bằng **chiếu tích phân** (integral projection).
     - Lấy độ sáng trung bình từng hàng trong dải rộng 15 px.
     - Lông mày và mắt đều là dải tối, mắt nằm dưới, nên chọn cực tiểu đủ sâu (≥ 6 mức xám) thấp nhất.
- `geometry`: khoảng cách hai mắt, góc nghiêng = atan2(Δy, Δx), tỉ lệ (mắt–miệng)/(hai mắt), độ lệch mũi và miệng so với trục giữa.
- `region_hist`, `feature_box`: histogram LBP uniform 59 bin của từng bộ phận. Vùng mắt 24×22 dời lên 4 px để lấy cả lông mày: nhận đúng 75% so với 49% khi chỉ lấy mắt.
- `part_features`: với mỗi bộ phận gồm histogram, kết quả k-NN χ² chỉ bằng vùng đó, hệ số eigen-part và ảnh tái tạo.
- `holdout_part_accuracy`: accuracy trên 80 ảnh giữ lại khi chỉ dùng một bộ phận, và khi nối cả 4.
- `eigenparts`, `to_original`, `haar_eyes` (Haar mắt của OpenCV để so sánh, nếu có), `gallery_ratio`: các hàm phụ để hiển thị.

---

## 6. `analysis.py`: thông số phân tích

| Hàm | Công thức / nội dung |
|---|---|
| `image_stats` | trung bình; độ lệch chuẩn (tương phản RMS); dải động max − min; entropy H = −Σ pₖ log₂ pₖ (tối đa 8 bit); số mức xám dùng |
| `lbp_stats` | tỉ lệ mẫu uniform = 1 − p₅₈; entropy histogram; tỉ lệ chiều khác 0; 5 mẫu phổ biến nhất |
| `pca_stats` | phương sai giữ lại Σᵢ₌₁ᵏ λᵢ / Σλ; MSE; PSNR = 10 log₁₀(1/MSE); DFFS = ‖x − x̂_k‖; năng lượng 3 trục đầu Σᵢ₌₁³ zᵢ² / Σ zᵢ² |
| `gallery_dffs` | DFFS của 80 ảnh ORL thật, để so với khuôn mặt đang xét |
| `timed_steps` | thời gian (ms) từng bước, trung vị của 3 lần đo; luồng FaceNet có thêm "FaceNet (mạng)", đo khi không dùng bộ đệm |
| `confidence` | d₁ = khoảng cách tới ảnh gần nhất; d₂ = tới ảnh gần nhất của **người khác**; độ tin cậy = 1 − d₁/d₂ |
| `holdout_report` | accuracy, P/R/F1 macro, ma trận nhầm lẫn, P/R/F1 từng người (Pᵢ = TPᵢ/cột i, Rᵢ = TPᵢ/hàng i, F1 = 2PR/(P+R)), các cặp hay nhầm, ms/ảnh |
| `genuine_impostor` | xem bên dưới |
| `compare_streams` | bảng các luồng (4 luồng, + FaceNet): số chiều, accuracy, P/R/F1, ms/ảnh, d′, EER, khả năng phát hiện người lạ |
| `accuracy_surface` | accuracy theo (số chiều, k của k-NN), để vẽ bề mặt 3D |
| `kmeans_vs_k` | silhouette, RI, ARI, purity của K-Means theo số cụm K |

**`genuine_impostor`:**
- Khoảng cách giữa 80 ảnh giữ lại và 320 ảnh gallery, chia hai nhóm:
  - Cùng người (genuine): 640 cặp.
  - Khác người (impostor): 24960 cặp.
- Không dùng cặp gallery–gallery, vì mô hình đã học trên chính các ảnh đó.
- Công thức:
  - d′ = |μ_imp − μ_gen| / √((σ²_gen + σ²_imp)/2).
  - FAR(t) = P(impostor ≤ t) (nhận nhầm); FRR(t) = P(genuine > t) (từ chối nhầm).
  - EER là giá trị tại đó FAR = FRR.

**Các độ đo phân cụm** (gọi từ `src.metrics`):
- Silhouette s(i) = (b − a)/max(a, b). a là khoảng cách trung bình tới điểm cùng cụm; b là khoảng cách trung bình nhỏ nhất tới một cụm khác.
- Rand Index = (số cặp hai phân hoạch đồng ý) / (tổng số cặp).
- ARI = (RI − E[RI]) / (max − E[RI]): bằng 0 khi ngẫu nhiên, bằng 1 khi trùng khớp.
- Purity = 1/N Σₖ maxⱼ |cụm k ∩ lớp j|.

---

## 7. `embedding.py`: không gian đặc trưng (mục 4.2)

- `features(bank, n_show)`: chọn n_show người để **vẽ**. PCA, LBP + PCA và Fisherfaces **học trên các người còn lại**, nên LDA không thấy nhãn của các điểm trên hình.
- `embed(F, method, dims, param)`: chiếu xuống 2D/3D, rồi trừ trung bình.
  - PCA: tuyến tính.
  - Kernel PCA (`src.kernel_pca`): kernel K = exp(−γ‖x − y‖²), γ = (hệ số) / trung vị‖xᵢ − xⱼ‖²; canh giữa K̃ = K − 1K − K1 + 1K1; toạ độ z = √λ · v.
  - t-SNE: perplexity ≤ (N − 1)/3.
  - UMAP: `n_neighbors`, `min_dist = 0.1`.
- `nn_accuracy`: 1-NN bỏ-một-ra trong không gian chiếu.
- `trust`: trustworthiness (sklearn), tức láng giềng trên hình có đúng là láng giềng ở không gian gốc không.
- `separation`: tr S_B / tr S_W trên hình.
- `compare`: chạy đủ 3 đặc trưng × 4 phương pháp.

Chi tiết công thức Kernel PCA, t-SNE, UMAP và các chỉ số: xem phần giải thích riêng về mục 4.2.

---

## 8. Sơ đồ pipeline: `flow.py`, `pipeline_flow.py`

### `flow.py`
- `to_png64`: ảnh numpy → chuỗi PNG base64 để nhúng vào HTML.
- `colorize(codes, vmax=58)`: ảnh mã LBP → màu viridis theo codes / 58.
- `barcode(vec)`: vector đặc trưng thành "mã vạch".
  - Chuẩn hoá t = (v − p₂) / (p₉₈ − p₂), cắt về [0, 1]; p₂, p₉₈ là phân vị 2% và 98%.
  - Mỗi cột một chiều (lấy mẫu đều 92 cột), màu theo t.
- `draw_boxes`: vẽ khung màu lên ảnh.
- `flow_html(stages)`: dãy ô (ảnh + tiêu đề + thời gian) nối bằng mũi tên, hiện dần theo `delay`. Ô `skip` có viền nét đứt.
- `section_html`: một hàng có tiêu đề.

### `pipeline_flow.py`
- `overview_html`: sơ đồ tổng quan 3 nguồn → tìm mặt → căn chỉnh → tiền xử lý → 4 luồng → 2 bộ phân lớp. Ô viền đỏ là đường đi của ảnh đang xem.
- `source_stages`: các bước khác nhau theo nguồn.
  - Webcam / tải lên: ứng viên → chọn mặt → căn chỉnh → cắt.
  - Chỉnh tay: khung → cắt.
  - ORL: bỏ qua dò mặt.
- `preprocess_stages`: xám → 92×112 → cân bằng histogram, đo thời gian từng bước.
- `stream_stages`: các bước chi tiết của từng luồng.
  - LBP: mã uniform → lưới 7×7 → histogram 49×59 → vector 2891.
  - PCA: x → x − μ → eigenface → z → x̂ kèm MSE.
  - LDA: x → PCA 150 → fisherface → z.
  - LBP + PCA: histogram → h − μ → z.
  - FaceNet (`_facenet_stages`): ảnh chưa cân bằng → đệm vuông 160×160 → (x − 127.5)/128 → InceptionResnetV1 → embedding 512 chiều L2.
  - Vector trả về trùng với `services.extract` (có test kiểm tra).
- `classify_stages`: 5 ảnh gần nhất cộng kết quả (đúng / sai / người lạ).
- `mosaic`, `strip`: ghép eigenface hoặc ảnh láng giềng thành một ảnh.

---

## 9. `figures3d.py`, `animations.py`: vẽ

### `figures3d.py`
Mọi hình là **dict Plotly** (không import plotly), nên kiểm thử được bằng Python thường. Các hàm chính:

| Nhóm | Hàm |
|---|---|
| Tiền xử lý | `intensity_surfaces` (mỗi pixel là một độ cao), `histogram_cdf` |
| LBP | `lbp_neighborhood` (lân cận 3×3 dạng cột 3D), `lbp_histogram_surface`, `lbp_cell_bars` |
| PCA / LDA | `eigen_surface`, `coeff_bars`, `space_3d` (gallery, ảnh truy vấn, láng giềng, mặt đã đăng ký), `scree` (phương sai từng thành phần và đường tích luỹ, mốc 90% và 95%) |
| Phân lớp | `distance_bars`, `threshold_hist`, `gauge`, `timing_bars` |
| Trang ② | `pca_toy` (4 bước: gốc → trừ trung bình → trục chính dài 2.5√λ → chiếu), `pca_vs_lda`, `knn_sphere`, `kmeans_animation`, `dbscan_3d` (quả cầu eps), `ward_3d`, `dendrogram` (cây từ `merges_`, đường cắt `cut_height` ở giữa lần gộp thứ N − K và lần kế tiếp), `clusters_3d` |
| Trang ⑤ | `confusion_heatmap`, `per_class_bars`, `radar`, `metric_bars`, `genuine_impostor_hist`, `far_frr`, `det_curve` (đường ROC: 1 − FRR theo FAR, kèm AUC), `accuracy_surface_3d`, `metrics_vs_k` (K-Means hoặc Ward) |
| Bộ phận | `part_score_surface`, `part_hists`, `part_accuracy_bars`, `part_geometry_3d` |
| 4.2 | `embedding_fig`, `embedding_bars` |

Hàm phụ: `_sphere` (lưới mặt cầu: x = c_x + r cos u sin v, y = c_y + r sin u sin v, z = c_z + r cos v), `_bars` (cột 3D), `_people_traces` (mỗi người một màu).

### `animations.py`
Hoạt ảnh nội suy giữa các trạng thái **thật** do `src` tính ra, không bịa trạng thái giữa thuật toán.
- **Nội suy:**
  - `ease(t)` = t²(3 − 2t) (smoothstep: chậm ở đầu và cuối).
  - `lerp(a, b, t)` = a + (b − a)·t.
  - `tweens(n)`: n giá trị t đã làm mềm.
- **Các hoạt ảnh:**
  - `pca_steps`: điểm trượt về gốc, trục chính mọc dần, điểm rơi xuống mặt phẳng.
  - `pca_to_lda`: chuyển từ toạ độ PCA sang LDA.
  - `knn_grow`: quả cầu lớn dần tới láng giềng thứ k.
  - `kmeans_smooth`: tâm trượt giữa các vòng.
  - `ward_merge`: mỗi khung là một lần gộp thật của `Agglomerative`; hai cụm sáng đỏ, nối tâm, rồi chung màu.
  - `dbscan_order`, `dbscan_expand`: lan cụm theo thứ tự duyệt BFS từ điểm lõi.
  - `equalize_morph`: địa hình ảnh trước → sau cân bằng.
  - `lbp_scan`, `lbp_hist_build`: quét mã LBP, dựng vector từng ô.
  - `pca_reconstruct`: tái tạo tăng dần theo k.
  - `face_journey`: khuôn mặt bay vào không gian đặc trưng.
  - `embedding_morph`: PCA → t-SNE/UMAP, có căn Procrustes.
- **Procrustes** (`procrustes_align`): tìm R trực giao cực tiểu ‖A − BR‖_F. Phân tích SVD BᵀA = UΣVᵀ, khi đó R = UVᵀ.
- **`add_orbit`:** nút 🔄 Xoay 360°. Camera chạy quanh trục z: eye = (r cos(θ₀ + 2πi/n), r sin(θ₀ + 2πi/n), z), n = 90 khung.
- **`_finish`:** gắn khung hình, nút ▶ Phát và thanh trượt. Mỗi khung khoảng 55 ms (khoảng 18 khung/giây).

---

## 10. `app.py`: giao diện

### Nạp và cache
- `@st.cache_resource` (nạp một lần cho cả phiên):
  - `get_bank` (chưa có `bank.pkl` thì huấn luyện tại chỗ).
  - `get_parts` (học eigen-part).
  - `get_finder` (bộ tìm mặt).
- `@st.cache_data` (lưu theo tham số):
  - `cached_find`: tìm mặt theo ảnh, chế độ căn chỉnh và ứng viên chọn.
  - `cached_threshold`, `cached_cluster`, `cached_kdistance`, `cached_kmeans_history`, `cached_compare`, `cached_report`, `cached_gi`, `cached_surface`, `cached_kmeans_vs_k`, `cached_dffs`, `cached_accuracy_curve`, `cached_em_*`.

### Hàm giao diện dùng chung
- `plot`: vẽ dict Plotly; thêm nút xoay 360° cho hình 3D; giữ góc nhìn khi kéo thanh trượt (`uirevision`).
- `not_done`: cảnh báo khi một phần `src/` còn ném `NotImplementedError`.
- `explain`: hộp giải thích công thức.
- `draw_box`, `draw_face_polys`: vẽ khung, kể cả khung nghiêng.
- `enlarge`: phóng ảnh bằng `np.repeat`.
- `sidebar_settings`: chọn luồng, số chiều k, bộ phân lớp, k của k-NN.

### `get_input_face(bank)`: đọc ảnh vào
Ba nguồn:
- **Webcam:** `st.camera_input`.
- **Tải ảnh lên:** xoay theo EXIF.
- **Ảnh ORL giữ lại:** dùng thẳng, biết nhãn thật.

Với webcam và ảnh tải lên:
- Bật "Tự động" thì gọi `cached_find` với một trong ba chế độ căn chỉnh: DFFS, hai mắt, không căn.
- App hiện danh sách ứng viên để người dùng chọn lại nếu app chọn nhầm.
- Tắt "Tự động" thì người dùng chỉnh khung bằng ba thanh trượt (lề trái, lề trên, chiều cao); khung luôn giữ tỉ lệ 92:112.

### Trang ① `page_live`: trích đặc trưng trực tiếp
1. **Đầu trang:**
   - Ảnh vào có khung, khuôn mặt đã cắt, ảnh sau tiền xử lý.
   - Kết quả nhận dạng, kèm nút đăng ký khuôn mặt mới.
   - Sáu chỉ số: độ tin cậy 1 − d₁/d₂, d₁ so với ngưỡng, ứng viên thứ hai, ngưỡng người lạ, thời gian xử lý, số chiều (nén bao nhiêu lần so với 10304 pixel).
2. **Sơ đồ pipeline** (mục 8).
3. **Các tab:**
   - **B1 Phát hiện** (`page_detect`): khung mặt trên ảnh gốc (đỏ: mặt được chọn, xanh: ứng viên khác), ảnh trước/sau căn chỉnh; thông số số ứng viên, cỡ mặt, góc đã sửa, điểm LDA là mặt, thời gian.
   - **B2 Tiền xử lý:** ba ảnh, địa hình 3D, histogram/CDF; thông số entropy, σ, dải động trước và sau.
   - **👁 Mắt·mũi·miệng** (`page_parts`): vị trí, bản đồ điểm DFFS + DIFS, eigen-part, hình học, nhận dạng theo từng bộ phận.
   - **B3 LBP:** chọn một pixel để xem lân cận 3×3 → bit → mã; ảnh mã; histogram từng ô; thông số uniform/entropy.
   - **B4 PCA:** hệ số z, phương sai giữ lại, MSE, PSNR, DFFS so với ảnh ORL thật, tái tạo tăng dần, eigenface 3D, "hành trình" vào không gian PC.
   - **B5 LDA:** không gian LD, fisherface; tỉ số Fisher của hướng LD1 (trị riêng λ₁); tỉ lệ phân biệt ở 3 trục đầu; scree.
   - **B6 Phân lớp:** không gian 3D với láng giềng, cột khoảng cách, đồng hồ độ tin cậy, thời gian từng bước, phiếu bầu hoặc điểm SVM, histogram người quen/lạ với ngưỡng.
   - **B7 Phân cụm:** cụm của khuôn mặt mới (K-Means: tâm gần nhất; Ward: cụm tăng Δ ít nhất; DBSCAN: lõi / biên / nhiễu), ảnh cùng cụm.

### Trang ② `page_models`: mô hình vận hành 3D
Bảy tab:
- PCA từng bước (`pca_toy` 3 pixel).
- PCA vs LDA (cùng 8 người, tỉ số tán xạ).
- k-NN (quả cầu láng giềng).
- K-Means (hoạt ảnh gán, dời tâm; J giảm dần).
- DBSCAN (lõi / biên / nhiễu, quả cầu eps, lan cụm).
- Phân cấp Ward (hoạt ảnh gộp từng cặp cụm, ARI so với người thật, dendrogram).
- Không gian đặc trưng 4.2 (`page_embedding`).

### Trang ③ `page_cluster`: phân cụm toàn gallery
- Chọn luồng, K-Means (K), DBSCAN (min_samples, eps = phân vị p% của k-distance) hoặc phân cấp Ward (K, kèm dendrogram cắt ở K cụm), và số chiều.
- Hiện số cụm, silhouette, RI, ARI, purity; hình 3D; ảnh trong từng cụm.
- App cảnh báo: phân cụm trên LDA lạc quan quá mức, vì LDA học từ nhãn của chính các ảnh này.

### Trang ④ `page_reduce`: giảm chiều
- Lưới eigenfaces / fisherfaces kèm bề mặt 3D.
- Tái tạo ảnh với k tuỳ chọn: ảnh gốc, ảnh tái tạo, sai khác |x − x̂|, phương sai giữ lại.
- Đường accuracy 1-NN theo số chiều (trục log) cho PCA, LDA, LBP + PCA.

### Trang ⑤ `page_analysis`: phân tích mô hình
Năm tab, đều tính trên 80 ảnh giữ lại:
- So sánh 4 luồng (bảng, radar).
- Phân lớp chi tiết (ma trận nhầm lẫn, P/R/F1 từng người, cặp hay nhầm).
- Người quen / người lạ (phân bố genuine/impostor, FAR/FRR, ROC + AUC, EER, d′).
- Số chiều (bề mặt accuracy theo số chiều × k).
- Phân cụm theo K (K-Means hoặc Ward).

### `main()`
- Chọn trang ở thanh bên, bật/tắt hoạt ảnh.
- Trang ① có thêm cấu hình mô hình (`sidebar_settings`).

---

## 11. Kiểm thử

- `test_services.py`: build bank, extract, identify, cluster, báo đúng các phần chưa cài; FaceNet (512 chiều, chuẩn L2, cosine, accuracy) nếu đã cài torch.
- `test_pipeline.py`: khoảng 73 phép kiểm, gồm:
  - Các bước ghi vết, hình 3D, hoạt ảnh, phân tích.
  - Dò mắt·mũi·miệng.
  - Tìm mặt trên ảnh tổng hợp (mặt ORL dán lên nền, cao 50–260 px, nghiêng ±10°).
  - `eye_affine` khớp ảnh ra của `align_face`.
  - Sơ đồ pipeline theo nguồn và theo luồng.
  - `check_facenet`: đầu vào chưa cân bằng, đăng ký, ngưỡng người lạ, hình 3D, thời gian, báo cáo, phân cụm, tab 4.2 (chỉ khi đã cài torch).

```bash
python app/test_services.py
python app/test_pipeline.py      # vài phút
```