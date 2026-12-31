# Dàn ý báo cáo Đồ án 2: Nhận dạng khuôn mặt với LBP, PCA, LDA và phân cụm

Đề yêu cầu báo cáo **PDF khoảng 15–20 trang**, có phân công kèm tỷ lệ đóng góp và khai báo việc dùng AI. Dàn ý này sắp lại theo note yêu cầu: **hình nhiều, bảng nhiều, ít chữ**.

| Note yêu cầu | Nằm ở mục |
|---|---|
| Tự cài đặt, tự code tay | 3.3 |
| Thứ tự các luồng | 3.1 |
| Input / output của từng module | 3.2 |
| Chạy trên thiết bị nào, chia train / test / valid, siêu tham số | 5.1 |
| So sánh các thí nghiệm, tô thí nghiệm tốt nhất, phân tích ngắn từng thí nghiệm | 5.2–5.8 |
| Kết luận, hướng phát triển | 6 |
| Slide cuối có tài liệu trích dẫn, trình bày tối đa 15 phút | Dàn ý slide |

**Cách viết mỗi thí nghiệm:** một bảng hoặc một hình, rồi tối đa 3 câu theo thứ tự: kết quả → vì sao → rút ra điều gì. Kết quả tốt nhất **in đậm và tô nền** (trong file này là in đậm).

**Số liệu:** ORL, stratified 5-fold, seed 0, làm tròn 3 chữ số thập phân, số 5 ở cuối làm tròn lên (0.9825 → 0.983). Số gốc ở `outputs/tables/`. Các dòng "Phân tích" bên dưới là gợi ý; **nhóm viết lại bằng lời của mình**.

Rubric (đề, Đồ án 2):

| Mã | Tiêu chí | Điểm | Mục |
|---|---|---|---|
| R1 | Dữ liệu, tiền xử lý, căn chỉnh | 1.0 | 2, 4.1, 5.7 |
| R2 | LBP | 1.5 | 4.2, 5.2 |
| R3 | PCA & LDA | 1.5 | 4.3, 5.3 |
| R4 | Nhận dạng có giám sát | 2.0 | 4.4, 5.4 |
| R5 | Phân cụm | 1.5 | 4.5, 5.5 |
| R6 | Báo cáo | 1.0 | cả báo cáo |
| R7 | Trình bày | 1.5 | slide |
| R8 | Điểm cộng | 0.5–1.5 | 5.6, 5.7 |

---

## Trang bìa, mục lục (không tính trang)
- Trường, khoa, môn; tên đồ án; tên nhóm, MSSV; giảng viên; ngày nộp. Mục lục, danh mục hình, danh mục bảng.

## Tóm tắt (1/3 trang)
Một đoạn 4–5 câu, kèm bảng kết quả chính:

| Bài toán | Cấu hình tốt nhất | Kết quả |
|---|---|---|
| Nhận dạng (4 luồng × 2 bộ phân lớp) | LBP + SVM hoặc LBP + PCA + SVM; siêu tham số và tổ hợp đều do validation chọn | **0.995 ± 0.006** |
| Phân cụm 40 cụm | Ward trên LBP | **ARI 0.654** |
| Che khuất | LBP + k-NN χ² | **0.893** khi che khẩu trang |
| Baseline học sâu | FaceNet pretrained + 1-NN | **1.000** |

---

## 1. Giới thiệu và phương pháp liên quan (1.5 trang)
- **Bài toán** (3–4 câu): định danh người và gom nhóm ảnh chưa gán nhãn. Khó vì ánh sáng, tư thế, che khuất, và số chiều lớn hơn nhiều số mẫu (10304 so với 400).
- **Đóng góp** (3 gạch đầu dòng): tự cài lõi bằng NumPy, đối chiếu thư viện 48/48 phép; 4 luồng × 2 bộ phân lớp và 3 thuật toán phân cụm; phần nâng cao (FaceNet, trực quan hoá, app webcam, che khuất).
- **Bảng phương pháp liên quan** thay cho đoạn văn dài:

| Phương pháp | Ý tưởng | Ưu | Nhược | Nguồn |
|---|---|---|---|---|
| Eigenfaces (PCA) | Giữ hướng phương sai lớn nhất | Đơn giản, không cần nhãn | Nhạy ánh sáng | [1] |
| Fisherfaces (LDA) | Cực đại tán xạ giữa lớp / trong lớp | Tách người tốt hơn PCA | Cần nhãn, S_W dễ suy biến | [2] |
| LBP | So điểm ảnh với láng giềng, histogram theo ô | Bền với ánh sáng, che cục bộ | Số chiều lớn, yếu với nhiễu và mờ | [3], [4] |
| K-Means++ / DBSCAN / Ward | Tâm cụm / mật độ / gộp dần | Xem bảng ở 5.5 | Xem bảng ở 5.5 | [5]–[7] |
| Kernel PCA, t-SNE, UMAP | Chiếu phi tuyến xuống 2D | Nhìn được cấu trúc | Chỉ để nhìn | [8]–[10] |
| FaceNet, ArcFace | Mạng sâu học embedding khuôn mặt | Rất chính xác | Cần dữ liệu lớn, tính toán nặng | [11], [12] |

## 2. Dữ liệu và tiền xử lý (1 trang) · R1
- **Bảng dữ liệu:** ORL/AT&T, 40 người × 10 ảnh = 400 ảnh, xám 8 bit, 92×112 (rộng × cao); biến thiên ánh sáng, biểu cảm, kính, góc mặt.
- **Hình 1:** ảnh mẫu `01_anh_mau.png`. **Hình 2:** trước / sau cân bằng histogram `02_can_bang_histogram.png`.
- **[Nhóm viết]** 2 câu nhận xét độ khó (chỉ ra ảnh cụ thể: đeo / bỏ kính, xoay mặt).

## 3. Thiết kế hệ thống (2 trang) · R6

### 3.1 Thứ tự các luồng
**Hình 3:** sơ đồ pipeline (chụp sơ đồ tổng quan ở trang ① của app, hoặc vẽ lại):

```
ảnh → xám → 92×112 → cân bằng histogram → đặc trưng (i)–(iv) → {k-NN | SVM}             → danh tính
                                                             → {K-Means | DBSCAN | Ward} → nhóm người
ảnh gốc (không cân bằng histogram) → (v) FaceNet → k-NN cosine → danh tính   (baseline nâng cao)
```

**Bảng: các luồng theo thứ tự chạy**

| Luồng | Bước 1 → bước 2 → … | Số chiều cuối khi nhận dạng | Khoảng cách k-NN | Học từ tập train? |
|---|---|---|---|---|
| (i) LBP | mã LBP uniform → histogram 59 bin × lưới ô | 531 (3×3), 1475 (5×5) hoặc 2891 (7×7) | χ² | Không |
| (ii) PCA | duỗi 10304 pixel → PCA | 30, 50 hoặc 75 | Euclid | Có |
| (iii) LDA | duỗi 10304 pixel → PCA 50 hoặc 75 chiều → LDA | 20 hoặc 39 | Euclid | Có, dùng nhãn |
| (iv) LBP + PCA | LBP → PCA | 50, 100 hoặc 150 | Euclid | Có |
| (v) FaceNet | đệm vuông → 160×160 → InceptionResnetV1 | 512 | cosine | Không (pretrained VGGFace2) |

Khi nhận dạng, lưới ô và số chiều do validation chọn cho từng fold (5.1). Phân cụm, không gian 2D và phần so với FaceNet dùng **cấu hình cố định**: lưới 7×7 (2891 chiều), PCA 50, LDA có n_pca = 150.

### 3.2 Input / output của từng module
N là số ảnh. Kích thước đo từ code đang chạy.

| Module (`src/`) | Input | Output |
|---|---|---|
| `data.load_orl` | thư mục `data/orl` | ảnh (400, 112, 92) uint8; nhãn (400,) từ 0 đến 39; đường dẫn |
| `preprocess.preprocess_dataset` | N ảnh xám hoặc màu | (N, 112, 92) uint8, đã cân bằng histogram |
| `preprocess.align_face` | 1 ảnh + toạ độ hai mắt | (112, 92) uint8, hai mắt nằm ngang |
| `preprocess.flatten_images` | (N, 112, 92) | (N, 10304), giá trị trong [0, 1] |
| `lbp.lbp_uniform` (và `basic`, `riu2`) | 1 ảnh (112, 92) | ảnh mã (110, 90) |
| `lbp.lbp_features` | (N, 112, 92) | (N, 59 × số ô), ví dụ (N, 2891) với lưới 7×7 |
| `pca.PCA` | (N, 10304) hoặc vector LBP | (N, k); eigenfaces; tỉ lệ phương sai |
| `lda.Fisherfaces` | (N, 10304) + nhãn train | (N, số hướng), tối đa 39 hướng; fisherfaces |
| `facenet.FaceNet` | (N, 112, 92) ảnh gốc | (N, 512), chuẩn L2 = 1 |
| `classifiers.KNN` | đặc trưng + nhãn train; M mẫu test | nhãn (M,); khoảng cách (M, k) |
| `classifiers.LinearSVM` | đặc trưng + nhãn train; M mẫu test | nhãn (M,); điểm (M, 40) |
| `clustering.KMeans` | (N, d), số cụm K | nhãn (N,); tâm (K, d); J |
| `clustering.DBSCAN` | (N, d), eps, min_samples | nhãn (N,), nhiễu = −1 |
| `clustering.Agglomerative` | (N, d), số cụm | nhãn (N,); cây gộp (N − 1, 4) |
| `kernel_pca.KernelPCA` | (N, d) | (N, 2) để vẽ |
| `occlusion` | ảnh test sạch | ảnh bị che; accuracy theo điều kiện che |
| `evaluation.cross_validate` | luồng + bộ phân lớp + 5 fold | accuracy, F1 (mean ± std); confusion 40 × 40 |
| `model_selection.choose_all` | 8 tổ hợp luồng × bộ phân lớp, các bộ siêu tham số cần thử, 5 fold (chỉ dùng 320 ảnh train của fold) | với mỗi tổ hợp, mỗi fold: bộ siêu tham số được chọn và accuracy validation (`04_sieu_tham_so.csv`) |
| `model_selection.cross_validate_chosen` | luồng + bộ phân lớp + siêu tham số đã chọn của 5 fold | như `cross_validate`, đo trên test |
| `metrics` | nhãn thật + nhãn dự đoán / nhãn cụm | accuracy, P / R / F1, silhouette, RI, ARI, purity |
| App (`app/`) | ảnh webcam / tải lên / ORL | danh tính hoặc "người lạ", độ tin cậy, hình từng bước |

### 3.3 Phần tự cài và phần dùng thư viện

| Phần | Tự cài bằng NumPy | Thư viện dùng ở đâu | Người code |
|---|---|---|---|
| Tiền xử lý, căn chỉnh | cân bằng histogram, `align_face` | Pillow: đọc ảnh, resize | [nhóm điền] |
| Đặc trưng | LBP (3 biến thể), PCA, LDA, kernel PCA | không | [nhóm điền] |
| Phân lớp | k-NN, SVM tuyến tính | không | [nhóm điền] |
| Phân cụm | K-Means++, DBSCAN, Ward | không | [nhóm điền] |
| Đánh giá | chia fold, chọn siêu tham số bằng validation, mọi độ đo, thí nghiệm che khuất | không | [nhóm điền] |
| Trực quan hoá | | t-SNE (scikit-learn), UMAP (umap-learn), Matplotlib, Plotly | [nhóm điền] |
| Baseline học sâu | | facenet-pytorch, PyTorch | [nhóm điền] |

- **Kiểm chứng:** `scripts/verify_sklearn.py` đạt 48/48 phép so với scikit-learn, scikit-image, OpenCV, facenet-pytorch (bảng đầy đủ ở phụ lục C).
- **Cột "Người code" phải khớp với khai báo AI ở phụ lục B.** Note yêu cầu tự code tay, nên phần nào AI đã hỗ trợ thì ghi rõ, và mỗi người phải giải thích được phần mình đứng tên.

## 4. Phương pháp (3 trang) · R1–R5
Mỗi mục chỉ gồm **công thức + một hình + một câu cách kiểm chứng**. Mã giả đưa vào phụ lục nếu thiếu chỗ.

### 4.1 Tiền xử lý, căn chỉnh
- Xám: Y = 0.299R + 0.587G + 0.114B. Cân bằng histogram: s_k = round((cdf(k) − cdf_min)/(HW − cdf_min) · 255).
- Căn hai mắt (ánh xạ ngược): p_gốc = c + R(θ)(p_ra − t)/scale, với scale = (1 − 2x_l)·w / ‖R − L‖.
- Kiểm chứng: cân bằng histogram trùng khớp `cv2.equalizeHist` (chênh 0 mức xám).

### 4.2 LBP
- LBP = Σₚ s(gₚ − g_c)·2ᵖ; uniform: tối đa 2 lần chuyển bit, 59 bin; riu2: 10 bin. χ²: d(a, b) = Σ (aⱼ − bⱼ)² / (aⱼ + bⱼ).
- Hình: `02_ma_lbp.png`. Kiểm chứng: khớp vòng lặp từng pixel, khớp skimage ở 4 láng giềng ngang / dọc.

### 4.3 PCA và LDA
- PCA: S = X_cᵀX_c/(N − 1); vì D > N nên phân rã G = X_cX_cᵀ rồi w = X_cᵀv/√γ. Chiếu z = Wᵀ(x − μ).
- LDA: S_B w = λS_W w, tối đa C − 1 = 39 hướng. S_W suy biến khi D lớn nên chiếu PCA trước (Fisherfaces).
- Hình: `03_eigenfaces.png`, `03_fisherfaces.png`. Kiểm chứng: khớp scikit-learn (đến dấu của vector riêng).

### 4.4 Bộ phân lớp
- k-NN: bỏ phiếu đa số. SVM one-vs-rest: L = λ/2‖w‖² + 1/N Σ max(0, 1 − tᵢ(w·xᵢ + b)), học bằng gradient descent W ← W − lr·∇L.
- **Learning rate chỉ có ở SVM**, vì chỉ SVM học bằng gradient descent. LBP, PCA, LDA, k-NN, K-Means, DBSCAN, Ward tính trực tiếp nên không có.
- k của k-NN, learning rate của SVM, lưới LBP và số chiều đều chọn bằng validation (5.1).
- Kiểm chứng: k-NN (k = 1) trùng dự đoán 100% với scikit-learn; SVM trùng `LinearSVC` 98% trên PCA (fold 0).

### 4.5 Phân cụm và độ đo
- K-Means++: tối thiểu J = Σ‖x − μ_c(x)‖². DBSCAN: điểm lõi / biên / nhiễu theo eps, min_samples (hình `06_minh_hoa_dbscan.png`).
- Ward: mỗi bước gộp hai cụm có Δ(A, B) = n_A n_B/(n_A + n_B)·‖μ_A − μ_B‖² nhỏ nhất; cập nhật khoảng cách theo Lance–Williams.
- Độ đo: silhouette, Rand Index (RI), ARI, purity. **RI gần 1 kể cả khi phân cụm kém** (gán ngẫu nhiên vẫn được 0.956), nên đọc ARI. Với điểm nhiễu của DBSCAN: silhouette bỏ qua, RI và ARI coi mỗi điểm là một cụm riêng, purity coi là gán sai.
- Kiểm chứng: DBSCAN và Ward cho ARI = 1.000 so với scikit-learn.

## 5. Thí nghiệm (8 trang) · R2–R5, R8

### 5.1 Thiết lập
**Bảng: thiết bị** (máy đang dùng để chạy; **[nhóm sửa]** nếu số cuối cùng chạy trên máy khác)

| Mục | Giá trị |
|---|---|
| CPU / RAM | Intel Core i5-12500H / 16 GB |
| GPU | Không dùng; FaceNet cũng chạy bằng CPU |
| Hệ điều hành, phần mềm | Windows 11; Python 3.12; NumPy 2.5.5; PyTorch 2.16.0 (chỉ cho FaceNet) |

**Bảng: chia dữ liệu**

| Phần | Cách chia | Dùng cho |
|---|---|---|
| Train | mỗi fold 320 ảnh (8 ảnh/người) | học PCA, LDA, SVM; lưu mẫu k-NN |
| Test | mỗi fold 80 ảnh (2 ảnh/người); đủ 5 fold thì mỗi ảnh được test đúng 1 lần | đo accuracy, F1 |
| Valid (notebook 04) | trong 320 ảnh train của mỗi fold, chia tiếp 4 phần: 240 ảnh train (6 ảnh/người) + 80 ảnh validation (2 ảnh/người), xoay vòng 4 lần | chọn mọi siêu tham số của phần nhận dạng, riêng cho từng luồng × bộ phân lớp, từng fold; chọn xong thì học lại trên 320 ảnh rồi đo test một lần |
| Phân cụm | cả 400 ảnh, không dùng nhãn khi phân cụm nên không có validation | nhãn chỉ để tính RI, ARI, purity |
| Phân cụm người mới | học PCA / LDA trên 28 người, phân cụm 12 người còn lại | so PCA với LDA công bằng |
| App | fold 0: 320 ảnh gallery, 80 ảnh giữ lại | demo |

**Hình:** `04_cach_chia.png` (train / validation / test của một lần chia), `04_accuracy_validation.png` (accuracy validation theo lưới LBP và số chiều).

Lưu ý phải nêu trong báo cáo: các bảng khảo sát ở 5.2 và 5.3 đo trên chính 5 fold test, nên chỉ để xem xu hướng, **không** dùng để chọn tham số. Ở Bảng 3 và Bảng 8, mọi siêu tham số do validation chọn, không nhìn tập test. Phân cụm, không gian 2D, FaceNet và căn chỉnh hai mắt dùng cấu hình cố định.

**Bảng: siêu tham số của phần nhận dạng** (notebook 04; đếm trên số lượt chọn = tổ hợp × fold)

| Siêu tham số | Các giá trị đưa cho validation | Validation chọn | Cấu hình cố định (để so ở Bảng 3b) |
|---|---|---|---|
| Biến thể LBP | không chọn, luôn là uniform | | uniform |
| Lưới LBP | 3×3, 5×5, 7×7, 9×9 (LBP + PCA: không có 9×9) | **3×3** (10/20), 5×5 (8/20), 7×7 (2/20) | 7×7 |
| Số chiều PCA, luồng (ii) | 20, 30, 50, 75, 100, 150 | **30** (5/10), 50 (3/10), 75 (2/10) | 50 |
| Số chiều PCA, luồng (iv) | 30, 50, 100, 150 | **100** (5/10), 150 (4/10), 50 (1/10) | 50 |
| n_pca trước LDA | 50, 75, 100, 150, 200 | **50** (7/10), 75 (3/10) | 150 |
| Số hướng LDA | 20, 39 | **39** (7/10), 20 (3/10) | 39 |
| k của k-NN | 1, 3, 5 | **1** (17/20); 3 và 5 chỉ ở LDA | 1 |
| Learning rate của SVM | 0.01, 0.1, 1 | **1** (9/20), 0.1 (8/20), 0.01 (3/20) | 0.1 |
| SVM, phần còn lại | không chọn | | λ = 0.001, 500 vòng |

**Bảng: siêu tham số của phần phân cụm**

| Thuật toán | Dùng trong Bảng 4 | Đã khảo sát | Căn cứ chọn |
|---|---|---|---|
| K-Means | K = 40, 10 lần khởi tạo, tối đa 300 vòng | K = 10–80 | 40 người trong ORL |
| DBSCAN | min_samples = 3, eps ở phân vị 50 | min_samples 3–5; eps ở phân vị 20–90 | silhouette cao nhất với nhiễu ≤ 40%, không nhìn nhãn |
| Ward | 40 cụm | 10–80 cụm (ARI cao nhất 0.698 ở 50 cụm) | 40 người trong ORL |

**Bảng: accuracy validation theo learning rate** (notebook 04 mục 4, đặc trưng theo cấu hình cố định; `04_khao_sat_learning_rate.csv`, hình `04_learning_rate.png`; thiếu chỗ thì chuyển sang phụ lục)

| Learning rate | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|---|
| (i) LBP | 0.983 | 0.989 | 0.989 | **0.990** | 0.989 | **0.990** | 0.988 |
| (ii) PCA | 0.934 | 0.893 | 0.922 | 0.944 | 0.944 | 0.943 | **0.948** |
| (iii) LDA | 0.935 | **0.939** | 0.931 | 0.926 | 0.922 | 0.921 | 0.923 |
| (iv) LBP + PCA | 0.958 | 0.936 | 0.949 | 0.964 | 0.969 | 0.970 | **0.974** |

*Phân tích:* LBP gần như không phụ thuộc learning rate. PCA và LBP + PCA cần bước lớn để học xong trong 500 vòng; LDA thì bước nhỏ tốt hơn, có thể vì đặc trưng train đã tách sẵn nên học kỹ dễ khớp quá mức.

### 5.2 Thí nghiệm 1: LBP (notebook 02) · R2
**Bảng 1. Biến thể** (1-NN χ², lưới 7×7; `02_so_sanh_bien_the.csv`)

| Biến thể | Số chiều | Accuracy | F1 macro |
|---|---|---|---|
| **basic** | 12544 | **0.990 ± 0.012** | **0.989** |
| uniform | 2891 | 0.983 ± 0.013 | 0.981 |
| riu2 | 490 | 0.973 ± 0.018 | 0.969 |

**Bảng 2. Lưới** (uniform; `02_khao_sat_luoi.csv`, hình `02_khao_sat_luoi.png`)

| Lưới | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| Accuracy | **0.993** | 0.985 | 0.983 | 0.980 |

*Phân tích:* uniform ít hơn basic hơn 4 lần số chiều mà chỉ kém 0.8 điểm phần trăm (3 ảnh trong 400). riu2 bỏ thông tin hướng nên kém nhất. Lưới thô tốt hơn một chút, có thể vì ô lớn chịu được lệch vị trí khuôn mặt; đổi lại nó kém bền khi bị che (Bảng 8b).

### 5.3 Thí nghiệm 2: số chiều PCA và LDA (notebook 03) · R3
- **Hình:** `03_khao_sat_so_chieu.png` (accuracy theo số chiều), `03_phuong_sai_tich_luy.png`, `07_tai_tao.png` (tái tạo theo k).

| Số chiều | 5 | 10 | 20 | 30 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| PCA | 0.775 | 0.923 | 0.943 | 0.945 | 0.955 | **0.963** | **0.963** | 0.955 |

| Số hướng | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 39 |
|---|---|---|---|---|---|---|---|---|
| LDA | 0.885 | 0.958 | 0.948 | 0.963 | 0.965 | 0.968 | 0.968 | **0.970** |

| n_pca trước LDA | 50 | 100 | 150 | 200 | 280 = N − C |
|---|---|---|---|---|---|
| LDA 39 hướng | 0.978 | **0.985** | 0.970 | 0.958 | 0.483 |

*Phân tích:* LDA chỉ cần 10 hướng để bằng PCA 75 chiều vì dùng nhãn. PCA quá 150 chiều bắt đầu giảm do thêm hướng nhiễu. n_pca = N − C làm S_W gần suy biến, accuracy còn 0.483. (Hàng n_pca đo riêng, chưa có ô trong notebook 03.)

### 5.4 Thí nghiệm 3: nhận dạng danh tính (notebook 05) · R4
**Bảng 3. 4 luồng × 2 bộ phân lớp**, siêu tham số do validation chọn (`05_bang_ket_qua.csv`)

| Luồng | k-NN | SVM tuyến tính |
|---|---|---|
| (i) LBP | 0.993 ± 0.006 (F1 0.992) | 0.995 ± 0.006 (F1 0.995) |
| (ii) PCA | 0.960 ± 0.015 (F1 0.956) | 0.955 ± 0.026 (F1 0.948) |
| (iii) LDA | 0.970 ± 0.013 (F1 0.968) | 0.955 ± 0.020 (F1 0.950) |
| (iv) LBP + PCA | 0.975 ± 0.014 (F1 0.974) | **0.998 ± 0.005** (F1 **0.997**) |
| **Validation chọn cả tổ hợp** (`05_chon_ca_to_hop.csv`) | | **0.995 ± 0.006** |

- **Hình:** confusion matrix của LBP + PCA + SVM `05_confusion_tot_nhat.png` (sai 1/400 ảnh); **[nhóm bổ sung]** hình 2–3 cặp người bị nhầm (ô TODO ở notebook 05). Tổ hợp tốt nhất chỉ sai 1 ảnh, nên lấy cặp nhầm từ PCA + k-NN (sai 16 ảnh).

*Phân tích:* **số chính để báo cáo là 0.995**, vì cả siêu tham số lẫn tổ hợp đều do validation chọn (3 fold chọn LBP + SVM, 2 fold chọn LBP + PCA + SVM). 0.998 là ô cao nhất trong 8 ô test và chỉ hơn LBP + SVM 1 ảnh, nên không kết luận tổ hợp nào thắng. Hai luồng có LBP đứng đầu vì mã LBP không đổi khi độ sáng thay đổi đơn điệu.

**Bảng 3b. Siêu tham số chọn bằng validation so với cấu hình cố định** (`05_so_voi_co_dinh.csv`, hình `05_validation_va_co_dinh.png`)

| Luồng | k-NN: cố định | k-NN: validation | Chênh | SVM: cố định | SVM: validation | Chênh |
|---|---|---|---|---|---|---|
| (i) LBP | 0.983 | 0.993 | +4 ảnh | 0.990 | 0.995 | +2 ảnh |
| (ii) PCA | 0.955 | 0.960 | +2 ảnh | 0.948 | 0.955 | +3 ảnh |
| (iii) LDA | 0.970 | 0.970 | 0 | 0.963 | 0.955 | −3 ảnh |
| (iv) LBP + PCA | 0.968 | 0.975 | +3 ảnh | 0.983 | 0.998 | +6 ảnh |

*Phân tích:* 6 trên 8 tổ hợp tăng, LDA + SVM giảm 3 ảnh; chênh lệch lớn nhất là 6 ảnh trong 400. Nhóm dùng validation để mọi luồng được chọn theo **cùng một quy trình** và không nhìn tập test, không phải vì số cao hơn; vì vậy LDA + SVM vẫn báo cáo con số đã giảm.

### 5.5 Thí nghiệm 4: phân cụm (notebook 06) · R5
**Bảng 4. Ba thuật toán** (`06_so_sanh_kmeans_dbscan.csv`)

| Đặc trưng | Thuật toán | Số cụm | Nhiễu | Silhouette | RI | ARI | Purity |
|---|---|---|---|---|---|---|---|
| PCA 50 | K-Means K = 40 | 40 | 0% | 0.217 | 0.975 | 0.521 | 0.673 |
| PCA 50 | DBSCAN (cosine, eps 0.153, ms 3) | 53 | 37% | **0.426** | 0.983 | 0.436 | 0.610 |
| PCA 50 | Ward, 40 cụm | 40 | 0% | 0.244 | 0.982 | 0.622 | 0.748 |
| LBP | K-Means K = 40 | 40 | 0% | 0.102 | 0.975 | 0.514 | 0.673 |
| LBP | DBSCAN (Euclid, eps 0.81, ms 3) | 45 | 39% | 0.228 | **0.986** | 0.529 | 0.608 |
| **LBP** | **Ward, 40 cụm** | 40 | 0% | 0.124 | 0.983 | **0.654** | **0.775** |

**Bảng 5. ARI theo số chiều PCA** (40 người, `06_so_chieu_pca.csv`, hình `06_so_chieu_pca.png`; yêu cầu bắt buộc của đề)

| Số chiều | 5 | 10 | 20 | 30 | 50 | 75 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| K-Means | 0.357 | 0.403 | **0.587** | 0.534 | 0.521 | 0.481 | 0.479 | 0.437 | 0.424 |
| DBSCAN | 0.257 | 0.369 | 0.545 | 0.541 | 0.522 | **0.587** | 0.558 | 0.527 | 0.563 |
| Ward | 0.390 | 0.546 | 0.637 | **0.661** | 0.622 | 0.643 | 0.635 | 0.612 | 0.605 |

**Bảng 6. PCA so với LDA trên 12 người chưa thấy, 27 chiều** (ARI, `06_so_chieu_pca_lda_nguoi_moi.csv`, hình `06_so_chieu_pca_lda.png`)

| Không gian | K-Means | DBSCAN | Ward |
|---|---|---|---|
| PCA | 0.612 | 0.533 | 0.710 |
| **LDA** | **0.779** | **0.620** | **0.815** |

- **Hình chính:** `06_dendrogram_ward.png`, `06_cum_2d_ba_thuat_toan.png`, `06_thanh_vien_cum.png`, `06_k_distance.png`.
- **Hình thêm nếu còn chỗ:** `06_dbscan_theo_eps.png`, `06_ward_theo_k.png`, `06_anh_nhieu.png`, `06_nhieu_theo_nguoi.png`.

*Phân tích:* Ward có ARI và purity cao nhất trên cả hai đặc trưng. DBSCAN có silhouette cao vì đã bỏ 37–39% ảnh làm nhiễu; cụm còn lại rất thuần. Phân cụm cần ít chiều hơn phân lớp (K-Means 20, Ward 30, so với 100–150). LDA giúp cả với người chưa thấy; riêng DBSCAN thì không ổn định theo số chiều.

### 5.6 Thí nghiệm 5: LBP so với FaceNet (notebook 09) · R8
**Bảng 7** (1-NN, cùng 5 fold; `09_bang_chinh.csv`, `09_few_shot.csv`, `09_do_ben.csv`, `09_tach_biet.csv`, `09_thoi_gian.csv`)

| Phép đo | LBP uniform 7×7 (2891 chiều) | FaceNet (512 chiều) |
|---|---|---|
| Accuracy 5-fold | 0.983 ± 0.013 (sai 7/400) | **1.000** (sai 0/400) |
| Accuracy với 1 ảnh train mỗi người | 0.677 | **1.000** |
| EER / d′ (cùng người so với khác người) | 18.8% / 1.75 | **0.27% / 6.01** |
| Ảnh tối / chiếu sáng một bên | 0.983 / 0.973 | **1.000 / 1.000** |
| Che khối 20% diện tích | **0.978** | 0.975 |
| Mờ / nhiễu / độ phân giải 1/4 | 0.393 / 0.073 / 0.390 | **0.998 / 0.998 / 0.998** |
| Thời gian trích trên CPU | **1.03 ms/ảnh** | 19.69 ms/ảnh theo lô, 66.98 ms từng ảnh |

- **Hình:** `09_few_shot.png`, `09_do_ben.png`; thêm `09_phan_bo_khoang_cach.png`, `09_lbp_anh_sai.png` nếu còn chỗ.
- FaceNet: InceptionResnetV1 của `facenet-pytorch`, trọng số VGGFace2 (107 MB), **không huấn luyện lại** trên ORL. Notebook 09 chưa chạy SVM và phân cụm trên FaceNet.
- LBP ở bảng này là 0.983 chứ không phải 0.993 như Bảng 3, vì notebook 09 giữ lưới 7×7 cố định: khi mỗi người chỉ có 1 ảnh train thì không còn ảnh để tách validation.

*Phân tích:* với 8 ảnh train mỗi người, hai bên chỉ chênh 1.75 điểm phần trăm vì ORL dễ. Khi chỉ có 1 ảnh mẫu, hoặc ảnh mờ, nhiễu, FaceNet vượt xa. Đổi lại FaceNet chậm hơn khoảng 20–40 lần (thời gian dao động giữa các lần đo) và cần 107 MB trọng số.

### 5.7 Các thí nghiệm nâng cao khác · R1, R8
**Bảng 8. Che khuất** (notebook 07, chỉ che ảnh test, siêu tham số như Bảng 3; `07_che_khuat_tong_hop.csv`)

| Luồng | k-NN: sạch | che 30% | kính râm | khẩu trang | SVM: sạch | che 30% | kính râm | khẩu trang |
|---|---|---|---|---|---|---|---|---|
| **LBP** | **0.993** | **0.918** | **0.990** | **0.893** | 0.995 | 0.280 | 0.358 | 0.190 |
| LBP + PCA | 0.975 | 0.400 | 0.688 | 0.185 | 0.998 | 0.175 | 0.230 | 0.103 |
| LDA | 0.970 | 0.255 | 0.540 | 0.113 | 0.955 | 0.398 | 0.428 | 0.203 |
| PCA | 0.960 | 0.293 | 0.695 | 0.103 | 0.955 | 0.305 | 0.378 | 0.103 |

**Bảng 8b. Lưới LBP và độ bền** (chỉ đổi lưới; k = 1, learning rate 0.1; `07_anh_huong_luoi.csv`, hình `07_anh_huong_luoi.png`)

| Lưới | k-NN: sạch | che 30% | kính râm | khẩu trang | SVM: sạch | che 30% | kính râm | khẩu trang |
|---|---|---|---|---|---|---|---|---|
| 3×3 | **0.993** | 0.890 | 0.985 | 0.838 | 0.988 | 0.188 | 0.218 | 0.063 |
| 5×5 | 0.985 | 0.965 | 0.983 | 0.963 | 0.988 | 0.300 | 0.610 | 0.363 |
| 7×7 | 0.983 | **0.983** | **0.988** | **0.965** | **0.990** | 0.660 | 0.903 | 0.510 |
| 9×9 | 0.980 | 0.973 | 0.980 | 0.960 | **0.990** | **0.820** | **0.940** | **0.688** |

- **Hình:** `07_minh_hoa_che.png`, `07_kinh_ram_khau_trang.png`, `07_anh_huong_luoi.png`.

*Phân tích:* LBP + k-NN bền nhất ở mọi kiểu che: vùng che chỉ làm hỏng vài ô của lưới, còn PCA và LDA dùng cả ảnh nên mọi hệ số đều lệch. Validation chỉ có ảnh sạch nên thường chọn lưới thô, mà lưới càng thô thì vùng che chạm vào phần càng lớn của vector: khẩu trang còn 0.838 ở 3×3, so với 0.965 ở 7×7. Rút ra: **tham số tốt nhất trên ảnh sạch chưa chắc là tham số bền nhất**; muốn dùng khi có che khuất thì tập validation cũng phải có ảnh bị che.

**Bảng 9. Không gian 2D** (notebook 08, 12 người; mỗi ô là accuracy 1-NN 2D / trustworthiness; `08_khong_gian_2d.csv`)

| Đặc trưng | PCA 2D | Kernel PCA | t-SNE | UMAP |
|---|---|---|---|---|
| Pixel → PCA 50 | 0.475 / 0.852 | 0.475 / 0.800 | 0.975 / 0.988 | 0.950 / 0.985 |
| LBP → PCA 50 | 0.533 / 0.832 | 0.592 / 0.847 | 0.975 / 0.973 | 0.875 / 0.978 |
| **LDA 27 chiều** | 0.442 / 0.858 | 0.650 / 0.899 | **0.992 / 0.995** | 0.983 / 0.990 |

- **Hình:** `08_luoi_khong_gian.png`.

*Phân tích:* t-SNE có accuracy 1-NN cao nhất trên cả ba đặc trưng; UMAP xếp ngay sau. Hai trục tuyến tính không đủ để tách 12 người. Hình chỉ để nhìn, không dùng khoảng cách trên hình để kết luận.

**Bảng 10. Căn chỉnh hai mắt** (notebook 01, ảnh test xoay ±20°, PCA 50 + 1-NN)

| Ảnh sạch | Xoay, không căn | `align_face` theo hình học ORL (0.329, 0.442) | `align_face` mặc định (0.30, 0.38) |
|---|---|---|---|
| 0.955 | 0.738 | **0.953** | 0.338 |

*Phân tích:* căn hai mắt lấy lại gần hết phần mất do xoay, nhưng chỉ khi vị trí mắt đích khớp với ảnh gallery.

**App demo** (Streamlit, 5 trang): 2–3 ảnh chụp màn hình, mỗi ảnh một câu. Có tìm mặt, 5 luồng, ngưỡng người lạ, đăng ký khuôn mặt mới, mô hình 3D, phân tích FAR / FRR / EER. Chi tiết: `app/README_APP.md`.

### 5.8 So sánh chung các thí nghiệm

| Câu hỏi | Tốt nhất | Kém nhất trong cùng bảng |
|---|---|---|
| Luồng nào nhận dạng tốt nhất? | **LBP + PCA + SVM: 0.998**, sát sau là LBP + SVM: 0.995 | PCA + SVM, LDA + SVM: 0.955 |
| Thuật toán phân cụm nào tốt nhất? | **Ward trên LBP: ARI 0.654** | DBSCAN trên PCA: 0.436 |
| PCA hay LDA cho người mới? | **LDA + Ward: ARI 0.815** | PCA + DBSCAN: 0.533 |
| Đặc trưng nào bền khi che khẩu trang? | **LBP + k-NN: 0.893** | PCA (cả hai bộ phân lớp), LBP + PCA + SVM: 0.103 |
| Phép chiếu 2D nào tách người rõ nhất? | **t-SNE trên LDA: 0.992** | PCA 2D trên LDA: 0.442 |
| Thủ công hay học sâu? | **FaceNet: 1.000** | LBP 7×7 + 1-NN: 0.983 |

*Phân tích:* đặc trưng quan trọng hơn bộ phân lớp: ở Bảng 3, đổi luồng làm accuracy thay đổi tới 4.25 điểm phần trăm, đổi bộ phân lớp nhiều nhất 2.25.

## 6. Kết luận và hướng phát triển (1 trang) · R6
**Kết luận** (4 gạch đầu dòng, mỗi dòng một số):
- Để validation chọn cả siêu tham số lẫn tổ hợp, hệ thống đạt **0.995 ± 0.006**. Hai tổ hợp dẫn đầu là LBP + PCA + SVM (0.998) và LBP + SVM (0.995), chỉ cách nhau 1 ảnh.
- Ward phân cụm tốt nhất (ARI 0.654); LDA giúp phân cụm cả với người chưa thấy.
- LBP + k-NN χ² bền nhất khi che khuất: 0.893 với khẩu trang, và 0.965 nếu dùng lưới 7×7 thay cho lưới validation chọn. LBP yếu khi ảnh nhiễu hoặc mờ.
- FaceNet pretrained đạt 1.000, đổi lại chi phí tính toán cao hơn nhiều.

**Hạn chế → hướng phát triển:**

| Hạn chế hiện tại | Hướng phát triển |
|---|---|
| ORL nhỏ, ảnh đã cắt sẵn | Thử LFW, Yale, hoặc ảnh nhóm tự thu |
| Mỗi fold chỉ có 80 ảnh test, chênh lệch 1–6 ảnh chưa đủ kết luận | Lặp lại nhiều lần chia, kiểm định thống kê |
| Validation chỉ có ảnh sạch nên chọn lưới LBP thô, kém bền khi bị che | Thêm ảnh bị che vào tập validation |
| Siêu tham số được chọn còn khác nhau giữa các fold, vài giá trị nằm ở biên lưới thử (learning rate 1, n_pca 50, lưới LBP 3×3); λ và số vòng lặp cố định | Mở rộng lưới thử, giảm dần learning rate khi học, dừng sớm theo validation, chọn thêm λ |
| LBP yếu với nhiễu, mờ | LBP nhiều bán kính, lọc nhiễu trước, trọng số theo vùng mặt |
| Một eps chung không vừa mọi người | HDBSCAN hoặc OPTICS, GMM |
| FaceNet chỉ dùng pretrained | Thử ArcFace, fine-tune, kết hợp LBP với embedding |
| Căn chỉnh phụ thuộc dò mắt | Dùng 5 điểm mốc khuôn mặt |

## Tài liệu tham khảo
Chuẩn IEEE. **[Nhóm kiểm tra lại từng mục trước khi nộp.]**

1. M. Turk, A. Pentland, "Eigenfaces for recognition," *J. Cognitive Neuroscience*, 3(1), 71–86, 1991.
2. P. Belhumeur, J. Hespanha, D. Kriegman, "Eigenfaces vs. Fisherfaces: recognition using class specific linear projection," *IEEE TPAMI*, 19(7), 711–720, 1997.
3. T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE TPAMI*, 24(7), 971–987, 2002.
4. T. Ahonen, A. Hadid, M. Pietikäinen, "Face description with local binary patterns: application to face recognition," *IEEE TPAMI*, 28(12), 2037–2041, 2006.
5. D. Arthur, S. Vassilvitskii, "k-means++: the advantages of careful seeding," *SODA*, 1027–1035, 2007.
6. M. Ester, H.-P. Kriegel, J. Sander, X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," *KDD*, 226–231, 1996.
7. J. H. Ward, "Hierarchical grouping to optimize an objective function," *J. American Statistical Association*, 58(301), 236–244, 1963.
8. B. Schölkopf, A. Smola, K.-R. Müller, "Nonlinear component analysis as a kernel eigenvalue problem," *Neural Computation*, 10(5), 1299–1319, 1998.
9. L. van der Maaten, G. Hinton, "Visualizing data using t-SNE," *JMLR*, 9, 2579–2605, 2008.
10. L. McInnes, J. Healy, J. Melville, "UMAP: uniform manifold approximation and projection for dimension reduction," arXiv:1802.03426, 2018.
11. F. Schroff, D. Kalenichenko, J. Philbin, "FaceNet: a unified embedding for face recognition and clustering," *CVPR*, 815–823, 2015.
12. J. Deng, J. Guo, N. Xue, S. Zafeiriou, "ArcFace: additive angular margin loss for deep face recognition," *CVPR*, 4690–4699, 2019.
13. F. Samaria, A. Harter, "Parameterisation of a stochastic model for human face identification," *IEEE Workshop on Applications of Computer Vision*, 1994. (Tập ORL)
14. Thư viện: NumPy, scikit-learn, scikit-image, OpenCV, umap-learn, facenet-pytorch, Streamlit, Plotly.

## Phụ lục (ngoài số trang chính)
- **A. Phân công và tỷ lệ đóng góp** (bắt buộc):

  | Thành viên | MSSV | Công việc | Tỷ lệ |
  |---|---|---|---|
  | … | … | … | …% |

- **B. Khai báo sử dụng AI** (bắt buộc): công cụ đã dùng; phần được hỗ trợ; phần nhóm tự code (ví dụ `align_face`, `src/occlusion.py`, `LDAStream`, `Agglomerative`); cách kiểm tra lại; cam kết chịu trách nhiệm.
- **C. Bảng đối chiếu thư viện:** kết quả `scripts/verify_sklearn.py` (48/48).
- **D. Hướng dẫn chạy:** xem `README.md`.
- **E. Mã giả** các thuật toán tự cài và các hình không đủ chỗ ở phần chính.

---

## Phân bổ trang (khoảng 17 trang)

| Mục | Trang | Bảng / hình chính |
|---|---|---|
| Tóm tắt | 0.5 | 1 bảng |
| 1. Giới thiệu, phương pháp liên quan | 1.5 | 1 bảng |
| 2. Dữ liệu, tiền xử lý | 1 | 2 hình |
| 3. Thiết kế hệ thống | 2 | 1 hình, 3 bảng |
| 4. Phương pháp | 3 | 4 hình |
| 5. Thí nghiệm | 8 | 21 bảng nhỏ, khoảng 14 hình (ghép 2–3 hình một hàng); thiếu chỗ thì bảng learning rate và Bảng 8b chỉ giữ hình, bảng chuyển sang phụ lục |
| 6. Kết luận, hướng phát triển | 1 | 1 bảng |

---

## Dàn ý slide: tối đa 15 phút, tập ở mức 14 phút
Lố giờ có thể bị trừ điểm, nên chừa 1 phút dự phòng. Mỗi slide một hình hoặc một bảng, tối đa 3 dòng chữ, ô tốt nhất tô màu.

| # | Slide | Nội dung chính | Thời gian |
|---|---|---|---|
| 1 | Tên đề tài, nhóm | Phân công, tỷ lệ đóng góp, một dòng khai báo AI | 0:30 |
| 2 | Bài toán và dữ liệu | Ảnh mẫu ORL, 40 người × 10 ảnh | 0:45 |
| 3 | Thứ tự các luồng | Sơ đồ pipeline, bảng 5 luồng (3.1) | 1:15 |
| 4 | Input / output và phần tự cài | Bảng 3.2 rút gọn 6–7 dòng; 48/48 phép đối chiếu | 1:00 |
| 5 | Thiết lập thí nghiệm | Thiết bị, hình chia train / validation / test, bảng siêu tham số validation chọn (5.1) | 1:00 |
| 6 | LBP | Hình mã LBP, bảng 1 và 2 | 1:00 |
| 7 | PCA và LDA | Eigenfaces, fisherfaces, hình accuracy theo số chiều | 1:00 |
| 8 | Nhận dạng | Bảng 3 (tô ô cao nhất và dòng 0.995), confusion matrix, một dòng: mọi siêu tham số do validation chọn | 1:30 |
| 9 | Phân cụm | Bảng 4 (tô Ward trên LBP), dendrogram, số chiều | 1:30 |
| 10 | Che khuất | Hình minh hoạ, cột k-NN của Bảng 8, hình `07_anh_huong_luoi.png` | 0:45 |
| 11 | LBP so với FaceNet | Bảng 7 rút gọn 4 dòng | 0:45 |
| 12 | Demo app | Chạy trực tiếp ảnh ORL rồi webcam | 2:00 |
| 13 | Kết luận và hướng phát triển | Bảng 5.8 rút gọn, 3 hướng phát triển | 0:45 |
| 14 | **Tài liệu trích dẫn** (slide cuối) | 6–8 tài liệu chính | 0:15 |
| | **Tổng** | | **14:00** |

- **Dự phòng demo:** quay sẵn video 1 phút, mở sẵn app trước khi trình bày. Nếu tới slide 12 đã quá 11:30 thì chiếu video thay cho chạy trực tiếp.
- **Slide trả lời câu hỏi** (t-SNE / UMAP, căn chỉnh hai mắt, công thức Ward, SVM): để ở file riêng, để tài liệu trích dẫn vẫn là slide cuối.
