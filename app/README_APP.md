# Web app trực quan hoá (bản 3D)

```bash
pip install -r requirements.txt     # Python 3.12; đã gồm plotly (đồ thị 3D), opencv-python (phát hiện mặt)
# Tuỳ chọn, để app có luồng (v) FaceNet (nâng cao 4.1):
pip install torch torchvision tqdm requests
pip install --no-deps facenet-pytorch
python app/train_models.py          # chạy lại mỗi khi sửa src/ để app dùng mô hình mới nhất
python app/test_services.py         # kiểm thử logic
python app/test_pipeline.py         # kiểm thử các bước ghi vết, hình 3D và hoạt ảnh
python -m streamlit run app/app.py
```

## Cấu trúc

| File | Vai trò |
| --- | --- |
| `services.py` | Huấn luyện / nạp `models/bank.pkl`, trích đặc trưng, phân cụm |
| `pipeline.py` | Ghi vết từng bước (tiền xử lý → LBP → PCA → LDA → phân lớp → phân cụm). Chỉ **gọi** code trong `src/` |
| `figures3d.py` | Dựng hình Plotly 3D dưới dạng dict |
| `analysis.py` | Thông số phân tích: thống kê ảnh, LBP, PCA, độ tin cậy, thời gian, báo cáo phân lớp, FAR/FRR/EER |
| `facefind.py` | Tìm khuôn mặt trên ảnh bất kỳ: MB-LBP (scikit-image) / Haar / eigenface → chọn bằng LDA mặt-không mặt (src) → căn chỉnh bằng DFFS của PCA, hoặc theo hai mắt bằng `src.preprocess.align_face` |
| `parts.py` | Phát hiện mắt, mũi, miệng bằng eigen-part (PCA của src) + ràng buộc hình học; đặc trưng từng bộ phận |
| `flow.py` | Vẽ sơ đồ pipeline (HTML + CSS, ảnh nhúng base64): `flow_html`, `section_html` |
| `pipeline_flow.py` | Dựng các bước của sơ đồ theo **nguồn** (webcam / tải lên / chỉnh tay / ORL) và theo **luồng** (LBP / PCA / LDA / LBP + PCA / FaceNet); không phụ thuộc Streamlit |
| `embedding.py` | Không gian đặc trưng (4.2): PCA, kernel PCA (src), t-SNE (scikit-learn), UMAP (umap-learn); 1-NN, trustworthiness |
| `animations.py` | Hoạt ảnh mượt (tự sinh khung trung gian) và nút 🔄 Xoay 360° |
| `app.py` | Giao diện Streamlit, 5 trang |
| `train_models.py` | Chạy một lần trước khi mở app: lưu `models/bank.pkl`, `models/facefind.pkl` và (nếu có FaceNet) `models/facenet_orl_pad.npz` |
| `test_services.py`, `test_pipeline.py` | Kiểm thử phần tính toán và phần hình / hoạt ảnh, không cần mở trình duyệt |

## Dữ liệu và tham số mặc định
Tham số có thanh trượt thì đổi được khi chạy; bảng dưới là giá trị lúc mở app.

| Mục | Giá trị trong app |
| --- | --- |
| Chia dữ liệu | fold 0 của stratified 5-fold, seed 0: 320 ảnh gallery (8 ảnh/người), 80 ảnh giữ lại (2 ảnh/người) |
| Nhận dạng (trang ①, ⑤) | siêu tham số do validation chọn ở notebook 04, xem bảng kế tiếp |
| Phân cụm (trang ③, tab B7), hình giải thích ở trang ② và ④ | cấu hình cố định: LBP lưới 7×7 (2891 chiều); PCA và LBP + PCA lưu 200 thành phần, mặc định dùng 50; LDA có `n_pca` = 150, tối đa 39 hướng |
| Khoảng cách k-NN | χ² với LBP, cosine với FaceNet, Euclid với PCA / LDA / LBP + PCA |
| SVM tuyến tính | λ = 0.001, 500 vòng |
| K-Means, Ward | 40 cụm |
| DBSCAN | min_samples = 4; eps = phân vị 60 (trang ③) hoặc 70 (B7) của đường k-distance; Euclid với LBP, cosine với các luồng khác |
| Ngưỡng người lạ | tự chọn cho từng luồng: giá trị tách tốt nhất giữa ảnh giữ lại và "người lạ" mô phỏng (bỏ người đó khỏi gallery) |

**Siêu tham số của phần nhận dạng** (`outputs/tables/04_sieu_tham_so.csv`, dòng fold 0, vì gallery của app chính là 320 ảnh train của fold 0):

| Luồng | k-NN | SVM tuyến tính |
| --- | --- | --- |
| LBP | lưới 3×3 (531 chiều), k = 1 | lưới 3×3, learning rate 0.01 |
| PCA | 75 chiều, k = 1 | 30 chiều, learning rate 0.1 |
| LDA | n_pca 75, 20 hướng, k = 5 | n_pca 75, 20 hướng, learning rate 0.1 |
| LBP + PCA | lưới 5×5, 100 chiều, k = 1 | lưới 3×3, 100 chiều, learning rate 1 |
| FaceNet (không huấn luyện lại, giữ cố định) | k = 1 | learning rate 0.1 |

- Đổi luồng hoặc bộ phân lớp thì thanh trượt số chiều và k tự nhảy về giá trị validation đã chọn; dòng chữ dưới thanh trượt ghi rõ giá trị đó.
- Chạy lại notebook 04 mà file CSV đổi thì chạy lại `python app/train_models.py`. File `bank.pkl` của bản app cũ được huấn luyện lại tự động khi mở app (khoảng 15 giây).

**Vì sao số trên app khác notebook:** app phân lớp trên một lần chia (80 ảnh) và phân cụm trên 320 ảnh gallery; notebook dùng trung bình 5 fold và phân cụm cả 400 ảnh. DBSCAN trong notebook 06 cũng dùng tham số khác (min_samples = 3, eps ở phân vị 50, chọn bằng silhouette).

Kết quả trang ⑤ với tham số mặc định (k-NN, 80 ảnh giữ lại), để kiểm tra app chạy đúng:

| Luồng | Số chiều | k | Accuracy | F1 macro | EER | d' |
| --- | --- | --- | --- | --- | --- | --- |
| LBP | 531 | 1 | 1.000 | 1.000 | 15.2% | 1.87 |
| PCA | 75 | 1 | 0.950 | 0.947 | 15.5% | 1.93 |
| LDA | 20 | 5 | 0.963 | 0.960 | 3.2% | 2.47 |
| LBP + PCA | 100 | 1 | 0.988 | 0.987 | 19.5% | 1.66 |
| FaceNet | 512 | 1 | 1.000 | 1.000 | 0.3% | 6.01 |

## Luồng (v) FaceNet (nâng cao 4.1)
Nếu máy đã cài `torch` và `facenet-pytorch`, app tự có thêm luồng **(v) FaceNet: học sâu pretrained** (`src/facenet.py`, cùng cách làm với notebook 09). Chưa cài thì app vẫn chạy bình thường với 4 luồng.

- **Đầu vào:** ảnh xám 92×112 **chưa** cân bằng histogram, vì mạng học trên ảnh tự nhiên. Ảnh ORL dùng `images_raw_*`; ảnh webcam / tải lên dùng ảnh sau bước resize.
- **Đặc trưng và khoảng cách:** embedding 512 chiều chuẩn L2, so khớp bằng cosine. Không có thanh chọn số chiều.
- **Bộ đệm:** embedding của 400 ảnh ORL lưu ở `models/facenet_orl_pad.npz`, dùng chung với notebook 09. `bank.pkl` cũ chưa có FaceNet thì app tự tính bổ sung khi mở, không cần huấn luyện lại.
- **FaceNet có mặt ở:**
  - trang ①: chọn luồng, sơ đồ pipeline (đệm vuông → 160×160 → chuẩn hoá → InceptionResnetV1 → vector 512), B6 (3D = PCA 3 chiều của embedding gallery), B7, đăng ký khuôn mặt;
  - trang ②: tab 4.2;
  - trang ③;
  - trang ⑤: bảng so sánh, phân lớp chi tiết, người quen / người lạ.
- **Thời gian:** ms/ảnh của FaceNet trên trang ⑤ và thời gian "FaceNet (mạng)" ở B6 đo khi chạy mạng thật, không lấy embedding từ bộ đệm.

## Các trang

1. **Trích đặc trưng trực tiếp**: chụp webcam / tải ảnh / chọn ảnh ORL → phát hiện mặt → 7 bước B1–B7, mỗi bước có hình 3D xoay được. Có ngưỡng **người lạ** (tự hiệu chỉnh từ dữ liệu) và nút **đăng ký khuôn mặt** để demo nhận dạng thành viên nhóm.
2. **Mô hình vận hành (3D)**: PCA từng bước trên đám mây điểm thật, PCA vs LDA, k-NN với quả cầu bán kính, **hoạt ảnh K-Means**, DBSCAN với quả cầu eps, **phân cấp Ward** (hoạt ảnh gộp cụm + dendrogram); tab **Không gian đặc trưng (4.2)**: chiếu pixel / LBP / LDA xuống 2D hoặc 3D bằng PCA, kernel PCA, t-SNE, UMAP, có hoạt ảnh biến hình từ PCA và bảng so sánh.
3. **Phân cụm**: K-Means / DBSCAN / phân cấp Ward (`Agglomerative` của nhóm) trên toàn bộ gallery, chọn được mọi luồng (có cảnh báo khi dùng LDA vì LDA đã học nhãn), biểu đồ 3D, dendrogram và các độ đo.
4. **Giảm chiều & đánh giá**: eigenfaces, fisherfaces (cả dạng bề mặt 3D), tái tạo ảnh, accuracy theo số chiều (PCA, LDA, LBP + PCA).
5. **Phân tích mô hình** (k-NN; k mặc định là giá trị validation chọn cho từng luồng): so sánh 4 luồng, thêm FaceNet nếu đã cài (bảng + biểu đồ radar), ma trận nhầm lẫn và P/R/F1 từng người, phân tích người quen / người lạ (d', FAR, FRR, EER, ROC), scree PCA/LDA, bề mặt 3D accuracy theo (số chiều, k), độ đo K-Means hoặc Ward theo K (trên PCA, LBP + PCA, LBP).

## Thông số phân tích trên trang ①
| Nơi | Thông số |
| --- | --- |
| Đầu trang | độ tin cậy 1 − d1/d2, d1 so với ngưỡng người lạ, ứng viên thứ hai, tổng thời gian xử lý, số chiều và tỉ lệ nén |
| B2 | entropy, tương phản RMS, dải động, độ sáng, số mức xám: trước → sau cân bằng |
| B3 | tỉ lệ mẫu uniform, entropy nhãn LBP, độ thưa vector, 5 mẫu phổ biến nhất |
| B4 | phương sai giữ lại (đồng hồ), MSE, PSNR, năng lượng 3 trục đầu, DFFS so với ảnh ORL thật |
| B5 | tỉ số Fisher, tỉ lệ phân biệt theo hướng LDA |
| B6 | đồng hồ độ tin cậy, thời gian từng bước |

Các số trên trang ⑤ tính trên một lần chia (80 ảnh giữ lại). Số liệu chính thức cho báo cáo vẫn lấy từ cross-validation 5 fold trong notebook.

## Ảnh tải lên không đúng khung
App tự tìm khuôn mặt ở mọi vị trí và kích thước (kể cả mặt cao khoảng 40 px hay ảnh 1600 × 1200), chọn đúng mặt, rồi dời / co giãn / xoay khung cho khớp ảnh ORL. Có hai cách căn chỉnh: theo không gian mặt (DFFS nhỏ nhất) hoặc theo hai mắt (`align_face`). Khuôn mặt được cắt thẳng về 92×112 (`facefind.crop_face`: lấy mẫu đúng cỡ mặt trên ảnh gốc rồi trung bình từng ô), không phóng to rồi thu lại: ảnh chỉ hơi mờ là mã LBP đã lệch hẳn so với gallery. Nếu chọn nhầm, mở *Ứng viên khuôn mặt* để chọn mặt khác, hoặc tắt *Tự động* để chỉnh tay. `python app/train_models.py` học sẵn bộ tìm mặt vào `models/facefind.pkl`; không có file này thì app tự học lúc mở (vài giây).

## Mắt · mũi · miệng và pipeline
Trang ① có sơ đồ pipeline (ảnh thật + thời gian đo) và tab **👁 Mắt·mũi·miệng**. Sơ đồ gồm:

- **Tổng quan**: 3 nguồn → tìm mặt → căn chỉnh → tiền xử lý → 4 luồng (+ FaceNet) → 2 bộ phân lớp → kết quả; ô viền đỏ là đường đi của ảnh đang xem.
- **A. Nguồn → khuôn mặt**, khác nhau theo nguồn. Webcam / tải lên: ảnh vào → ứng viên (MB-LBP / Haar / eigenface) → chọn mặt (LDA mặt/không mặt + DFFS) → căn chỉnh (không gian mặt hoặc `align_face` theo hai mắt) → khuôn mặt đã cắt. Chỉnh tay: khung tay → cắt. ORL: bỏ qua dò mặt (ô nét đứt).
- **B. Tiền xử lý**: xám → 92×112 → cân bằng histogram (kèm bước phụ mắt·mũi·miệng).
- **C–G. Từng luồng**, chọn "Luồng đang chọn" hoặc "Cả N luồng": LBP (mã uniform → lưới ô → histogram từng ô → nối thành vector); PCA (duỗi pixel → trừ mặt trung bình → eigenface → chiếu z → ảnh tái tạo); LDA (duỗi pixel → PCA `n_pca` chiều → fisherface → chiếu LDA); LBP + PCA (LBP → histogram nối → trừ trung bình → chiếu PCA); FaceNet (ảnh chưa cân bằng → đệm vuông 160×160 → chuẩn hoá → InceptionResnetV1 → embedding 512). Mỗi luồng kết thúc bằng so khớp gallery (5 ảnh gần nhất) và kết quả riêng, có ghi đúng / sai / người lạ. Bộ phát hiện mắt, mũi, miệng học một lần khi mở app (vài giây). Hướng dẫn chi tiết và giới hạn: mục 3.4–3.5 của PDF hướng dẫn chung.

## Hoạt ảnh
Công tắc **✨ Hoạt ảnh mượt** ở thanh bên (mặc định bật). Mỗi hình động có ▶ Phát / ⏸ Dừng / ⏮ Về đầu, thanh trượt để dừng ở bất kỳ khung nào, và 🔄 Xoay 360°. Có thể xoay / phóng to bằng chuột cả khi đang phát.

| Nơi | Hoạt ảnh |
| --- | --- |
| B2 | địa hình ảnh biến hình khi cân bằng histogram |
| B3 | cửa sổ 3×3 quét ảnh sinh ảnh mã LBP; vector LBP nối dần từng ô |
| B4 | khuôn mặt hiện dần từ mặt trung bình theo số eigenface; khuôn mặt "bay" vào không gian PCA theo z1, z2, z3 |
| B5, B6 | hành trình vào không gian LDA / không gian của luồng đang chọn, nối dần tới các láng giềng |
| Trang ② | PCA 5 bước nối liền, PCA → LDA biến hình, k-NN quả cầu lớn dần, K-Means gán / dời tâm, DBSCAN lan cụm, Ward gộp từng cặp cụm |

Trang ① khi bật hoạt ảnh gửi khoảng 5 MB dữ liệu hình mỗi lần vẽ lại; nếu máy chậm hãy tắt công tắc.

## Trạng thái cài đặt
Mọi lớp trong `src/` đã được cài (SVM tuyến tính, DBSCAN, Agglomerative Ward, Kernel PCA), nên app dùng được mọi lựa chọn.
Chọn SVM thì bước B6 hiện điểm số của các lớp cao nhất (từ `LinearSVM.decision_function`); chọn k-NN thì hiện số phiếu.
Cơ chế dự phòng vẫn giữ: nếu một lớp trong `src/` ném `NotImplementedError`, app hiện cảnh báo chỉ đúng chỗ cần cài thay vì sập.

## Lưu ý webcam
- `st.camera_input` chụp từng ảnh (không phải video liên tục); mỗi lần chụp toàn bộ các bước được tính lại.
- Tìm mặt chạy được mà không cần Haar: app dùng MB-LBP của scikit-image, không thấy mặt thì quét bằng eigenface. File `haarcascade_frontalface_default.xml` chỉ bổ sung thêm ứng viên. Bản OpenCV 5.1 trong `requirements.txt` không kèm file này; muốn dùng thì chép nó vào thư mục `app/`. Nếu không tìm thấy mặt nào, tắt *Tự động* để chỉnh khung bằng tay.
- Khuôn mặt chụp từ webcam khác ORL (ánh sáng, nền, độ phân giải) nên khoảng cách thường lớn → hay bị báo "người lạ". Đó là hành vi đúng. Đăng ký 3–5 ảnh của mình để thấy hệ thống nhận ra.