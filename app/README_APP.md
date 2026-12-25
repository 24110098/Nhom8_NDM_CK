# Web app trực quan hoá (bản 3D)

```bash
pip install -r requirements.txt     # cần thêm: plotly (đồ thị 3D), opencv-python (phát hiện mặt)
# Tuỳ chọn, để app có luồng (v) FaceNet (nâng cao 4.1):
pip install torch torchvision tqdm requests
pip install --no-deps facenet-pytorch
python app/train_models.py          # chạy lại mỗi khi sửa src/ để app dùng mô hình mới nhất
python app/test_services.py         # kiểm thử logic
python app/test_pipeline.py         # kiểm thử các bước ghi vết, hình 3D và hoạt ảnh
streamlit run app/app.py
```

## Cấu trúc

Giải thích chi tiết từng hàm và công thức: [GIAI_THICH_APP.md](GIAI_THICH_APP.md).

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
| `PROMPT_APP.md` | Prompt mô tả yêu cầu của app (ghi vào phần khai báo AI của báo cáo) |

## Luồng (v) FaceNet (nâng cao 4.1)
Nếu máy đã cài `torch` và `facenet-pytorch`, app tự có thêm luồng **(v) FaceNet: học sâu pretrained** (`src/facenet.py`, cùng cách làm với notebook 08). Chưa cài thì app vẫn chạy bình thường với 4 luồng.

- **Đầu vào:** ảnh xám 92×112 **chưa** cân bằng histogram, vì mạng học trên ảnh tự nhiên. Ảnh ORL dùng `images_raw_*`; ảnh webcam / tải lên dùng ảnh sau bước resize.
- **Đặc trưng và khoảng cách:** embedding 512 chiều chuẩn L2, so khớp bằng cosine. Không có thanh chọn số chiều.
- **Bộ đệm:** embedding của 400 ảnh ORL lưu ở `models/facenet_orl_pad.npz`, dùng chung với notebook 08. `bank.pkl` cũ chưa có FaceNet thì app tự tính bổ sung khi mở, không cần huấn luyện lại.
- **FaceNet có mặt ở:**
  - trang ①: chọn luồng, sơ đồ pipeline (đệm vuông → 160×160 → chuẩn hoá → InceptionResnetV1 → vector 512), B6 (3D = PCA 3 chiều của embedding gallery), B7, đăng ký khuôn mặt;
  - trang ②: tab 4.2;
  - trang ③;
  - trang ⑤: bảng so sánh, phân lớp chi tiết, người quen / người lạ.
- **Thời gian:** ms/ảnh của FaceNet trên trang ⑤ và thời gian "FaceNet (mạng)" ở B6 đo khi chạy mạng thật, không lấy embedding từ bộ đệm.

## Các trang

1. **Trích đặc trưng trực tiếp**: chụp webcam / tải ảnh / chọn ảnh ORL → phát hiện mặt → 7 bước B1–B7, mỗi bước có hình 3D xoay được. Có ngưỡng **người lạ** (tự hiệu chỉnh từ dữ liệu) và nút **đăng ký khuôn mặt** để demo nhận dạng thành viên nhóm.
2. **Mô hình vận hành (3D)**: PCA từng bước trên đám mây điểm thật, PCA vs LDA, k-NN với quả cầu bán kính, **hoạt ảnh K-Means**, DBSCAN với quả cầu eps, **phân cấp Ward** (hoạt ảnh gộp cụm + dendrogram); tab **Không gian đặc trưng (4.2)**: chiếu pixel / LBP / LDA xuống 2D hoặc 3D bằng PCA, kernel PCA, t-SNE, UMAP, có hoạt ảnh biến hình từ PCA và bảng so sánh.
3. **Phân cụm**: K-Means / DBSCAN / phân cấp Ward (`Agglomerative` của nhóm) trên toàn bộ gallery, biểu đồ 3D, dendrogram và các độ đo.
4. **Giảm chiều & đánh giá**: eigenfaces, fisherfaces (cả dạng bề mặt 3D), tái tạo ảnh, accuracy theo số chiều.
5. **Phân tích mô hình**: so sánh 4 luồng, thêm FaceNet nếu đã cài (bảng + biểu đồ radar), ma trận nhầm lẫn và P/R/F1 từng người, phân tích người quen / người lạ (d', FAR, FRR, EER, ROC), scree PCA/LDA, bề mặt 3D accuracy theo (số chiều, k), độ đo K-Means theo K.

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
App tự tìm khuôn mặt ở mọi vị trí và kích thước (kể cả mặt cao khoảng 40 px hay ảnh 1600 × 1200), chọn đúng mặt, rồi dời / co giãn / xoay khung cho khớp ảnh ORL. Nếu chọn nhầm, mở *Ứng viên khuôn mặt* để chọn mặt khác, hoặc tắt *Tự động* để chỉnh tay. `python app/train_models.py` học sẵn bộ tìm mặt vào `models/facefind.pkl`; không có file này thì app tự học lúc mở (vài giây).

## Mắt · mũi · miệng và pipeline
Trang ① có sơ đồ pipeline (ảnh thật + thời gian đo) và tab **👁 Mắt·mũi·miệng**. Sơ đồ gồm:

- **Tổng quan**: 3 nguồn → tìm mặt → căn chỉnh → tiền xử lý → 4 luồng (+ FaceNet) → 2 bộ phân lớp → kết quả; ô viền đỏ là đường đi của ảnh đang xem.
- **A. Nguồn → khuôn mặt**, khác nhau theo nguồn. Webcam / tải lên: ảnh vào → ứng viên (MB-LBP / Haar / eigenface) → chọn mặt (LDA mặt/không mặt + DFFS) → căn chỉnh (không gian mặt hoặc `align_face` theo hai mắt) → khuôn mặt đã cắt. Chỉnh tay: khung tay → cắt. ORL: bỏ qua dò mặt (ô nét đứt).
- **B. Tiền xử lý**: xám → 92×112 → cân bằng histogram (kèm bước phụ mắt·mũi·miệng).
- **C–G. Từng luồng**, chọn "Luồng đang chọn" hoặc "Cả N luồng": LBP (mã uniform → lưới 7×7 → histogram từng ô → vector 2891); PCA (duỗi pixel → trừ mặt trung bình → eigenface → chiếu z → ảnh tái tạo); LDA (duỗi pixel → PCA 150 → fisherface → chiếu LDA); LBP + PCA (LBP → histogram nối → trừ trung bình → chiếu PCA); FaceNet (ảnh chưa cân bằng → đệm vuông 160×160 → chuẩn hoá → InceptionResnetV1 → embedding 512). Mỗi luồng kết thúc bằng so khớp gallery (5 ảnh gần nhất) và kết quả riêng, có ghi đúng / sai / người lạ. Bộ phát hiện học một lần khi mở app (2–3 giây). Hướng dẫn chi tiết và giới hạn: mục 3.4–3.5 của PDF hướng dẫn chung.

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

## Phần nhóm chưa cài
Hiện mọi lớp trong `src/` đã được cài (SVM tuyến tính, DBSCAN, Agglomerative Ward, Kernel PCA), nên app dùng được mọi lựa chọn.
Cơ chế dự phòng vẫn giữ: nếu một lớp trong `src/` ném `NotImplementedError`, app hiện cảnh báo chỉ đúng chỗ cần cài thay vì sập.
Nếu `LinearSVM` có thêm `decision_function(X)`, bước B6 sẽ hiện điểm số của 5 lớp cao nhất.

## Lưu ý webcam
- `st.camera_input` chụp từng ảnh (không phải video liên tục); mỗi lần chụp toàn bộ các bước được tính lại.
- Phát hiện mặt cần file `haarcascade_frontalface_default.xml`. OpenCV 4.x có sẵn; nếu bản OpenCV của bạn không kèm, chép file này vào thư mục `app/`. Không có file thì app dùng khung giữa ảnh và cho chỉnh tay.
- Khuôn mặt chụp từ webcam khác ORL (ánh sáng, nền, độ phân giải) nên khoảng cách thường lớn → hay bị báo "người lạ". Đó là hành vi đúng. Đăng ký 3–5 ảnh của mình để thấy hệ thống nhận ra.