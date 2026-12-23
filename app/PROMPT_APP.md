# Prompt: Web app trực quan hoá mô hình (bản 3D)

> Dùng prompt này khi nhờ AI (hoặc tự làm) để xây lại / mở rộng phần `app/`. Ghi rõ trong báo cáo phần nào AI hỗ trợ.

## Vai trò và phạm vi
Bạn là trợ lý xây web app Streamlit cho đồ án "Nhận dạng khuôn mặt với LBP, PCA, LDA và phân cụm" (tập ORL, 40 người × 10 ảnh).
**Chỉ sửa thư mục `app/`.** Không sửa `src/`, `notebooks/`, `scripts/`.

## Nguồn mô hình
- Mọi mô hình và phép tính lấy từ code nhóm đã hoàn thành trong `src/` (tiền xử lý, LBP, PCA, LDA/Fisherfaces, k-NN, LinearSVM, K-Means, DBSCAN, metrics). App **không cài lại thuật toán**.
- Phần nào nhóm chưa cài (ném `NotImplementedError`) thì app hiện cảnh báo, ghi rõ lớp/hàm cần hoàn thiện, và các phần khác vẫn chạy.
- Mô hình huấn luyện một lần (`python app/train_models.py` → `models/bank.pkl`), app nạp lại khi khởi động.

## Yêu cầu chính
1. **Trích đặc trưng trực tiếp khi có khuôn mặt.** Nguồn ảnh: webcam (chụp), tải ảnh lên, hoặc ảnh giữ lại của ORL. Phát hiện khuôn mặt (Haar cascade nếu có, nếu không thì khung cắt chỉnh tay), rồi hiển thị **từng bước** cho chính khuôn mặt đó:
   - B1 Phát hiện và cắt mặt (vẽ khung).
   - B2 Tiền xử lý: xám → resize 92×112 → cân bằng histogram; histogram + CDF trước/sau; **bề mặt cường độ 3D** trước/sau.
   - B3 LBP: chọn một pixel, xem **lân cận 3×3 dạng cột 3D**, ngưỡng, chuỗi bit, mã thập phân và nhãn uniform; ảnh mã LBP; **histogram lưới 3D** (ô × bin × tần suất).
   - B4 PCA: ảnh trừ mặt trung bình, hệ số chiếu lên các eigenface, tái tạo tăng dần theo k, **eigenface dạng bề mặt 3D**, **vị trí khuôn mặt trong không gian PC1–PC2–PC3** giữa gallery.
   - B5 LDA: vị trí trong không gian Fisher 3D.
   - B6 Phân lớp: k-NN (đường nối tới k láng giềng trong 3D, bảng khoảng cách) hoặc SVM tuyến tính; ngưỡng "người lạ" để không gán bừa danh tính cho khuôn mặt không có trong gallery.
   - B7 Phân cụm: khuôn mặt rơi vào cụm K-Means nào; với DBSCAN là điểm lõi / biên / nhiễu.
   - Cho phép **đăng ký khuôn mặt** của thành viên nhóm (chụp vài ảnh, đặt tên) vào gallery trong phiên làm việc để demo nhận dạng chính mình.
2. **Mô hình vận hành từng bước bằng hình 3D** (xoay, phóng to được):
   - PCA: đám mây điểm thật (3 pixel của ảnh khuôn mặt) → trừ trung bình → các trục chính → chiếu xuống mặt phẳng → chiếu xuống đường thẳng.
   - PCA vs LDA: cùng một nhóm người trong không gian 3D của mỗi phương pháp để thấy LDA gom lớp chặt hơn.
   - k-NN: điểm truy vấn, quả cầu bán kính tới láng giềng thứ k.
   - K-Means: **hoạt ảnh** từng vòng lặp (gán nhãn → dời tâm) bằng nút Play và thanh trượt.
   - DBSCAN: điểm lõi / biên / nhiễu và **quả cầu eps** quanh một điểm được chọn.
3. **Phân cụm** và **Đánh giá** (accuracy theo số chiều, tái tạo ảnh) giữ lại, đổi biểu đồ cụm sang 3D.

## Kỹ thuật
- Streamlit + Plotly (đồ thị 3D tương tác). Tách 3 lớp:
  - `app/pipeline.py`: các hàm "ghi vết" từng bước, chỉ gọi `src/`, không phụ thuộc giao diện.
  - `app/figures3d.py`: dựng hình Plotly dưới dạng dict thuần (kiểm thử được không cần Plotly).
  - `app/app.py`: chỉ giao diện.
- Có `app/test_pipeline.py` chạy bằng Python thường.
- Văn bản giao diện tiếng Việt, thuật ngữ tiếng Anh trong ngoặc khi cần. Mỗi bước có 1–3 câu giải thích công thức.

## Bổ sung: quan sát vận hành trong không gian + hiệu ứng mượt
- Mọi hình 3D có nút **🔄 Xoay 360°** (camera bay vòng quanh) và giữ nguyên góc nhìn khi kéo thanh trượt.
- Plotly không tự nội suy chuyển động 3D, nên tự sinh khung trung gian với easing smoothstep, có nút ▶ Phát / ⏸ Dừng / ⏮ Về đầu và thanh trượt để dừng ở bất kỳ thời điểm nào:
  - PCA 5 bước nối liền (điểm trượt về gốc, trục chính mọc ra, điểm rơi xuống mặt phẳng rồi xuống đường thẳng).
  - Biến hình liên tục PCA → LDA (cùng thang đo) để thấy các lớp co cụm.
  - k-NN: quả cầu lớn dần, điểm bị chạm sáng lên, nối tới láng giềng khi gặp.
  - K-Means: tia gán điểm → tâm, tâm trượt mượt về trung bình cụm, đổi màu khi gán lại.
  - DBSCAN: quả cầu eps trượt qua các điểm lõi, "nuốt" dần điểm vào cụm, cuối cùng lộ ra nhiễu.
  - Trên khuôn mặt thật: địa hình ảnh biến hình khi cân bằng histogram; cửa sổ 3×3 quét ảnh để sinh ảnh mã LBP; vector LBP được nối dần từng ô; khuôn mặt hiện dần từ mặt trung bình khi cộng eigenface; khuôn mặt "bay" vào không gian PCA/LDA theo đúng các hệ số z1, z2, z3 rồi nối tới láng giềng.
- Hiệu ứng mờ dần khi hình / tab mới xuất hiện (CSS). Có công tắc tắt hoạt ảnh cho máy yếu.
- Mọi số liệu trong hoạt ảnh lấy từ kết quả của src/; phần hoạt ảnh chỉ nội suy để hiển thị (`app/animations.py`).

## Bổ sung: thông số phân tích
- Mỗi bước trên trang trích đặc trưng hiện thông số định lượng (entropy, tương phản, tỉ lệ uniform, phương sai giữ lại, PSNR, DFFS, tỉ số Fisher, độ tin cậy, thời gian xử lý).
- Trang "Phân tích mô hình": so sánh 4 luồng (accuracy, P/R/F1, thời gian, d', EER), ma trận nhầm lẫn tương tác, P/R/F1 từng người, cặp hay nhầm, phân bố genuine/impostor, FAR/FRR/EER/ROC, scree PCA/LDA, bề mặt 3D accuracy theo (số chiều, k), độ đo K-Means theo K.
- Phân tích người quen / người lạ dùng cặp (ảnh giữ lại, ảnh gallery) để không lạc quan giả tạo với LDA.

## Bổ sung: phát hiện mắt · mũi · miệng và pipeline có ảnh thật
> **Prompt.** Chỉ sửa `app/`. Khi người dùng đưa vào một khuôn mặt (webcam hoặc tải ảnh lên):
> 1. **Phát hiện mắt trái, mắt phải, mũi, miệng** bằng chính mô hình của đồ án, không dùng mô hình landmark tải sẵn: học PCA riêng cho từng bộ phận (eigen-eye / eigen-nose / eigen-mouth, dùng `src.pca.PCA`) từ gallery ORL bằng tự căn chỉnh (không cần nhãn vị trí); chấm điểm cửa sổ bằng DFFS/ρ + DIFS; chọn tổ hợp 4 vị trí bằng ràng buộc hình học (Mahalanobis so với bố cục học từ gallery). Nếu OpenCV có `haarcascade_eye.xml` thì vẽ thêm để so sánh.
> 2. **Vẽ khung 4 bộ phận** lên ảnh gốc và ảnh đã tiền xử lý; hiện hình học khuôn mặt (khoảng cách hai mắt, góc nghiêng, tỉ lệ, độ lệch trục giữa).
> 3. **Hiện đặc trưng trích từ từng bộ phận** bằng các mô hình của đồ án: histogram LBP uniform của vùng (`src.lbp`), hệ số eigen-part, ảnh tái tạo từ eigen-part, bản đồ điểm 3D, 5 ảnh gallery giống nhất theo vùng (k-NN Chi-square của `src`), danh tính đoán được khi chỉ dùng vùng đó, và accuracy trên ảnh giữ lại khi chỉ dùng từng bộ phận.
> 4. **Sơ đồ pipeline có ảnh thật**: ảnh vào → cắt mặt → tiền xử lý → mắt·mũi·miệng → mã LBP → PCA → vector đặc trưng → kết quả, mỗi ô kèm thời gian đo được, hiện lần lượt.
> 5. **Thêm phần hướng dẫn sử dụng app vào PDF hướng dẫn chung** của nhóm: cài và chạy (Windows), kiến trúc, từng trang, phương pháp phát hiện bộ phận và giới hạn, đăng ký khuôn mặt, xử lý lỗi thường gặp, kịch bản quay video.
> Nói rõ giới hạn: ORL không có nhãn vị trí nên chưa đo được sai số định vị bằng pixel.

## Bổ sung: tìm đúng khuôn mặt và mắt·mũi·miệng trên ảnh bất kỳ
> **Prompt.** Chỉ sửa `app/`. Ảnh tải lên hoặc chụp webcam không phải lúc nào cũng đúng khung: mặt có thể nhỏ, nằm lệch, hơi nghiêng, ảnh có thể rất lớn hoặc có nền phức tạp. Hãy làm cho phần phát hiện khuôn mặt và mắt·mũi·miệng đúng trong các trường hợp đó:
> 1. **Tìm ứng viên ở mọi vị trí và kích thước** (image pyramid), không phụ thuộc file Haar của OpenCV: dùng bộ phát hiện MB-LBP có sẵn trong scikit-image (đã có trong requirements), Haar nếu máy có, và tự quét bằng eigenface nhỏ (PCA của `src`) làm dự phòng. Ảnh lớn thì thu nhỏ để quét nhưng vẫn trả toạ độ theo ảnh gốc; xoay ảnh điện thoại theo EXIF.
> 2. **Chọn đúng khuôn mặt** trong các ứng viên bằng mô hình của đồ án: LDA (`src.lda`) phân biệt mặt / không phải mặt trên LBP (`src.lbp`), cộng số lần bộ phát hiện bắt được và độ hợp lý của mắt·mũi·miệng.
> 3. **Căn chỉnh** khung (dời, co giãn, xoay) cho khớp không gian mặt: cực tiểu DFFS của PCA đồ án; chọn cách căn chỉnh bằng thí nghiệm có kiểm soát chứ không đoán.
> 4. **Mắt·mũi·miệng** tìm trên khuôn mặt đã căn chỉnh; sửa lỗi mắt dính lên lông mày.
> 5. Giao diện: hiện các ứng viên để người dùng **chọn mặt khác** khi app chọn nhầm, cảnh báo khi mặt quá nhỏ, giữ chế độ chỉnh tay; tab B1 giải thích và hiện số liệu từng bước.
> 6. **Đo** trên ảnh thử có đáp án (mặt ORL giữ lại dán lên nền lạ, đủ cỡ, lệch, nghiêng) và so với cách cũ cùng giới hạn "khung hoàn hảo"; nêu rõ giới hạn.

## Bổ sung: không gian đặc trưng (mục 4.2) trong app
> **Prompt.** Chỉ sửa `app/`. Thêm vào trang "Mô hình vận hành (3D)" một tab trực quan hoá không gian đặc trưng: chọn đặc trưng (pixel → PCA, LBP → PCA, LDA), phương pháp chiếu (PCA, kernel PCA của `src/kernel_pca.py`, t-SNE của scikit-learn, UMAP của umap-learn), 2D hoặc 3D, số người và tham số (γ, perplexity, n_neighbors). Học không gian trên những người không được vẽ (như notebook 07). Hiện 1-NN trong không gian chiếu, trustworthiness, tỉ số tách lớp, thời gian; hoạt ảnh biến hình từ PCA (xoay Procrustes cho cùng hướng); bảng so sánh mọi đặc trưng × phương pháp. Phần chưa cài / thiếu gói thì cảnh báo, không làm app dừng.
