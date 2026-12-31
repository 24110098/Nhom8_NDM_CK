"""Web app trực quan hoá đồ án nhận dạng khuôn mặt (bản 3D).

Chạy từ thư mục gốc dự án:
    pip install -r requirements.txt          # cần streamlit, plotly, opencv-python
    python app/train_models.py               # một lần, tạo models/bank.pkl
    streamlit run app/app.py

File này CHỈ lo giao diện:
    app/services.py   : nạp/huấn luyện mô hình (Bank), trích đặc trưng, phân cụm
    app/pipeline.py   : ghi vết từng bước của mô hình (gọi code nhóm trong src/)
    app/figures3d.py  : dựng hình 3D Plotly
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis as A              # noqa: E402
import animations as an          # noqa: E402
import embedding as EM            # noqa: E402
import facefind as FF             # noqa: E402
import figures3d as f3           # noqa: E402
import flow as FL                # noqa: E402
import parts as PT               # noqa: E402
import pipeline as pl            # noqa: E402
import pipeline_flow as PF       # noqa: E402
import services as sv            # noqa: E402
from src import metrics, viz     # noqa: E402

st.set_page_config(page_title="Nhận dạng khuôn mặt: LBP, PCA, LDA (3D)", layout="wide", page_icon="🧑")

# Hiệu ứng chuyển cảnh: hình, ảnh và tab mới hiện ra mờ dần thay vì bật lên đột ngột.
st.markdown("""
<style>
@keyframes fadeUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
[data-testid="stPlotlyChart"], [data-testid="stImage"], [data-testid="stMetric"],
[data-baseweb="tab-panel"] { animation: fadeUp .45s ease-out both; }
[data-baseweb="tab"] { transition: color .25s ease, background-color .25s ease; }
.stSlider [role="slider"] { transition: left .12s ease-out; }
</style>
""", unsafe_allow_html=True)

NOT_DONE = {
    "SVM tuyến tính": "lớp LinearSVM trong src/classifiers.py",
    "DBSCAN": "lớp DBSCAN trong src/clustering.py",
    sv.WARD: "lớp Agglomerative trong src/clustering.py",
    "Kernel PCA": "lớp KernelPCA trong src/kernel_pca.py (mục 4.2)",
}


# ================================================================ cache
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_bank():
    bank = sv.load_or_build()        # chưa có file, hoặc file của bản app cũ, thì huấn luyện tại chỗ rồi lưu
    if sv.FACENET in sv.STREAMS:
        sv.gallery_features(bank, sv.FACENET)   # bank.pkl tạo khi chưa cài torch: tính bổ sung một lần
    return bank


def tuned_bank(classifier="k-NN"):
    """Bank của phần nhận dạng: siêu tham số do validation chọn cho bộ phân lớp này (notebook 04)."""
    return sv.tuned(get_bank(), classifier)


@st.cache_resource(show_spinner="Đang học eigen-eye / eigen-nose / eigen-mouth từ gallery (một lần, vài giây)...")
def get_parts():
    return PT.train(get_bank())


@st.cache_resource(show_spinner="Đang chuẩn bị bộ tìm khuôn mặt (lần đầu khoảng 10 giây, sau đó nạp từ models/facefind.pkl)...")
def get_finder():
    return FF.load_or_train(get_bank())


@st.cache_data(show_spinner="Đang tìm và căn chỉnh khuôn mặt...", max_entries=16)
def cached_find(img, align_mode, pick, fixed_iod=False):
    """align_mode: "dffs" (không gian mặt), "eyes" (thêm align_face theo hai mắt) hoặc "none"."""
    region = FF.find(get_finder(), get_bank(), get_parts(), img, do_align=align_mode != "none", pick=pick)
    if region is not None and align_mode == "eyes":
        region = FF.align_by_eyes(get_bank(), get_parts(), img, region, fixed_iod=fixed_iod)
    return region


ALIGN_MODES = {"dffs": "Không gian mặt (DFFS)", "eyes": "Theo hai mắt (align_face)", "none": "Không căn chỉnh"}


@st.cache_data(show_spinner="Đang chuẩn bị đặc trưng (học không gian trên những người không được vẽ)...")
def cached_em_features(n_show):
    return EM.features(get_bank(), n_show)


@st.cache_data(show_spinner="Đang chiếu xuống không gian thấp chiều...", max_entries=64)
def cached_embed(n_show, feat, method, dims, param):
    F, _, _ = cached_em_features(n_show)
    return EM.embed(F[feat], method, dims, param)


@st.cache_data(show_spinner="Đang so sánh mọi đặc trưng × phương pháp...")
def cached_em_compare(n_show, dims):
    F, labels, _ = cached_em_features(n_show)
    return EM.compare(F, labels, dims)


@st.cache_data(show_spinner="Đang hiệu chỉnh ngưỡng người lạ...")
def cached_threshold(classifier, stream, k_dim):
    return pl.calibrate_threshold(tuned_bank(classifier), stream, k_dim)


@st.cache_data(show_spinner="Đang phân cụm...")
def cached_cluster(stream, method, n_clusters, k_dim, eps=None, min_samples=4):
    return sv.cluster(get_bank(), stream, method, n_clusters, k_dim, eps=eps, min_samples=min_samples)


@st.cache_data(show_spinner=False)
def cached_kdistance(stream, k_dim, min_samples):
    return sv.kdistance_curve(get_bank(), stream, k_dim, min_samples)


@st.cache_data(show_spinner="Đang chạy K-Means từng vòng...")
def cached_kmeans_history(n_people, n_clusters, seed):
    keep, _ = pl.people_subset(get_bank(), n_people)
    X = get_bank().gallery["PCA"][keep, :3]
    return X, pl.kmeans_history(X, n_clusters, seed=seed)


@st.cache_data(show_spinner="Đang so sánh 4 luồng đặc trưng...")
def cached_compare(k_nn):
    return A.compare_streams(tuned_bank(), k_nn)


@st.cache_data(show_spinner="Đang đánh giá trên ảnh giữ lại...")
def cached_report(stream, k_dim, k_nn):
    return A.holdout_report(tuned_bank(), stream, k_dim, k_nn)


@st.cache_data(show_spinner="Đang tính khoảng cách mọi cặp ảnh...")
def cached_gi(stream, k_dim):
    return A.genuine_impostor(tuned_bank(), stream, k_dim)


@st.cache_data(show_spinner="Đang quét số chiều × k...")
def cached_surface(stream):
    dims = (3, 5, 10, 15, 20, 30, 39) if stream == "LDA" else (5, 10, 20, 30, 50, 75, 100, 150, 200)
    return A.accuracy_surface(tuned_bank(), stream, dims)


@st.cache_data(show_spinner="Đang phân cụm với nhiều K...")
def cached_kmeans_vs_k(stream, k_dim, method="K-Means"):
    return A.kmeans_vs_k(get_bank(), stream, k_dim, (10, 20, 30, 40, 50, 60, 80), method)


@st.cache_data(show_spinner=False)
def cached_dffs(k):
    return A.gallery_dffs(get_bank(), k)


@st.cache_data(show_spinner=False)
def cached_accuracy_curve(stream, ks):
    return sv.accuracy_vs_dim(get_bank(), stream, list(ks))


# ================================================================ tiện ích giao diện
def anim_on():
    return st.session_state.get("anim", True)


def plot(fig_dict, key=None):
    """Vẽ hình Plotly (dict) với chiều rộng theo khung; tương thích Streamlit cũ và mới.

    - Mọi hình 3D có thêm nút 🔄 Xoay 360° để quan sát không gian từ mọi phía.
    - uirevision giữ nguyên góc nhìn / mức phóng to khi kéo thanh trượt (Streamlit vẽ lại hình),
      nên thao tác liền mạch, không bị giật về góc mặc định.
    """
    fig_dict = an.add_orbit(fig_dict) if anim_on() else fig_dict
    fig_dict["layout"]["uirevision"] = key or "giu-goc-nhin"
    for k in list(fig_dict["layout"]):
        if k.startswith("scene"):
            fig_dict["layout"][k]["uirevision"] = key or "giu-goc-nhin"
    fig_dict["layout"].setdefault("transition", {"duration": 400, "easing": "cubic-in-out"})
    fig = go.Figure(fig_dict)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def not_done(name):
    st.warning(f"**{name}** chưa được cài. Hãy hoàn thiện {NOT_DONE.get(name, 'phần tương ứng trong src/')}, "
               "rồi chạy lại `python app/train_models.py` nếu cần.")


def explain(text):
    st.markdown(f"<div style='font-size:0.92rem;color:#555'>{text}</div>", unsafe_allow_html=True)


def draw_box(img, box, color=(232, 17, 45)):
    """Vẽ khung mặt: box là (x, y, w, h) hoặc kết quả FaceResult (khung có thể nghiêng)."""
    im = Image.fromarray(np.asarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    wd = max(2, im.width // 150)
    if hasattr(box, "quad"):
        pts = [tuple(float(v) for v in q) for q in box.quad]
        d.line(pts + [pts[0]], fill=color, width=wd)
        d.line(pts[:2], fill=(255, 215, 0), width=wd + 1)      # cạnh trên (đỉnh đầu) màu vàng để thấy hướng mặt
    else:
        x, y, w, h = box
        d.rectangle([x, y, x + w, y + h], outline=color, width=wd)
    return np.asarray(im)


def draw_face_polys(img, region, rects, width):
    """Vẽ các khung (x, y, w, h, màu) trên khung mặt 92 x 112 sang ảnh gốc qua phép biến đổi của region."""
    im = Image.fromarray(np.asarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y, w, h, c in rects:
        pts = region.affine.to_orig([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        pts = [tuple(float(v) for v in q) for q in pts]
        d.line(pts + [pts[0]], fill=tuple(c), width=width)
    return np.asarray(im)


def enlarge(img, scale=3):
    """Phóng ảnh nhỏ bằng nearest để thấy rõ pixel (ảnh mã LBP)."""
    # Chỉ lặp theo hàng và cột (trục 0, 1); KHÔNG đụng tới trục kênh màu của ảnh RGB.
    return np.repeat(np.repeat(np.asarray(img), scale, axis=0), scale, axis=1)


def dim_slider(area, bank, stream, low, key):
    """Thanh trượt số chiều, mặc định là giá trị validation đã chọn. None nếu luồng không giảm chiều."""
    top = sv.max_dim(bank, stream)
    if top is None:
        return None
    return area.slider("Số chiều giữ lại", low, int(top), sv.default_params(bank, stream)["k_dim"], key=f"{key}_{stream}")


def sidebar_settings():
    st.sidebar.subheader("Cấu hình mô hình")
    stream = st.sidebar.selectbox("Luồng đặc trưng", sv.STREAMS, format_func=sv.STREAM_NAMES.get, index=1)
    classifier = st.sidebar.selectbox("Bộ phân lớp", sv.CLASSIFIERS)
    bank = tuned_bank(classifier)
    k_dim = dim_slider(st.sidebar, bank, stream, 3, f"sb_dim_{classifier}")
    k_nn = (st.sidebar.select_slider("k của k-NN", [1, 3, 5], sv.default_params(bank, stream)["k"], key=f"sb_k_{stream}")
            if classifier == "k-NN" else 1)
    st.sidebar.caption("FaceNet không huấn luyện lại nên dùng tham số cố định." if stream == sv.FACENET else
                       f"Validation chọn (notebook 04): {sv.default_params(bank, stream)['text']}.")
    return {"stream": stream, "k_dim": k_dim, "classifier": classifier, "k_nn": k_nn}


# ================================================================ Trang 1
def get_input_face(bank):
    """Đọc ảnh từ webcam / tải lên / ORL. Trả về (ảnh gốc, vùng mặt FaceResult, cách tìm, nhãn thật hoặc None)."""
    src = st.radio("Nguồn khuôn mặt", ["📷 Webcam", "🖼️ Tải ảnh lên", "🗂️ Ảnh ORL giữ lại"], horizontal=True)
    # Ghi lại nguồn để sơ đồ pipeline vẽ đúng nhánh (webcam / tải lên / ORL).
    st.session_state["live_source"] = "orl" if src.startswith("🗂️") else "webcam" if src.startswith("📷") else "upload"
    if src.startswith("🗂️"):
        i = st.slider("Chọn ảnh giữ lại (chưa dùng khi huấn luyện)", 0, len(bank.y_test) - 1, 0)
        img = bank.images_raw_test[i]
        return img, FF.manual(img, (0, 0, img.shape[1], img.shape[0])), "ảnh ORL đã cắt sẵn", int(bank.y_test[i])
    if src.startswith("📷"):
        shot = st.camera_input("Nhìn thẳng vào camera rồi bấm chụp")
    else:
        shot = st.file_uploader("Ảnh có khuôn mặt (chính diện; mặt nhỏ, lệch khung, hơi nghiêng đều được)",
                                type=["png", "jpg", "jpeg", "bmp", "pgm", "webp"])
    if shot is None:
        st.info("Chụp hoặc tải một ảnh để xem toàn bộ quá trình trích đặc trưng.")
        return None
    pil = Image.open(shot)
    try:                                                  # ảnh điện thoại: xoay đúng chiều theo EXIF
        from PIL import ImageOps
        pil = ImageOps.exif_transpose(pil)
    except Exception:
        pass
    img = np.asarray(pil.convert("RGB"))
    c1, c2 = st.columns([1, 1])
    auto = c1.toggle("Tự động tìm và căn chỉnh khuôn mặt", value=True, key="ff_auto",
                     help="Tìm mặt ở mọi vị trí và kích thước, chọn đúng mặt bằng LDA + PCA của đồ án, rồi "
                          "xoay / co giãn / dời khung cho khớp không gian mặt. Tắt để tự chỉnh khung bằng tay.")
    if auto:
        align_mode = c2.radio("Căn chỉnh", list(ALIGN_MODES), format_func=ALIGN_MODES.get, horizontal=True,
                              key="ff_align_mode",
                              help="Không gian mặt: dò xoay / co giãn / dời khung cho DFFS của PCA nhỏ nhất. "
                                   "Theo hai mắt: dò mắt rồi gọi src.preprocess.align_face của nhóm (xoay quanh trung điểm "
                                   "hai mắt, co giãn rồi đặt mắt trái ở desired_left_eye; app quy đổi sang "
                                   "hai mắt cách nhau 31.5 px ở độ cao 49.5 px như ảnh ORL).")
        import hashlib
        h = hashlib.md5(img.tobytes()).hexdigest()[:12]           # lựa chọn ứng viên gắn với TỪNG ảnh
        saved = st.session_state.get("ff_pick")
        pick = saved[1] if saved and saved[0] == h else None
        fixed_iod = False
        if align_mode == "eyes":
            fixed_iod = st.toggle("Ép khoảng cách hai mắt = 31.5 px (chuẩn ORL)", value=False, key="ff_fixed_iod",
                                  help="Tắt (nên dùng): chỉ sửa góc nghiêng, giữ tỉ lệ như căn không gian mặt. "
                                       "Bật: đúng định nghĩa align_face; nhưng gallery ORL không căn theo mắt "
                                       "(khoảng cách hai mắt 17–51 px) nên nhận dạng thường kém hơn.")
        region = cached_find(img, align_mode, pick, fixed_iod)
        if region is None:
            st.warning("Không tìm thấy khuôn mặt nào. Hãy tắt tự động và chỉnh khung bằng tay.")
            auto = False
        else:
            cands = region.candidates
            close = len(cands) > 1 and cands[1]["score"] - cands[0]["score"] < 1.0
            with st.expander(f"Ứng viên khuôn mặt ({len(cands)}): nếu app chọn nhầm, chọn mặt khác ở đây",
                             expanded=close):
                show = cands[:8]
                cols = st.columns(len(show))
                for k, (col, c) in enumerate(zip(cols, show)):
                    tag = f"#{k + 1} · điểm {c['score']:.1f}" + (f" · {c['hits']} lần bắt" if c.get("hits") else "")
                    col.image(c["thumb"], caption=tag, width=80)
                picked = min(region.info["picked"], len(show) - 1)
                choice = st.radio("Dùng ứng viên", list(range(len(show))), index=picked,
                                  format_func=lambda k: f"#{k + 1}", horizontal=True, key=f"ff_pick_radio_{h}")
                if choice != picked:
                    st.session_state["ff_pick"] = (h, int(choice))
                    st.rerun()
                if close:
                    st.caption("Hai ứng viên đầu có điểm gần nhau: hãy kiểm tra app đã chọn đúng khuôn mặt chưa.")
            fh = region.info["face_height_px"]
            if fh < 50:
                st.warning(f"Khuôn mặt chỉ cao khoảng {fh:.0f} px trên ảnh gốc (phải phóng {region.info['zoom']:.1f}×): "
                           "chi tiết mắt, mũi, miệng bị mất nên nhận dạng kém tin cậy. Nên dùng ảnh mặt to hơn.")
            al = region.info.get("align", {})
            if al.get("method") == "align_face" and not al.get("accepted"):
                st.warning(f"Không căn theo hai mắt được: {al.get('reason')}. Đang dùng kết quả căn bằng không gian mặt.")
            tag = (" + căn theo hai mắt" if al.get("method") == "align_face" and al.get("accepted")
                   else " + căn chỉnh" if region.aligned else "")
            return img, region, region.how + tag, None
    st.session_state.pop("ff_pick", None)
    ih, iw = img.shape[:2]
    box0 = pl.default_box(img.shape)
    with st.expander("Chỉnh khung cắt khuôn mặt", expanded=True):
        c1, c2, c3 = st.columns(3)
        hh = c3.slider("Chiều cao khung", 40, ih, int(box0[3]))
        ww = min(int(hh * pl.ASPECT), iw)
        x = c1.slider("Lề trái", 0, max(iw - ww, 0), min(int(box0[0]), max(iw - ww, 0)))
        y = c2.slider("Lề trên", 0, max(ih - hh, 0), min(int(box0[1]), max(ih - hh, 0)))
    return img, FF.manual(img, (x, y, ww, hh)), "chỉnh tay", None


def page_parts(bank, pb, img, box, face, pre, x, found, feats, res, t_parts):
    """Tab phát hiện mắt, mũi, miệng và đặc trưng của từng bộ phận."""
    explain("Phát hiện bằng <b>eigenfeatures</b>: PCA của đồ án (src.pca) học riêng không gian <i>eigen-eye</i>, "
            "<i>eigen-nose</i>, <i>eigen-mouth</i> từ 320 ảnh gallery. Mỗi cửa sổ trong vùng tìm kiếm được chấm "
            "điểm = DFFS/ρ + DIFS (xa không gian bộ phận + bất thường bên trong không gian). Sau đó chọn tổ hợp "
            "4 vị trí có tổng điểm + độ lệch hình học (Mahalanobis so với bố cục học từ gallery) nhỏ nhất. Cuối cùng, "
            "độ cao của hai mắt được tinh chỉnh bằng <b>chiếu tích phân</b>: trong dải dọc quanh mắt, lông mày và mắt "
            "đều là dải tối, mắt là dải tối <i>thấp hơn</i>. Mặt đã được căn chỉnh ở bước B1 nên bố cục chuẩn đáng tin.")
    c1, c2, c3 = st.columns([3, 2, 2])
    th = max(2, img.shape[1] // 200)
    marked = draw_face_polys(draw_box(img, box), box, [(*found[n]["box"], PT.COLORS[n]) for n in PT.PARTS], th)
    eyes = PT.haar_eyes(pre["gray"])
    if eyes:                                         # toạ độ Haar trên ảnh mặt đã cắt -> khung 92 x 112 -> ảnh gốc
        sy, sx = 112 / pre["gray"].shape[0], 92 / pre["gray"].shape[1]
        marked = draw_face_polys(marked, box, [(ex * sx, ey * sy, ew * sx, eh * sy, (255, 255, 255))
                                               for ex, ey, ew, eh in eyes], th)
    c1.image(marked, caption="Trên ảnh gốc" + (" (trắng: mắt theo Haar của OpenCV)" if eyes else ""), width=380)
    c2.image(FL.draw_boxes(enlarge(x, 3), [(*[v * 3 for v in found[n]["box"]], PT.COLORS[n]) for n in PT.PARTS], 2),
             caption="Trên ảnh đã tiền xử lý 92×112", width=230)
    with c3:
        for n in PT.PARTS:
            col = "#%02x%02x%02x" % PT.COLORS[n]
            st.markdown(f"<span style='color:{col};font-weight:700'>■ {n}</span> tại {found[n]['center']}, "
                        f"tin cậy {found[n]['confidence'] * 100:.0f}%", unsafe_allow_html=True)
        st.caption(f"Phát hiện mất {t_parts:.1f} ms. Mô hình học trong {pb.train_seconds:.1f} s. "
                   f"Độ lệch hình học (Mahalanobis²) = {found['_shape_cost']:.1f}.")
        if eyes is None:
            st.caption("Không có haarcascade_eye.xml nên không so sánh với Haar. Mũi và miệng thì OpenCV không có sẵn "
                       "bộ phát hiện, nên app dùng eigen-part cho cả 4.")

    geo = PT.geometry(found, scale=1.0 / box.affine.scale)
    m = st.columns(5)
    m[0].metric("Khoảng cách hai mắt", f"{geo['iod']:.1f} px", f"{geo['iod_px_goc']:.0f} px trên ảnh gốc", delta_color="off")
    m[1].metric("Góc nghiêng đầu (roll)", f"{geo['roll']:+.1f}°", help="Góc của đường nối hai mắt so với phương ngang.")
    ref = PT.gallery_ratio(pb)
    m[2].metric("Mắt–miệng / hai mắt", f"{geo['ratio']:.2f}", f"{geo['ratio'] - ref:+.2f} so với TB gallery",
                delta_color="off", help=f"Tỉ lệ khuôn mặt; trung bình trên gallery ORL là {ref:.2f}.")
    m[3].metric("Mũi lệch trục giữa", f"{geo['nose_offset'] * 100:+.0f}%",
                help="Lệch theo phương ngang so với điểm giữa hai mắt, tính theo % khoảng cách hai mắt. "
                     "Lệch nhiều = mặt quay sang bên (yaw).")
    m[4].metric("Miệng lệch trục giữa", f"{geo['mouth_offset'] * 100:+.0f}%")

    st.markdown("#### Đặc trưng trích từ từng bộ phận")
    rows = []
    for n in PT.PARTS:
        f = feats[n]
        rows.append({"Bộ phận": n, "Vị trí (x, y)": str(found[n]["center"]),
                     "Tin cậy": f"{found[n]['confidence'] * 100:.0f}%",
                     "DFFS": round(found[n]["dffs"], 4), "DIFS": round(found[n]["difs"], 2),
                     "Hệ số eigen-part (3 đầu)": ", ".join(f"{v:+.2f}" for v in f["coeffs"][:3]),
                     "Mẫu uniform": f"{f['uniform_ratio'] * 100:.0f}%",
                     "Chỉ dùng vùng này → đoán": f"Người {f['pred'] + 1}"})
    st.dataframe(rows, hide_index=True)
    if res is not None:
        agree = [n for n in PT.PARTS if f"Người {feats[n]['pred'] + 1}" == res["pred"]]
        st.caption(f"Kết quả trên cả khuôn mặt: **{res['pred']}**. Số bộ phận tự đoán trùng: {len(agree)}/4"
                   + (f" ({', '.join(agree)})." if agree else "."))

    sel = st.radio("Xem chi tiết bộ phận", list(PT.PARTS), horizontal=True, key="part_sel")
    f, r = feats[sel], found[sel]
    c1, c2 = st.columns([3, 2])
    with c1:
        plot(f3.part_score_surface(r, sel, r.get("alone")), key="pt_surf")
    with c2:
        st.markdown("**Vùng cắt → chuẩn hoá → tái tạo từ eigen-part**")
        a, b, c = st.columns(3)
        pn = f["patch_norm"]
        a.image(enlarge(np.asarray(r["patch"], np.uint8), 3), caption="vùng cắt", width=90)
        b.image(enlarge((pn - pn.min()) / (np.ptp(pn) + 1e-9), 3), caption="chuẩn hoá", width=90, clamp=True)
        rc = f["recon"]
        c.image(enlarge((rc - rc.min()) / (np.ptp(rc) + 1e-9), 3), caption=f"tái tạo ({PT.N_COMPONENTS} thành phần)",
                width=90, clamp=True)
        model = PT.PARTS[sel]["model"]
        comps, ratios = PT.eigenparts(pb, model, 6)
        st.markdown(f"**6 eigen-{'eye' if model == 'mắt' else 'nose' if model == 'mũi' else 'mouth'} đầu tiên**")
        cols = st.columns(6)
        for col, cimg, rr in zip(cols, comps, ratios):
            col.image(enlarge((cimg - cimg.min()) / (np.ptp(cimg) + 1e-9), 2), caption=f"{rr * 100:.0f}%", width=55,
                      clamp=True)
        st.markdown("**5 ảnh gallery giống vùng này nhất** (LBP vùng, Chi-square)")
        cols = st.columns(5)
        for col, j, d in zip(cols, f["neighbors"], f["distances"]):
            col.image(bank.images_raw_train[j], width=60, caption=f"N{pb.y[j] + 1}\n{d:.2f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Histogram LBP của 4 bộ phận**")
        plot(f3.part_hists(feats), key="pt_hist")
    with c2:
        st.markdown("**Nhận dạng chỉ bằng một bộ phận** (80 ảnh giữ lại, 1-NN Chi-square)")
        plot(f3.part_accuracy_bars(pb.holdout_acc), key="pt_acc")
        acc = pb.holdout_acc
        singles = [acc[n] for n in PT.PARTS]
        st.caption(f"Mỗi bộ phận riêng lẻ nhận đúng {min(singles) * 100:.0f}–{max(singles) * 100:.0f}%; ghép 4 vùng được "
                   f"{acc['cả 4 bộ phận'] * 100:.0f}%, vẫn thấp hơn LBP trên cả khuôn mặt (xem trang ⑤): phần còn lại "
                   "của khuôn mặt (trán, má, cằm, đường viền) cũng mang thông tin danh tính. Histogram vùng mắt lấy "
                   "cả lông mày (24×22): chỉ lấy mắt thì ghép 4 vùng chỉ còn khoảng 49%, vì lông mày mang nhiều "
                   "thông tin danh tính.")
    plot(f3.part_geometry_3d(found, x), key="pt_geo3d")
    st.caption("Giới hạn: ORL không có nhãn vị trí mắt, mũi, miệng nên chưa đo được sai số định vị bằng pixel. "
               "Kính lóa sáng, mặt quay ngang hoặc ánh sáng lệch vẫn có thể làm khung mắt lệch vài pixel. "
               "Bước B1 đã căn chỉnh khuôn mặt về khung kiểu ORL nên phần lớn trường hợp mặt nhỏ, lệch khung "
               "hoặc hơi nghiêng đều được đưa về đúng bố cục trước khi tìm bộ phận.")


def page_detect(bank, img, region, how, face):
    """Tab B1: tìm khuôn mặt nhiều tỉ lệ, xác minh, căn chỉnh."""
    explain("<b>1. Tìm ứng viên ở mọi vị trí và kích thước</b> (image pyramid): bộ phát hiện MB-LBP có sẵn trong "
            "scikit-image (cùng họ đặc trưng LBP với đồ án), Haar của OpenCV nếu có; dự phòng: tự quét bằng eigenface "
            "nhỏ 23×28. <b>2. Xác minh</b>: cắt từng ứng viên về 92×112 rồi chấm bằng <b>LDA mặt / không phải mặt</b> "
            "(src.lda trên LBP lưới 4×4) và số lần cascade bắt được. <b>3. Căn chỉnh</b>: dò dời / co giãn / xoay "
            "khung để DFFS của PCA đồ án nhỏ nhất, tức khuôn mặt khớp không gian mặt ORL nhất.")
    info = region.info
    if not info:
        c1, c2 = st.columns(2)
        c1.image(draw_box(img, region), caption=f"Khung khuôn mặt ({how})", width=360)
        c2.image(face, caption=f"Vùng cắt {face.shape[1]}×{face.shape[0]}", width=220)
        return
    m = st.columns(5)
    m[0].metric("Ứng viên", info["n_candidates"], region.how, delta_color="off")
    m[1].metric("Cỡ mặt trên ảnh gốc", f"{info['face_height_px']:.0f} px", f"phóng {info['zoom']:.2f}×",
                delta_color="off")
    al = info.get("align", {})
    by_eyes = al.get("method") == "align_face" and al.get("accepted")
    m[2].metric("Góc nghiêng đã sửa" + (" (hai mắt)" if by_eyes else ""),
                f"{al.get('roll', 0):+.1f}°" if region.aligned else "không căn",
                f"dời {al.get('shift_px', 0):.0f} px, co giãn {al.get('scale_change', 1):.2f}×" if region.aligned else None,
                delta_color="off")
    m[3].metric("Điểm LDA là mặt", f"{info['lda']:+.2f}", "> 0: giống mặt", delta_color="off")
    m[4].metric("Thời gian", f"{info['total_ms']:.0f} ms", f"quét {info['scan_ms']:.0f} ms", delta_color="off")
    c1, c2, c3 = st.columns([3, 1, 1])
    marked = draw_box(img, region)
    for k, c in enumerate(region.candidates[:8]):
        if k != info["picked"]:
            marked = draw_box(marked, c["box"], color=(120, 200, 120))
    c1.image(marked, caption="Đỏ: khuôn mặt chọn (cạnh vàng là đỉnh đầu); xanh: ứng viên khác", width=420)
    c2.image(region.candidates[info["picked"]]["thumb"], caption="Trước căn chỉnh", width=120)
    c3.image(face, caption="Sau căn chỉnh" if region.aligned else "Vùng cắt", width=120)
    if by_eyes:
        (lx, ly), (rx, ry) = al["eyes_orig"]
        rd = al.get("roll_dffs")
        st.caption(f"**align_face** (src/preprocess.py): mắt trên ảnh gốc ({lx:.0f}, {ly:.0f}) và ({rx:.0f}, {ry:.0f}) "
                   f"→ θ = {-al['roll']:+.1f}°; xoay quanh trung điểm hai mắt một góc −θ, co giãn để hai mắt cách nhau "
                   f"{al['eye_dist']:.1f} px ở độ cao {al['eye_y']:.1f} px"
                   + (" (chuẩn ORL)" if al["fixed_iod"] else " (giữ tỉ lệ của căn không gian mặt)")
                   + (f", tức desired_left_eye = ({al['desired_left_eye'][0]:.3f}, {al['desired_left_eye'][1]:.3f})"
                      if "desired_left_eye" in al else "")
                   + (f". Căn bằng không gian mặt cho góc {rd:+.1f}° để so sánh." if rd is not None else "."))
    rows = [{"#": k + 1, "Nguồn": c["source"], "Số lần bắt": c.get("hits") or "-",
             "Điểm (thấp = tốt)": round(c["score"], 2), "Khung (x, y, w, h)": ", ".join(str(int(v)) for v in c["box"]),
             "Được chọn": "✓" if k == info["picked"] else ""}
            for k, c in enumerate(region.candidates[:8])]
    st.dataframe(rows, hide_index=True)
    st.caption("Điểm = −8 × LDA + 0.5 × điểm mắt·mũi·miệng + 0.5 × hình học − 2 × ln(số lần bắt). Thử trên ảnh tổng hợp "
               "(mặt ORL giữ lại dán lên nền lạ, cao 40–440 px, nghiêng tới ±12°): tìm đúng mặt khoảng 95% số ảnh. "
               "Mặt quá nhỏ, nghiêng nhiều hoặc quay ngang vẫn có thể sai: hãy chọn ứng viên khác hoặc chỉnh tay.")


def page_live(bank, cfg):
    st.header("① Trích đặc trưng trực tiếp từ khuôn mặt")
    got = get_input_face(bank)
    if got is None:
        return
    img, box, how, true_label = got                # box: FaceResult (khung có thể nghiêng)
    face = box.face
    pre = pl.trace_preprocess(face)
    x = pre["equalized"]                       # ảnh 112x92 đã tiền xử lý: đầu vào của 4 luồng LBP / PCA / LDA / LBP+PCA
    x_in = pl.stream_input(pre, cfg["stream"])  # FaceNet: ảnh 112x92 CHƯA cân bằng histogram

    enrolled = st.session_state.setdefault("enrolled", [])
    stream, k_dim = cfg["stream"], cfg["k_dim"]
    thr = cached_threshold(cfg["classifier"], stream, k_dim)

    # ----------------------------------------------------------- kết quả tóm tắt
    try:
        res = pl.classify(bank, x_in, stream, cfg["classifier"], k_dim, cfg["k_nn"], n_show=5,
                          enrolled=enrolled, threshold=thr["threshold"])
    except NotImplementedError:
        res = None
    top = st.columns([1, 1, 1, 2])
    top[0].image(draw_box(img, box), caption=f"Ảnh vào (khung: {how})", width=170)
    top[1].image(face, caption="Khuôn mặt đã cắt", width=140)
    top[2].image(x, caption="Sau tiền xử lý 92×112", width=140)
    with top[3]:
        if res is None:
            not_done(cfg["classifier"])
        elif res["stranger"]:
            st.metric("Kết quả", "Người lạ")
            st.caption(f"Gần nhất là {res['names'][res['neighbors'][0]]} nhưng khoảng cách "
                       f"{res['distances'][0]:.3g} > ngưỡng {thr['threshold']:.3g}.")
        else:
            st.metric("Kết quả", res["pred"])
            if true_label is not None:
                ok = res["pred"] == f"Người {true_label + 1}"
                (st.success if ok else st.error)(f"{'Đúng' if ok else 'Sai'}: nhãn thật là người {true_label + 1}")
        with st.popover("➕ Đăng ký khuôn mặt này vào gallery"):
            name = st.text_input("Tên", key="enroll_name")
            if st.button("Thêm", disabled=not name):
                enrolled.append((name, x.copy(), pre["resized"].copy()))   # ảnh thứ 3 cho FaceNet
                st.toast(f"Đã thêm 1 ảnh của {name}. Nên thêm 3–5 ảnh với góc mặt khác nhau.")
                st.rerun()

    # ----------------------------------------------------------- mắt · mũi · miệng
    pb = get_parts()
    t0 = time.perf_counter()
    found = PT.detect(x, pb)
    t_parts = (time.perf_counter() - t0) * 1000
    feats = PT.part_features(x, found, pb)

    # ----------------------------------------------------------- bảng thông số tổng quan
    times = A.timed_steps(bank, face, stream, k_dim, cfg["classifier"], cfg["k_nn"], enrolled)

    # ----------------------------------------------------------- sơ đồ pipeline có ảnh thật
    with st.expander("🧭 Pipeline xử lý ảnh này: theo nguồn và theo luồng", expanded=True):
        source = st.session_state.get("live_source", "orl")
        all_label = f"Cả {len(sv.STREAMS)} luồng"
        view = st.radio("Chi tiết luồng", ["Luồng đang chọn", all_label], horizontal=True, key="flow_view",
                        help="Cùng khuôn mặt chạy song song qua mọi luồng (LBP, PCA, LDA, LBP + PCA"
                             + (", FaceNet" if sv.FACENET in sv.STREAMS else "") +
                             "), mỗi luồng có bước so khớp và kết quả riêng.")
        streams = [stream] if view == "Luồng đang chọn" else list(sv.STREAMS)
        st.markdown(PF.overview_html(source, how, box.aligned, streams, cfg["classifier"]), unsafe_allow_html=True)

        st.markdown(FL.section_html(f"A. Nguồn → khuôn mặt ({PF.SOURCES[source]})", PF.source_stages(img, box, how, source),
                                    note="ORL bỏ qua dò mặt và căn chỉnh" if source == "orl" else f"khung: {how}"),
                    unsafe_allow_html=True)

        part_boxes = [(*[v * 2 for v in found[n]["box"]], PT.COLORS[n]) for n in PT.PARTS]
        parts_stage = {"title": "(phụ) Mắt·mũi·miệng", "sub": "eigen-part + hình học; dùng cho căn theo mắt",
                       "img": FL.draw_boxes(enlarge(x, 2), part_boxes, 2), "ms": t_parts}
        pre_stages, _ = PF.preprocess_stages(face, extra=parts_stage)
        st.markdown(FL.section_html("B. Tiền xử lý", pre_stages, note="src.preprocess.preprocess_image"),
                    unsafe_allow_html=True)

        letters = "CDEFG"                          # đủ cho 5 luồng (thêm FaceNet)
        for n_s, s in enumerate(streams):
            p_s = sv.default_params(bank, s)               # luồng khác: số chiều và k do validation chọn
            k_s, kn_s = (k_dim, cfg["k_nn"]) if s == stream else (p_s["k_dim"], p_s["k"])
            stg, vec = PF.stream_stages(bank, pl.stream_input(pre, s), s, k_s)
            if s == stream:
                r_s, t_s = res, times[f"Phân lớp ({stream})"]
            else:
                try:
                    th_s = cached_threshold(cfg["classifier"], s, k_s)["threshold"]
                    t0 = time.perf_counter()
                    r_s = pl.classify(bank, pl.stream_input(pre, s), s, cfg["classifier"], k_s, kn_s,
                                      n_show=5, enrolled=enrolled, threshold=th_s)
                    t_s = (time.perf_counter() - t0) * 1000
                except NotImplementedError:
                    r_s, t_s = None, None
            stg += PF.classify_stages(r_s, cfg["classifier"], kn_s, t_s)
            ok = ""
            if r_s is not None and r_s["stranger"]:
                ok = " ⚠ bị coi là người lạ (vượt ngưỡng khoảng cách)"
            elif r_s is not None and true_label is not None:
                ok = " ✓ đúng" if r_s["pred"] == f"Người {true_label + 1}" else " ✗ sai"
            dims = vec.size
            st.markdown(FL.section_html(f"{letters[n_s]}. Luồng {sv.STREAM_NAMES[s]}{ok}", stg,
                                        note=f"{dims} chiều · {cfg['classifier']}"), unsafe_allow_html=True)
        st.caption("Vector đặc trưng vẽ thành mã vạch: mỗi cột là một chiều, màu theo giá trị. Ô viền nét đứt là bước "
                   "bị bỏ qua với nguồn này. Số đỏ là thời gian đo được trên máy này. Khi xem nhiều luồng, thanh trượt "
                   "chỉ đổi luồng đang chọn; các luồng khác dùng số chiều và k do validation chọn.")
    conf = A.confidence(res) if res is not None else None
    st.markdown("##### 📊 Thông số phân tích")
    m = st.columns(6)
    if conf is not None:
        m[0].metric("Độ tin cậy", f"{conf['confidence'] * 100:.1f}%",
                    help="1 − d1/d2: d1 = khoảng cách tới ảnh gần nhất, d2 = tới ảnh gần nhất của người khác.")
        m[1].metric("d1 (gần nhất)", f"{conf['d1']:.3g}", f"{conf['d1'] - thr['threshold']:+.3g} so với ngưỡng",
                    delta_color="inverse")
        m[2].metric("Ứng viên thứ hai", conf["runner_up"], f"d2 = {conf['d2']:.3g}", delta_color="off")
    m[3].metric("Ngưỡng người lạ", f"{thr['threshold']:.3g}", f"đúng {thr['balanced_accuracy'] * 100:.0f}% khi thử",
                delta_color="off")
    total = sum(v for v in times.values() if v == v)
    m[4].metric("Thời gian xử lý", f"{total:.1f} ms", f"≈ {1000 / max(total, 1e-9):.0f} khuôn mặt/giây", delta_color="off")
    dims_now = sv.gallery_features(bank, stream, k_dim).shape[1]
    m[5].metric("Số chiều đặc trưng", f"{dims_now}", f"nén {10304 / dims_now:.0f}× so với 10304 pixel"
                if dims_now and dims_now < 10304 else None, delta_color="off")

    tabs = st.tabs(["B1 Phát hiện", "B2 Tiền xử lý", "👁 Mắt·mũi·miệng", "B3 LBP", "B4 PCA", "B5 LDA",
                    "B6 Phân lớp", "B7 Phân cụm"])
    parts_tab, tabs = tabs[2], tabs[:2] + tabs[3:]          # giữ nguyên chỉ số các tab B3..B7 bên dưới

    # ----------------------------------------------------------- Mắt · mũi · miệng
    with parts_tab:
        page_parts(bank, pb, img, box, face, pre, x, found, feats, res, t_parts)

    # ----------------------------------------------------------- B1
    with tabs[0]:
        page_detect(bank, img, box, how, face)

    # ----------------------------------------------------------- B2
    with tabs[1]:
        explain("<b>xám</b>: Y = 0.299R + 0.587G + 0.114B → <b>resize</b> về 92×112 (song tuyến tính) → "
                "<b>cân bằng histogram</b>: s<sub>k</sub> = round((cdf(k) − cdf<sub>min</sub>) / (HW − cdf<sub>min</sub>) · 255), "
                "làm CDF gần tuyến tính, giảm ảnh hưởng ánh sáng. Xoay hình 3D: mỗi pixel là một độ cao.")
        c = st.columns(3)
        c[0].image(pre["gray"], caption="1. Xám", width=170)
        c[1].image(pre["resized"], caption="2. Resize 92×112", width=170)
        c[2].image(x, caption="3. Cân bằng histogram", width=170)
        if anim_on():
            st.caption("▶ Phát để xem địa hình ảnh biến đổi mượt từ trước sang sau cân bằng histogram.")
            plot(an.equalize_morph(pre["resized"], x), key="b2_morph")
        else:
            plot(f3.intensity_surfaces(pre["resized"], x), key="b2_surf")
        plot(f3.histogram_cdf(pre["hist_before"], pre["hist_after"], pre["cdf_before"], pre["cdf_after"]), key="b2_hist")
        sb, sa = A.image_stats(pre["resized"]), A.image_stats(x)
        st.markdown("**Thông số ảnh trước → sau cân bằng**")
        m = st.columns(5)
        m[0].metric("Entropy (bit)", f"{sa['entropy']:.2f}", f"{sa['entropy'] - sb['entropy']:+.2f}",
                    help="Lượng thông tin trung bình mỗi pixel; tối đa 8 bit.")
        m[1].metric("Tương phản RMS (σ)", f"{sa['std']:.1f}", f"{sa['std'] - sb['std']:+.1f}")
        m[2].metric("Dải động", f"{sa['min']}–{sa['max']}", f"{sa['range'] - sb['range']:+d} mức")
        m[3].metric("Độ sáng trung bình", f"{sa['mean']:.1f}", f"{sa['mean'] - sb['mean']:+.1f}", delta_color="off")
        m[4].metric("Số mức xám dùng", f"{sa['levels']}", f"{sa['levels'] - sb['levels']:+d}", delta_color="off")

    # ----------------------------------------------------------- B3
    with tabs[2]:
        explain("LBP(x<sub>c</sub>) = Σ<sub>p=0..7</sub> s(g<sub>p</sub> − g<sub>c</sub>)·2<sup>p</sup>, "
                "s(z) = 1 nếu z ≥ 0. Mẫu <b>uniform</b> (≤ 2 lần chuyển bit trên vòng tròn) có nhãn riêng 0..57, "
                "còn lại chung nhãn 58. Ảnh chia lưới, mỗi ô lấy histogram 59 bin rồi nối lại.")
        lb = pl.trace_lbp(x, sv.lbp_grid(bank, stream))
        c1, c2 = st.columns([1, 2])
        with c1:
            r = st.slider("Hàng pixel r", 1, x.shape[0] - 2, 40)
            cc = st.slider("Cột pixel c", 1, x.shape[1] - 2, 30)
            info = pl.lbp_pixel(x, r, cc)
            marked = np.stack([x] * 3, axis=-1).copy()
            marked[r - 1:r + 2, cc - 1:cc + 2] = [232, 17, 45]
            st.image(enlarge(marked, 2), caption="Pixel đang xét (đỏ)", width=200)
            bits = "".join(str(b) for b in info["bits"][::-1])
            st.markdown(
                f"Chuỗi bit (p = 7 → 0): `{bits}`  \n"
                f"Mã = Σ bit·2<sup>p</sup> = **{info['code']}**  \n"
                f"Số lần chuyển bit = {info['transitions']} → "
                f"{'**uniform**' if info['is_uniform'] else '**không uniform**'}, nhãn **{info['uniform_label']}**",
                unsafe_allow_html=True)
        with c2:
            plot(f3.lbp_neighborhood(info), key="b3_nb")
        st.markdown("**Ảnh mã LBP** (mỗi pixel thay bằng mã của nó)")
        g = st.columns(3)
        g[0].image(x, caption="Ảnh đã tiền xử lý", width=180)
        g[1].image(lb["codes_basic"], caption="Mã LBP cơ bản (0..255)", width=180)
        g[2].image((lb["codes_uniform"].astype(float) / 58 * 255).astype(np.uint8),
                   caption="Nhãn uniform (0..58)", width=180)
        if anim_on():
            st.markdown("**Cửa sổ 3×3 quét toàn ảnh** (▶ Phát)")
            plot(an.lbp_scan(x, lb["codes_uniform"]), key="b3_scan")
        gy, gx = lb["grid"]
        cell = st.slider("Chọn ô lưới để làm nổi bật", 0, gy * gx - 1, gy * gx // 2)
        c1, c2 = st.columns([2, 1])
        with c1:
            if anim_on():
                v1, v2 = st.tabs(["Dựng vector từng ô (hoạt ảnh)", "Ô đang chọn"])
                with v1:
                    plot(an.lbp_hist_build(lb["hists"], lb["grid"]), key="b3_build")
                with v2:
                    plot(f3.lbp_histogram_surface(lb["hists"], lb["grid"], highlight=cell), key="b3_hist3d")
            else:
                plot(f3.lbp_histogram_surface(lb["hists"], lb["grid"], highlight=cell), key="b3_hist3d")
        with c2:
            i, j = divmod(cell, gx)
            grid_img = np.stack([x] * 3, axis=-1).copy()
            ys, xs = lb["ys"] + 1, lb["xs"] + 1
            grid_img[ys[:-1].clip(0, x.shape[0] - 1), :] = [255, 255, 0]
            grid_img[:, xs[:-1].clip(0, x.shape[1] - 1)] = [255, 255, 0]
            grid_img[ys[i]:ys[i + 1], xs[j]:xs[j + 1], 0] = 255
            st.image(grid_img, caption=f"Lưới {gy}×{gx}, ô {cell} (đỏ)", width=200)
            plot(f3.lbp_cell_bars(lb["hists"][cell], cell), key="b3_cell")
        st.caption(f"Vector LBP của khuôn mặt: {gy}×{gx} ô × 59 bin = {lb['feature'].size} chiều.")
        ls = A.lbp_stats(lb)
        st.markdown("**Thông số đặc trưng LBP**")
        c1, c2 = st.columns([2, 1])
        with c1:
            m = st.columns(2)
            m[0].metric("Tỉ lệ mẫu uniform", f"{ls['uniform_ratio'] * 100:.1f}%",
                        help="Ojala và cộng sự (2002): ảnh tự nhiên thường có ~90% mẫu uniform, nên gom phần còn lại vào 1 bin.")
            m[1].metric("Entropy nhãn LBP", f"{ls['entropy']:.2f} bit", f"tối đa {np.log2(59):.2f}", delta_color="off")
            m = st.columns(2)
            m[0].metric("Số chiều vector", f"{ls['dims']}")
            m[1].metric("Phần tử khác 0", f"{ls['nonzero'] * 100:.1f}%", help="Vector LBP khá thưa.")
        with c2:
            plot(f3.pattern_pie(ls["top"], ls["uniform_ratio"]), key="b3_pie")

    # ----------------------------------------------------------- B4
    with tabs[3]:
        explain("z = Uᵀ(x − μ): trừ mặt trung bình μ rồi chiếu lên các eigenface u<sub>i</sub> (vector riêng của "
                "ma trận hiệp phương sai). Tái tạo x̂ = μ + Σ<sub>i≤k</sub> z<sub>i</sub>u<sub>i</sub>. "
                "Vị trí của bạn trong không gian PC1–PC3 hiện bên dưới, giữa 320 ảnh gallery.")
        tp = pl.trace_pca(bank, x, ks=(1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200))
        c = st.columns(3)
        c[0].image(x, caption="x", width=150)
        c[1].image(tp["mean"], caption="μ (mặt trung bình)", width=150, clamp=True)
        cen = tp["centered"]
        c[2].image((cen - cen.min()) / (np.ptp(cen) + 1e-9), caption="x − μ", width=150, clamp=True)
        plot(f3.coeff_bars(tp["coeffs"]), key="b4_coef")
        kk = k_dim if (stream in ("PCA",) and k_dim) else 50
        ps = A.pca_stats(bank, tp, kk)
        st.markdown(f"**Thông số PCA với k = {ps['k']}**")
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            plot(f3.gauge(ps["variance"], "Phương sai giữ lại", good=0.9), key="b4_gauge")
        with c2:
            st.metric("Sai số tái tạo MSE", f"{ps['mse']:.4f}")
            st.metric("PSNR", f"{ps['psnr']:.1f} dB", help="10·log10(1/MSE); càng cao ảnh tái tạo càng giống.")
            st.metric("Năng lượng ở 3 trục đầu", f"{ps['energy_top3'] * 100:.1f}%",
                      help="Tỉ lệ Σz² của 3 hệ số đầu: hình 3D thể hiện được bao nhiêu phần vị trí thật.")
        with c3:
            ref = cached_dffs(ps["k"])
            plot(f3.dffs_hist(ref, ps["dffs"]), key="b4_dffs")
            pct = float((ref < ps["dffs"]).mean() * 100)
            st.caption(f"DFFS = {ps['dffs']:.2f}, xa hơn {pct:.0f}% ảnh ORL thật. DFFS lớn nghĩa là khuôn mặt "
                       "khác nhiều so với dữ liệu huấn luyện (ánh sáng, góc chụp, nền), dễ nhận nhầm.")
        st.markdown("**Tái tạo tăng dần theo số eigenface k**")
        shown = {k: v for k, v in tp["recons"].items() if k in (1, 5, 20, 50, 100, 200)}
        cols = st.columns(len(shown))
        for col, (k, rimg) in zip(cols, shown.items()):
            col.image(rimg, caption=f"k={k}\nMSE={tp['errors'][k]:.4f}", width=105, clamp=True)
        if anim_on():
            st.caption("▶ Phát: khuôn mặt hiện dần từ mặt trung bình μ khi cộng thêm từng eigenface.")
            plot(an.pca_reconstruct(bank.pca.mean_, tp["recons"], tp["x"], bank.shape), key="b4_recon")
        c1, c2 = st.columns(2)
        with c1:
            ei = st.slider("Eigenface số", 1, 30, 1)
            plot(f3.eigen_surface(bank.pca.components_[ei - 1], bank.shape,
                                  f"Eigenface {ei}: {bank.pca.explained_variance_ratio_[ei - 1] * 100:.1f}% phương sai"),
                 key="b4_eig")
        with c2:
            G3, q3, E3 = pl.embed3d(bank, "PCA", x, pl.enrolled_images(enrolled))
            if anim_on():
                plot(an.face_journey(G3, bank.y_train, q3, [f"z{i + 1} = {v:.2f}" for i, v in enumerate(q3)],
                                     prefix="PC"), key="b4_journey")
                st.caption("Toạ độ của khuôn mặt chính là các hệ số z<sub>i</sub>: đi z1 theo PC1, z2 theo PC2, z3 theo PC3.",
                           unsafe_allow_html=True)
            else:
                plot(f3.space_3d(G3, bank.y_train, "PC", q3, E3=E3, enrolled_names=pl.enrolled_names(enrolled),
                                 title="Không gian PCA (3 trục đầu)"), key="b4_space")

    # ----------------------------------------------------------- B5
    with tabs[4]:
        explain("LDA tìm W cực đại |WᵀS<sub>B</sub>W| / |WᵀS<sub>W</sub>W|: các lớp xa nhau (S<sub>B</sub> lớn) "
                "và mỗi lớp co cụm (S<sub>W</sub> nhỏ). Vì S<sub>W</sub> suy biến khi số chiều ≫ số ảnh, "
                "Fisherfaces chiếu PCA trước rồi mới LDA; tối đa C − 1 = 39 chiều.")
        G3, q3, E3 = pl.embed3d(bank, "LDA", x, pl.enrolled_images(enrolled))
        c1, c2 = st.columns([2, 1])
        with c1:
            if anim_on():
                plot(an.face_journey(G3, bank.y_train, q3, [f"y{i + 1} = {v:.3f}" for i, v in enumerate(q3)],
                                     prefix="LD"), key="b5_journey")
            else:
                plot(f3.space_3d(G3, bank.y_train, "LD", q3, E3=E3, enrolled_names=pl.enrolled_names(enrolled),
                                 title="Không gian Fisher (LD1–LD3)"), key="b5_space")
        with c2:
            fi = st.slider("Fisherface số", 1, 20, 1)
            plot(f3.eigen_surface(bank.fisher.fisherfaces_[fi - 1], bank.shape, f"Fisherface {fi}"), key="b5_ff")
        lda = bank.fisher.lda_
        st.markdown("**Thông số LDA**")
        m = st.columns(4)
        m[0].metric("Tỉ số Fisher LD1", f"{lda.eigenvalues_[0]:.1f}",
                    help="Trị riêng tổng quát = tán xạ giữa lớp / trong lớp theo hướng đó.")
        m[1].metric("Phân biệt ở 3 trục đầu", f"{lda.explained_variance_ratio_[:3].sum() * 100:.1f}%")
        m[2].metric("Số chiều PCA trước LDA", f"{bank.fisher.pca_.n_components_}")
        m[3].metric("Số chiều LDA", f"{lda.scalings_.shape[1]}", "tối đa C − 1 = 39", delta_color="off")
        plot(f3.scree(lda.explained_variance_ratio_, "Tỉ lệ phân biệt theo từng hướng LDA", marks=(0.9,), n=39,
                      bar_name="tỉ lệ từng hướng"), key="b5_scree")

    # ----------------------------------------------------------- B6
    with tabs[5]:
        explain(f"Luồng <b>{sv.STREAM_NAMES[stream]}</b>, bộ phân lớp <b>{cfg['classifier']}</b>. "
                "k-NN gán nhãn theo đa số trong k ảnh gần nhất (khoảng cách Chi-square với LBP, cosine với "
                "FaceNet, Euclid với PCA/LDA). Nếu ảnh gần nhất vẫn xa hơn <b>ngưỡng người lạ</b> thì không gán danh tính.")
        if res is None:
            not_done(cfg["classifier"])
        else:
            G3, q3, E3 = pl.embed3d(bank, stream, x_in, pl.enrolled_images(enrolled, stream))
            space = "LD" if stream == "LDA" else "PC"
            if anim_on():
                plot(an.face_journey(G3, bank.y_train, q3, [f"toạ độ {i + 1} = {v:.3g}" for i, v in enumerate(q3)],
                                     neighbors=res["neighbors"], prefix=space), key="b6_journey")
            else:
                plot(f3.space_3d(G3, bank.y_train, space, q3, neighbors=res["neighbors"], E3=E3,
                                 enrolled_names=pl.enrolled_names(enrolled),
                                 title="Đường nối tới các láng giềng gần nhất (nét đậm = gần nhất)"), key="b6_space")
            if stream in ("LBP", "LBP + PCA"):
                st.caption("Hình 3D vẽ trong không gian LBP+PCA; khoảng cách để phân lớp tính trên đủ số chiều đã chọn.")
            elif stream == sv.FACENET:
                st.caption("Hình 3D: PCA 3 chiều của 320 embedding FaceNet gallery (chỉ để vẽ); khoảng cách cosine "
                           "để phân lớp tính trên đủ 512 chiều.")
            cols = st.columns(len(res["neighbors"]))
            for col, j, d in zip(cols, res["neighbors"], res["distances"]):
                col.image(res["thumbs"][j], width=105, caption=f"{res['names'][j]}\nd={d:.3g}")
            plot(f3.distance_bars([f"{i + 1}. {res['names'][j]}" for i, j in enumerate(res["neighbors"])],
                                  res["distances"], res["dist_label"], thr["threshold"]), key="b6_dist")
            c1, c2 = st.columns([1, 2])
            with c1:
                plot(f3.gauge(conf["confidence"], f"Độ tin cậy ({res['pred']})", good=0.15), key="b6_gauge")
                st.caption(f"d1/d2 = {conf['ratio']:.3f}. Gần 1: hai người gần như ngang nhau, dễ nhầm.")
            with c2:
                st.markdown("**Thời gian từng bước** (trung vị 3 lần đo)")
                plot(f3.timing_bars(times), key="b6_time")
            if res["scores"]:
                st.markdown("**Điểm số / phiếu bầu**: " +
                            ", ".join(f"{k}: {v:.3g}" if isinstance(v, float) else f"{k}: {v}"
                                      for k, v in res["scores"].items()))
            with st.expander("Ngưỡng người lạ được chọn thế nào?"):
                explain("Người quen = ảnh giữ lại đo tới gallery có đủ 40 người. Người lạ (mô phỏng) = bỏ hết ảnh "
                        "của chính người đó khỏi gallery rồi đo lại. Ngưỡng tách hai nhóm tốt nhất: "
                        f"<b>{thr['threshold']:.3g}</b> (độ chính xác cân bằng {thr['balanced_accuracy'] * 100:.1f}%).")
                plot(f3.threshold_hist(thr["known"], thr["unknown"], thr["threshold"]), key="b6_thr")

    # ----------------------------------------------------------- B7
    with tabs[6]:
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Thuật toán", sv.CLUSTERERS, key="b7_m")
        cstream = c2.selectbox("Luồng", ["PCA", "LBP + PCA", "LBP"] + ([sv.FACENET] if sv.FACENET in sv.STREAMS else []),
                               key="b7_s")
        kd = None if cstream in ("LBP", sv.FACENET) else 50
        xq = pl.stream_input(pre, cstream)
        # Phân cụm không dùng nhãn nên không chọn tham số bằng validation: dùng cấu hình cố định như notebook 06.
        fixed = get_bank()
        try:
            if method == "K-Means":
                K = c3.slider("K", 5, 60, 40, key="b7_k")
                out = pl.query_cluster(fixed, xq, cstream, kd, "K-Means", n_clusters=K)
                st.markdown(f"Khuôn mặt rơi vào **cụm {out['cluster']}** (tâm cụm gần nhất).")
            elif method == sv.WARD:
                K = c3.slider("Số cụm (cắt cây)", 5, 60, 40, key="b7_wk")
                out = pl.query_cluster(fixed, xq, cstream, kd, sv.WARD, n_clusters=K)
                st.markdown(f"Khuôn mặt được xếp vào **cụm {out['cluster']}**: thêm vào cụm này làm tổng bình "
                            f"phương trong cụm tăng ít nhất (Δ = n/(n+1)·‖q − μ‖² = {out['ward_cost']:.3g}).")
            else:
                ms = c3.slider("min_samples", 2, 8, 4, key="b7_ms")
                pct = st.slider("eps = phân vị thứ ... của đường k-distance", 5, 95, 70, step=5, key="b7_eps")
                eps = float(np.percentile(cached_kdistance(cstream, kd, ms), pct))
                out = pl.query_cluster(fixed, xq, cstream, kd, "DBSCAN", eps=eps, min_samples=ms)
                st.markdown(f"Trong bán kính eps = {out['eps']:.3g} có **{out['n_near']}** ảnh gallery → "
                            f"khuôn mặt là **{out['status']}**" +
                            (f" của **cụm {out['cluster']}**." if out["cluster"] >= 0 else "."))
        except NotImplementedError:
            not_done(method)
        else:
            mem = out["members"][:10]
            if len(mem):
                st.markdown("**Ảnh gallery cùng cụm / lân cận**")
                cols = st.columns(len(mem))
                for col, j in zip(cols, mem):
                    col.image(bank.images_raw_train[j], width=80, caption=f"người {bank.y_train[j] + 1}")
            Z3 = bank.gallery["PCA"][:, :3]
            q3 = pl.embed3d(bank, "PCA", x)[1]
            fig = f3.clusters_3d(Z3, out["labels"], bank.y_train, method)
            fig["data"].append({"type": "scatter3d", "mode": "markers", "x": [float(q3[0])], "y": [float(q3[1])],
                                "z": [float(q3[2])], "name": "khuôn mặt của bạn", "scene": "scene",
                                "marker": {"size": 10, "color": f3.QUERY, "symbol": "diamond"}})
            plot(fig, key="b7_fig")

    if enrolled:
        st.sidebar.markdown("**Đã đăng ký trong phiên:** " + ", ".join(sorted(set(pl.enrolled_names(enrolled)))) +
                            f" ({len(enrolled)} ảnh)")
        if st.sidebar.button("Xoá các khuôn mặt đã đăng ký"):
            st.session_state["enrolled"] = []
            st.rerun()


# ================================================================ Trang 2
def page_embedding(bank):
    """Tab "Không gian đặc trưng (4.2)": PCA, kernel PCA, t-SNE, UMAP trong 2D / 3D."""
    explain("Chiếu đặc trưng xuống 2 hoặc 3 chiều để <b>nhìn</b> xem các người có tách nhau không. PCA là chiếu "
            "tuyến tính; <b>kernel PCA</b> (src.kernel_pca, nhóm tự cài) là PCA trong không gian phi tuyến của kernel "
            "RBF; <b>t-SNE</b> (scikit-learn) và <b>UMAP</b> (umap-learn) cố giữ các điểm láng giềng ở gần nhau. "
            "Không gian được học trên những người <b>không</b> được vẽ, nên LDA không thấy nhãn của các điểm trên hình.")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 2])
    feat = c1.selectbox("Đặc trưng", EM.FEATURES, key="em_f")
    method = c2.selectbox("Phương pháp chiếu", EM.METHODS, index=2, key="em_m")
    dims = c3.radio("Số chiều", [3, 2], horizontal=True, key="em_d")
    n_show = c4.slider("Số người được vẽ", 5, 20, 12, key="em_n")
    param = None
    if method == "Kernel PCA":
        param = st.select_slider("γ = hệ số × trung vị bình phương khoảng cách", [0.1, 0.3, 1.0, 3.0, 10.0], 1.0,
                                 key="em_g", help="γ nhỏ: gần như PCA tuyến tính; γ lớn: mỗi điểm thành một cụm riêng.")
    elif method == "t-SNE":
        param = st.slider("perplexity (≈ số láng giềng hiệu dụng; với 10 ảnh/người nên 5–15)", 5, 30, 10, key="em_p")
    elif method == "UMAP":
        param = st.slider("n_neighbors", 5, 30, 10, key="em_u")
    F_all, labels, info = cached_em_features(n_show)
    F = F_all[feat]
    try:
        Z, inf = cached_embed(n_show, feat, method, dims, param)
    except NotImplementedError:
        not_done("Kernel PCA")
        return
    except ImportError:
        st.warning("Chưa cài gói **umap-learn**. Chạy `python -m pip install umap-learn` rồi khởi động lại app.")
        return
    m = st.columns(5)
    m[0].metric("1-NN trong không gian chiếu", f"{EM.nn_accuracy(Z, labels):.3f}",
                help="Ảnh gần nhất (không tính chính nó) có cùng người không. Cao = các người tách nhau.")
    m[1].metric("Trustworthiness (k = 5)", f"{EM.trust(F, Z):.3f}",
                help="Láng giềng trong hình có đúng là láng giềng trong không gian gốc không (1 = giữ hoàn toàn).")
    m[2].metric("Tách lớp (giữa / trong)", f"{EM.separation(Z, labels):.2f}")
    m[3].metric("Điểm vẽ", info["n_points"], f"không gian học trên {info['n_fit_people']} người khác", delta_color="off")
    extra = {"gamma": "γ = {:.3g}", "perplexity": "perplexity = {:.0f}", "n_neighbors": "n_neighbors = {}"}
    m[4].metric("Thời gian", f"{inf['seconds'] * 1000:.0f} ms",
                next((extra[k].format(inf[k]) for k in extra if k in inf), None), delta_color="off")
    title = f"{method} trên {feat} ({dims}D)"
    if anim_on() and method != "PCA":
        A, _ = cached_embed(n_show, feat, "PCA", dims, None)
        st.caption("▶ Phát: các điểm trượt từ bố cục PCA (tuyến tính) sang bố cục của " + method +
                   " (đã xoay cho cùng hướng để dễ so sánh).")
        plot(an.embedding_morph(A, Z, labels, "PCA", method), key="em_morph")
    else:
        plot(f3.embedding_fig(Z, labels, title), key="em_fig")
    st.caption("Lưu ý khi đọc t-SNE / UMAP: khoảng cách giữa các cụm và kích thước cụm không có ý nghĩa tuyệt đối; "
               "kết quả đổi theo seed và tham số; chỉ để nhìn, không dùng làm đặc trưng phân lớp.")
    if st.toggle("So sánh mọi đặc trưng × phương pháp (mất vài giây)", value=False, key="em_cmp"):
        rows = cached_em_compare(n_show, dims)
        st.dataframe(rows, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**1-NN trong không gian chiếu**")
            plot(f3.embedding_bars(rows, "1-NN"), key="em_b1")
        with c2:
            st.markdown("**Trustworthiness**")
            plot(f3.embedding_bars(rows, "Trustworthiness"), key="em_b2")


def page_models(bank):
    st.header("② Các mô hình vận hành từng bước (3D)")
    tabs = st.tabs(["PCA từng bước", "PCA vs LDA", "k-NN", "K-Means (hoạt ảnh)", "DBSCAN", "Phân cấp Ward",
                    "Không gian đặc trưng (4.2)"])

    with tabs[0]:
        explain("Để nhìn được, PCA chạy trên dữ liệu <b>thật nhưng chỉ 3 chiều</b>: cường độ của 3 pixel "
                "(mắt trái, mắt phải, miệng) trên ảnh của vài người. Trên ảnh đầy đủ, mọi bước y hệt nhưng "
                "trong 10304 chiều.")
        c1, c2 = st.columns([1, 3])
        n_people = c1.slider("Số người", 2, 15, 6, key="pca_np")
        toy = pl.pca_toy(bank, n_people=n_people)
        if anim_on():
            c1.markdown("Phương sai theo trục: " + ", ".join(
                f"PC{i + 1} = {r * 100:.1f}%" for i, r in enumerate(toy["ratio"])))
            c1.markdown("\n".join(f"- {k}" for k in an.PCA_KEYS))
            c1.caption("▶ Phát để xem 5 bước nối nhau; kéo thanh trượt để dừng ở bước bất kỳ; 🔄 để xoay.")
            with c2:
                plot(an.pca_steps(toy), key="pca_anim")
            step = None
        else:
            step = c1.radio("Bước", list(range(5)), format_func=lambda i: f3.PCA_STEPS[i], key="pca_step")
        if step is not None:
            c1.markdown("Phương sai theo trục: " + ", ".join(f"PC{i + 1} = {r * 100:.1f}%" for i, r in enumerate(toy["ratio"])))
            c1.caption(["Mỗi điểm là một ảnh; màu = người.", "Dời gốc toạ độ về trung bình μ.",
                        "Trục chính = vector riêng của ma trận hiệp phương sai, dài ∝ độ lệch chuẩn.",
                        "Giữ 2 trục: mỗi điểm thay bằng hình chiếu của nó, mất phần theo PC3.",
                        "Giữ 1 trục: chỉ còn toạ độ theo hướng biến thiên lớn nhất."][step])
            with c2:
                plot(f3.pca_toy(toy, step), key="pca_toy")

    with tabs[1]:
        n_people = st.slider("Số người", 3, 15, 8, key="pl_np")
        res = pl.pca_vs_lda(bank, n_people)
        explain("Cùng ảnh, cùng 3 chiều. PCA giữ hướng <b>biến thiên lớn</b> (thường là ánh sáng, tư thế) nên các "
                "người chồng lên nhau; LDA giữ hướng <b>tách lớp</b> nên mỗi người co thành một cụm. "
                "Tỉ số tán xạ giữa lớp / trong lớp càng lớn càng tách tốt.")
        if anim_on():
            st.caption("▶ Phát: các điểm trượt từ vị trí PCA sang vị trí LDA (cùng thang đo), "
                       f"tỉ số tán xạ tăng từ {res['PCA_ratio']:.2f} lên {res['LDA_ratio']:.2f}.")
            plot(an.pca_to_lda(res), key="pl_morph")
        plot(f3.pca_vs_lda(res), key="pl_fig")

    with tabs[2]:
        c1, c2, c3 = st.columns(3)
        n_people = c1.slider("Số người", 2, 15, 6, key="knn_np")
        k = c2.select_slider("k", [1, 3, 5, 7], 5, key="knn_k")
        res0 = pl.knn_3d(bank, n_people, 0, k)
        qi = c3.slider("Ảnh truy vấn", 0, res0["n_queries"] - 1, 0, key="knn_q")
        res = pl.knn_3d(bank, n_people, qi, k)
        explain("k-NN không học tham số: lưu toàn bộ gallery, khi có ảnh mới thì tìm k điểm gần nhất và bỏ phiếu. "
                "Quả cầu có bán kính bằng khoảng cách tới láng giềng thứ k. Ở đây k-NN chạy thẳng trên 3 trục PCA.")
        ok = res["pred"] == res["q_label"]
        (st.success if ok else st.error)(f"Dự đoán: người {res['pred'] + 1} | nhãn thật: người {res['q_label'] + 1}")
        plot(an.knn_grow(res) if anim_on() else f3.knn_sphere(res), key="knn_fig")

    with tabs[3]:
        c1, c2, c3 = st.columns(3)
        n_people = c1.slider("Số người (điểm = ảnh của họ trong PC1–PC3)", 3, 15, 10, key="km_np")
        K = c2.slider("K", 2, 15, 5, key="km_k", help="K nhỏ hơn số người thì tâm phải dời nhiều vòng hơn.")
        seed = c3.number_input("seed", 0, 999, 0, key="km_seed")
        X, hist = cached_kmeans_history(n_people, K, int(seed))
        explain("Lặp hai bước tới khi nhãn không đổi: (1) <b>gán</b> mỗi điểm về tâm gần nhất; (2) <b>dời tâm</b> "
                "về trung bình các điểm của nó. J = Σ‖x − μ<sub>c(x)</sub>‖² giảm sau mỗi vòng. "
                "Bấm ▶ Chạy hoặc kéo thanh Vòng.")
        plot(an.kmeans_smooth(X, hist) if anim_on() else f3.kmeans_animation(X, hist), key="km_fig")
        st.caption("J theo vòng: " + " → ".join(f"{h['inertia']:.3f}" for h in hist))

    with tabs[4]:
        c1, c2, c3 = st.columns(3)
        n_people = c1.slider("Số người", 3, 15, 6, key="db_np")
        keep, _ = pl.people_subset(bank, n_people)
        X = bank.gallery["PCA"][keep, :3]
        ms = c2.slider("min_samples", 2, 8, 4, key="db_ms")
        kd = np.sort(np.linalg.norm(X[:, None] - X[None], axis=-1), axis=1)[:, ms - 1]
        eps = c3.slider("eps", float(np.percentile(kd, 5)), float(kd.max()), float(np.median(kd)), key="db_eps")
        explain("Điểm <b>lõi</b>: có ≥ min_samples điểm (tính cả nó) trong quả cầu bán kính eps. Điểm <b>biên</b>: "
                "không lõi nhưng nằm trong quả cầu của một điểm lõi. Còn lại là <b>nhiễu</b>. Các điểm lõi chạm "
                "nhau nối thành một cụm, nên không cần chọn trước số cụm.")
        try:
            res = pl.dbscan_3d(X, eps, ms)
        except NotImplementedError:
            not_done("DBSCAN")
        else:
            n_cl = len(set(res["labels"]) - {-1})
            v1, v2 = st.tabs(["Lan cụm (hoạt ảnh)", "Xét từng điểm"]) if anim_on() else (None, st.container())
            if v1 is not None:
                with v1:
                    st.caption(f"**{n_cl}** cụm, **{(res['labels'] == -1).sum()}** điểm nhiễu. ▶ Phát: quả cầu eps "
                               "trượt qua các điểm lõi, nuốt dần các điểm vào cụm; điểm còn lại cuối cùng là nhiễu.")
                    plot(an.dbscan_expand(X, res["labels"], res["core"], eps), key="db_anim")
            with v2:
                sel = st.slider("Điểm đang xét", 0, len(X) - 1, 0, key="db_sel")
                fig, n_near = f3.dbscan_3d(X, res, sel, eps)
                st.markdown(f"**{n_cl}** cụm, **{(res['labels'] == -1).sum()}** điểm nhiễu. Điểm đang xét có "
                            f"**{n_near}** điểm trong quả cầu eps (cần ≥ {ms}) → **{res['kind'][sel]}**.")
                plot(fig, key="db_fig")

    with tabs[5]:
        c1, c2 = st.columns(2)
        n_people = c1.slider("Số người", 3, 15, 6, key="wd_np")
        keep, yk = pl.people_subset(bank, n_people)
        X = bank.gallery["PCA"][keep, :3]
        K = c2.slider("Dừng khi còn K cụm", 1, 15, min(n_people, 15), key="wd_k")
        explain("Bắt đầu mỗi điểm là một cụm. Mỗi bước <b>gộp hai cụm</b> làm tổng bình phương trong cụm tăng ít nhất: "
                "Δ(A, B) = n<sub>A</sub>n<sub>B</sub>/(n<sub>A</sub> + n<sub>B</sub>)·‖μ<sub>A</sub> − μ<sub>B</sub>‖². "
                "Sau khi gộp, khoảng cách tới các cụm khác cập nhật theo công thức Lance–Williams. Cây gộp "
                "(dendrogram) cắt ở độ cao nào thì ra bấy nhiêu cụm; không cần khởi tạo ngẫu nhiên.")
        try:
            res = pl.ward_3d(X, K)
        except NotImplementedError:
            not_done(sv.WARD)
        else:
            ari = metrics.adjusted_rand_index(yk, res["labels"])
            st.markdown(f"**{K}** cụm · ARI so với {n_people} người thật: **{ari:.3f}**")
            plot(an.ward_merge(X, res["merges"], K) if anim_on() else f3.ward_3d(X, res["labels"], res["merges"], K),
                 key="wd_fig")
            plot(f3.dendrogram(res["merges"], res["labels"], K, leaf_names=[f"người {c + 1}" for c in yk]),
                 key="wd_dendro")

    with tabs[6]:
        page_embedding(bank)


# ================================================================ Trang 3
def page_cluster(bank):
    st.header("③ Phân cụm toàn bộ gallery")
    c1, c2, c3 = st.columns(3)
    stream = c1.selectbox("Luồng đặc trưng", sv.STREAMS, format_func=sv.STREAM_NAMES.get, key="cl_s")
    method = c2.selectbox("Thuật toán", sv.CLUSTERERS, key="cl_m")
    eps, min_samples, n_clusters = None, 4, 40
    if method == "DBSCAN":
        min_samples = c3.slider("min_samples", 2, 8, 4)
    else:
        n_clusters = c3.slider("Số cụm K", 5, 80, 40, step=5)
    top = sv.max_dim(bank, stream)
    k_dim = None if top is None else st.slider("Số chiều giữ lại", 2, int(top), min(50, int(top)), key="cl_dim")
    if method == "DBSCAN":
        kd = cached_kdistance(stream, k_dim, min_samples)
        pct = st.slider("eps = phân vị thứ ... của đường k-distance", 5, 95, 60, step=5)
        eps = float(np.percentile(kd, pct))
        with st.expander("Đồ thị k-distance"):
            show_fig(viz.plot_k_distance(kd, min_samples, eps))
    if method == sv.WARD:
        st.caption("Phân cấp Ward (src.clustering.Agglomerative, nhóm tự cài) luôn dùng khoảng cách Euclid.")
    if stream == "LDA":
        st.warning("LDA học từ nhãn của chính các ảnh này nên phân cụm trên LDA là lạc quan quá mức.")
    try:
        out = cached_cluster(stream, method, n_clusters, k_dim, eps, min_samples)
    except NotImplementedError:
        not_done(method)
        return
    s = out["scores"]
    m = st.columns(5)
    m[0].metric("Số cụm", s["n_clusters"])
    m[1].metric("Silhouette", f"{s['silhouette']:.3f}")
    m[2].metric("Rand Index", f"{s['rand_index']:.3f}")
    m[3].metric("ARI", f"{s['adjusted_rand_index']:.3f}")
    m[4].metric("Purity", f"{s['purity']:.3f}")
    if method == "DBSCAN":
        st.caption(f"{s['noise_ratio'] * 100:.1f}% điểm là nhiễu.")
    plot(f3.clusters_3d(bank.gallery["PCA"][:, :3], out["labels"], bank.y_train, method), key="cl_fig")
    if "merges" in out:
        with st.expander("Dendrogram (cây gộp Ward, cắt ở đường đỏ)", expanded=True):
            plot(f3.dendrogram(out["merges"], out["labels"], n_clusters,
                               leaf_names=[f"người {c + 1}" for c in bank.y_train]), key="cl_dendro")
    ids = np.unique(out["labels"])
    chosen = st.multiselect("Xem ảnh trong cụm", [int(c) for c in ids], default=[int(c) for c in ids[:3]])
    if chosen:
        show_fig(viz.show_cluster_members(bank.images_raw_train, out["labels"], bank.y_train, chosen))


# ================================================================ Trang 4
def page_reduce(bank):
    st.header("④ Giảm chiều và đánh giá")
    t1, t2, t3 = st.tabs(["Eigenfaces / Fisherfaces", "Tái tạo ảnh", "Accuracy theo số chiều"])
    with t1:
        kind = st.radio("Hiển thị", ["Eigenfaces (PCA)", "Fisherfaces (LDA)"], horizontal=True)
        vectors, tag = ((bank.pca.components_, "PC") if kind.startswith("Eigen") else (bank.fisher.fisherfaces_, "LD"))
        n = st.slider("Số ảnh", 8, 32, 16, step=8)
        show_fig(viz.show_faces_grid(vectors[:n], bank.shape, titles=[f"{tag} {j + 1}" for j in range(n)]))
        j = st.slider("Xem dạng bề mặt 3D", 1, n, 1)
        plot(f3.eigen_surface(vectors[j - 1], bank.shape, f"{tag} {j}"), key="rd_surf")
    with t2:
        c1, c2 = st.columns([1, 2])
        i = c1.slider("Ảnh giữ lại", 0, len(bank.y_test) - 1, 0)
        k = c1.slider("Số eigenface k", 1, bank.pca.n_components_, 50)
        c1.metric("Phương sai giữ lại", f"{np.sum(bank.pca.explained_variance_ratio_[:k]) * 100:.1f}%")
        orig = bank.images_test[i] / 255.0
        rec = sv.reconstruct(bank, bank.images_test[i], k)
        a, b, c = c2.columns(3)
        a.image(orig, caption="Gốc", width=170, clamp=True)
        b.image(rec, caption=f"Tái tạo k={k}", width=170, clamp=True)
        c.image(np.abs(orig - rec), caption="Sai khác", width=170, clamp=True)
    with t3:
        curves = {"PCA": (5, 10, 20, 30, 50, 75, 100, 150, 200), "LDA": (2, 5, 10, 15, 20, 25, 30, 35, 39),
                  "LBP + PCA": (5, 10, 20, 30, 50, 75, 100, 150, 200)}
        data = []
        for s, ks in curves.items():
            xs, accs = cached_accuracy_curve(s, ks)
            data.append({"type": "scatter", "mode": "lines+markers", "x": xs, "y": accs, "name": sv.STREAM_NAMES[s]})
        plot({"data": data, "layout": {"height": 380, "xaxis": {"type": "log", "title": {"text": "số chiều (log)"}},
                                       "yaxis": {"title": {"text": "accuracy 1-NN, ảnh giữ lại"}}}}, key="rd_curve")
        st.caption("Một lần chia gallery / ảnh giữ lại để phản hồi nhanh; số liệu báo cáo lấy từ cross-validation 5 fold.")


# ================================================================ Trang 5
def page_analysis(bank):
    st.header("⑤ Phân tích mô hình")
    explain("Đánh giá trên 80 ảnh giữ lại (2 ảnh/người, không dùng khi huấn luyện) bằng k-NN và các độ đo "
            "của src/metrics.py. Lưới LBP, số chiều và k mặc định là giá trị validation đã chọn (notebook 04). "
            "Đây là MỘT lần chia để app phản hồi nhanh; số liệu chính thức của báo cáo "
            "lấy từ cross-validation 5 fold trong notebook.")
    t = st.tabs([f"So sánh {len(sv.STREAMS)} luồng", "Phân lớp chi tiết", "Người quen / người lạ", "Số chiều", "Phân cụm theo K"])

    with t[0]:
        auto = "validation chọn"
        k_nn = st.select_slider("k của k-NN", [auto, 1, 3, 5], auto, key="cmp_k")
        rows = cached_compare(None if k_nn == auto else k_nn)
        best = max(rows, key=lambda r: r["Accuracy"])
        fast = min(rows, key=lambda r: r["ms/ảnh"])
        m = st.columns(3)
        m[0].metric("Accuracy cao nhất", f"{best['Accuracy']:.3f}", best["Luồng"], delta_color="off")
        m[1].metric("Nhanh nhất", f"{fast['ms/ảnh']:.2f} ms/ảnh", fast["Luồng"], delta_color="off")
        sep = max(rows, key=lambda r: r["d'"])
        m[2].metric("Tách người quen / lạ tốt nhất", "d' = %.2f" % sep["d'"], sep["Luồng"], delta_color="off")
        st.dataframe([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
                     hide_index=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            plot(f3.radar(rows, ["Accuracy", "F1 macro", "Precision", "Recall", "d'", "EER", "ms/ảnh"]), key="cmp_radar")
            st.caption("Mỗi trục chuẩn hoá về 0–1, càng ra ngoài càng tốt (EER và ms/ảnh đã đảo chiều).")
        with c2:
            plot(f3.metric_bars(rows, "Accuracy"), key="cmp_acc")
            plot(f3.metric_bars(rows, "ms/ảnh", ".2f"), key="cmp_ms")

    with t[1]:
        c1, c2, c3 = st.columns(3)
        stream = c1.selectbox("Luồng", sv.STREAMS, format_func=sv.STREAM_NAMES.get, index=1, key="rp_s")
        k_dim = dim_slider(c2, bank, stream, 2, "rp_d")
        k_nn = c3.select_slider("k", [1, 3, 5], sv.default_params(bank, stream)["k"], key=f"rp_k_{stream}")
        rep = cached_report(stream, k_dim, k_nn)
        m = st.columns(6)
        for col, (name, key) in zip(m, (("Accuracy", "accuracy"), ("Precision macro", "precision"),
                                        ("Recall macro", "recall"), ("F1 macro", "f1"))):
            col.metric(name, f"{rep[key]:.3f}")
        m[4].metric("Số ảnh sai", f"{len(rep['wrong'])}/{len(bank.y_test)}")
        m[5].metric("Thời gian", f"{rep['ms_feature'] + rep['ms_classify']:.2f} ms/ảnh",
                    f"trích {rep['ms_feature']:.2f} + phân lớp {rep['ms_classify']:.2f}", delta_color="off")
        c1, c2 = st.columns([3, 2])
        with c1:
            plot(f3.confusion_heatmap(rep["confusion"]), key="rp_cm")
        with c2:
            st.markdown("**Các cặp hay bị nhầm**")
            if not rep["pairs"]:
                st.success("Không có ảnh nào bị nhầm.")
            for i, j, n in rep["pairs"][:5]:
                a, b, c = st.columns([1, 1, 2])
                a.image(bank.images_raw_train[bank.y_train == i][0], width=70, caption=f"thật: N{i + 1}")
                b.image(bank.images_raw_train[bank.y_train == j][0], width=70, caption=f"đoán: N{j + 1}")
                c.markdown(f"Nhầm **{n}** ảnh")
        st.markdown("**Precision / Recall / F1 của từng người**")
        plot(f3.per_class_bars(rep["per_class"]), key="rp_pc")
        worst = np.argsort(rep["per_class"]["f1"])[:5]
        st.caption("5 người khó nhận nhất (F1 thấp): " +
                   ", ".join(f"N{w + 1} ({rep['per_class']['f1'][w]:.2f})" for w in worst))
        if len(rep["wrong"]):
            st.markdown("**Các ảnh giữ lại bị nhận sai**")
            cols = st.columns(min(len(rep["wrong"]), 8))
            for col, w in zip(cols, rep["wrong"][:8]):
                col.image(bank.images_raw_test[w], width=80,
                          caption=f"N{bank.y_test[w] + 1} → N{rep['pred'][w] + 1}")

    with t[2]:
        c1, c2 = st.columns(2)
        stream = c1.selectbox("Luồng", sv.STREAMS, format_func=sv.STREAM_NAMES.get, index=1, key="gi_s")
        k_dim = dim_slider(c2, bank, stream, 2, "gi_d")
        gi = cached_gi(stream, k_dim)
        explain("Bài toán <b>xác minh</b>: hai ảnh có cùng một người không? Ghép mỗi ảnh giữ lại với mọi ảnh gallery, "
                "so khoảng cách giữa cặp cùng người (genuine) và khác người (impostor). <b>FAR</b>: tỉ lệ nhận nhầm người lạ; "
                "<b>FRR</b>: tỉ lệ từ chối nhầm người quen; <b>EER</b>: điểm FAR = FRR.")
        m = st.columns(4)
        m[0].metric("d' (độ tách)", f"{gi['d_prime']:.2f}", help="> 2 là tách tốt.")
        m[1].metric("EER", f"{gi['eer'] * 100:.2f}%")
        m[2].metric("Ngưỡng tại EER", f"{gi['eer_threshold']:.3g}")
        m[3].metric("Số cặp", f"{len(gi['genuine'])} / {len(gi['impostor'])}", "cùng người / khác người",
                    delta_color="off")
        plot(f3.genuine_impostor_hist(gi), key="gi_hist")
        c1, c2 = st.columns(2)
        with c1:
            plot(f3.far_frr(gi), key="gi_far")
        with c2:
            plot(f3.det_curve(gi), key="gi_roc")

    with t[3]:
        c1, c2 = st.columns(2)
        with c1:
            plot(f3.scree(bank.pca.explained_variance_ratio_, "PCA: phương sai theo thành phần", n=200), key="dim_pca")
            st.caption("Phương sai trong mỗi thành phần chỉ tính trên 200 thành phần mà bank giữ lại.")
        with c2:
            lda = bank.fisher.lda_
            plot(f3.scree(lda.explained_variance_ratio_, "LDA: tỉ lệ phân biệt theo hướng", marks=(0.9, 0.95), n=39,
                          bar_name="tỉ lệ từng hướng"), key="dim_lda")
        stream = st.selectbox("Luồng cho bề mặt accuracy 3D", ["PCA", "LDA", "LBP + PCA"], key="dim_s")
        surf = cached_surface(stream)
        plot(f3.accuracy_surface_3d(surf, stream), key="dim_surf")
        Z = np.asarray(surf["acc"])
        b = np.unravel_index(np.argmax(Z), Z.shape)
        st.caption(f"Cao nhất trên ảnh giữ lại: số chiều = {surf['dims'][b[1]]}, k = {surf['ks'][b[0]]}, "
                   f"accuracy = {Z[b]:.3f} (chỉ để khảo sát; app không dùng giá trị này mà dùng giá trị validation chọn). "
                   "Bề mặt thường phẳng dần khi số chiều tăng (bão hoà) và thấp đi khi k lớn (ít ảnh mỗi người).")

    with t[4]:
        c1, c2, c3 = st.columns(3)
        stream = c1.selectbox("Luồng", ["PCA", "LBP + PCA", "LBP"], key="kk_s")
        kmethod = c2.selectbox("Thuật toán", ["K-Means", sv.WARD], key="kk_m")
        k_dim = None if stream == "LBP" else c3.slider("Số chiều", 2, 200, 50, key="kk_d")
        rows = cached_kmeans_vs_k(stream, k_dim, kmethod)
        plot(f3.metrics_vs_k(rows, kmethod), key="kk_fig")
        bsil = max(rows, key=lambda r: r["silhouette"])
        bari = max(rows, key=lambda r: r["adjusted_rand_index"])
        m = st.columns(2)
        m[0].metric("K có silhouette cao nhất", bsil["K"], f"silhouette {bsil['silhouette']:.3f}", delta_color="off")
        m[1].metric("K có ARI cao nhất", bari["K"], f"ARI {bari['adjusted_rand_index']:.3f}", delta_color="off")
        st.caption("Silhouette không dùng nhãn nên chọn K được trong thực tế; ARI / purity cần nhãn thật nên chỉ để "
                   "đối chiếu. Purity luôn tăng khi K tăng, nên không dùng purity để chọn K.")


# ================================================================ điều hướng
PAGES = {
    "① Trích đặc trưng trực tiếp": page_live,
    "② Mô hình vận hành (3D)": page_models,
    "③ Phân cụm": page_cluster,
    "④ Giảm chiều & đánh giá": page_reduce,
    "⑤ Phân tích mô hình": page_analysis,
}


def main():
    bank = get_bank()
    st.sidebar.title("Đồ án 2: Nhận dạng khuôn mặt")
    page = st.sidebar.radio("Trang", list(PAGES))
    st.sidebar.toggle("✨ Hoạt ảnh mượt", value=True, key="anim",
                      help="Bật: các hình có nút ▶ Phát, chuyển động mượt và nút 🔄 Xoay 360°. "
                           "Tắt nếu máy chậm (hình tĩnh, nhẹ hơn).")
    cfg = sidebar_settings() if page.startswith("①") else None
    st.sidebar.caption(f"Gallery: {len(bank.y_train)} ảnh / {len(np.unique(bank.y_train))} người. "
                       f"Ảnh giữ lại: {len(bank.y_test)}. Mô hình lấy từ src/ (models/bank.pkl).")
    if page.startswith("①"):
        page_live(tuned_bank(cfg["classifier"]), cfg)
    elif page.startswith("⑤"):
        page_analysis(tuned_bank())                 # mọi bảng ở trang này dùng k-NN
    else:
        PAGES[page](bank)


main()