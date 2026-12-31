"""Dựng sơ đồ pipeline của trang ① theo NGUỒN ảnh và theo LUỒNG đặc trưng.

Ba phần, đều là dữ liệu thuần (list dict cho flow.flow_html), không phụ thuộc Streamlit:
    overview_html   : sơ đồ tổng quan 3 nguồn -> tìm mặt -> tiền xử lý -> 4 luồng (+ FaceNet) -> 2 bộ phân lớp,
                      tô sáng đường đi của ảnh đang xem.
    source_stages   : các bước từ ảnh vào tới khuôn mặt đã cắt; KHÁC NHAU theo nguồn
                      (webcam / tải lên: dò ứng viên -> chọn mặt -> căn chỉnh; ORL: bỏ qua; chỉnh tay).
    preprocess_stages, stream_stages, classify_stages : các bước chi tiết của tiền xử lý,
                      của từng luồng (LBP / PCA / LDA / LBP + PCA / FaceNet) và của bước so khớp.

Mọi phép tính gọi code của nhóm trong src/ (qua bank đã huấn luyện); ở đây chỉ đo thời gian
và giữ lại ảnh trung gian để vẽ.
"""
import time

import numpy as np
from PIL import Image, ImageDraw

import flow as FL
import services as sv
from src.lbp import grid_histogram, lbp_uniform
from src.preprocess import DEFAULT_SIZE, equalize_hist, flatten_images, resize, to_gray

SOURCES = {"webcam": "📷 Webcam", "upload": "🖼️ Tải ảnh lên", "orl": "🗂️ Ảnh ORL"}
SOURCE_NOTE = {
    "webcam": "st.camera_input chụp một khung hình",
    "upload": "ảnh tải lên, đã xoay đúng chiều theo EXIF",
    "orl": "ảnh ORL giữ lại, chưa dùng khi huấn luyện",
}


def _timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1000


def _norm01(a):
    a = np.asarray(a, float)
    lo, hi = a.min(), a.max()
    return (a - lo) / max(hi - lo, 1e-12)


def _poly(img, quads, width=None):
    """Vẽ các đa giác (list (4 điểm, màu)) lên ảnh."""
    im = Image.fromarray(np.asarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    wd = width or max(2, im.width // 150)
    for pts, color in quads:
        pts = [tuple(float(v) for v in p) for p in pts]
        d.line(pts + [pts[0]], fill=tuple(color), width=wd)
    return np.asarray(im)


def _box_pts(box):
    x, y, w, h = box
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def mosaic(vectors, shape, nrows=2, ncols=2):
    """Ghép vài eigenface / fisherface (mỗi hàng một vector pixel) thành một ảnh lưới."""
    tiles = [_norm01(v).reshape(shape) for v in np.asarray(vectors)[:nrows * ncols]]
    while len(tiles) < nrows * ncols:
        tiles.append(np.zeros(shape))
    rows = [np.concatenate(tiles[r * ncols:(r + 1) * ncols], axis=1) for r in range(nrows)]
    return np.concatenate(rows, axis=0)


def strip(thumbs, height=112):
    """Ghép các ảnh nhỏ (láng giềng gần nhất) thành một dải ngang."""
    ims = []
    for t in thumbs:
        a = np.asarray(t)
        if a.ndim == 3:
            a = to_gray(a)
        if a.dtype.kind == "f":
            a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        ims.append(np.asarray(Image.fromarray(a).resize((int(a.shape[1] * height / a.shape[0]), height))))
        ims.append(np.full((height, 4), 255, np.uint8))
    return np.concatenate(ims[:-1], axis=1) if ims else np.zeros((height, height), np.uint8)


# ================================================================ tổng quan
_OV_CSS = """
<style>
.ov {display:flex; align-items:center; gap:4px; flex-wrap:wrap; margin:2px 0 10px 0; font-size:.74rem;}
.ov .col {display:flex; flex-direction:column; gap:3px;}
.ov .col .h {font-size:.66rem; opacity:.6; text-align:center; text-transform:uppercase; letter-spacing:.04em;}
.ov .n {border:1px solid rgba(128,128,128,.35); border-radius:7px; padding:3px 7px; text-align:center;
  min-width:86px; opacity:.38; line-height:1.15;}
.ov .n.on {opacity:1; border:2px solid #e8112d; background:rgba(232,17,45,.07); font-weight:600;}
.ov .n.skip {border-style:dashed;}
.ov .a {opacity:.5; font-size:1.05rem;}
</style>
"""


def overview_html(source, how, aligned, streams, classifier):
    """Sơ đồ toàn bộ hệ thống; ô viền đỏ là đường đi của ảnh đang xem."""
    def node(text, on, skip=False):
        cls = "n" + (" on" if on else "") + (" skip" if skip else "")
        return f'<div class="{cls}">{text}</div>'

    manual = how == "chỉnh tay"
    cols = [
        ("Nguồn", [node(v, k == source) for k, v in SOURCES.items()]),
        ("Tìm mặt", [node("Dò ứng viên<br>MB-LBP · Haar · eigenface", source != "orl" and not manual),
                     node("Khung chỉnh tay", manual),
                     node("Bỏ qua (ORL đã cắt)", source == "orl", skip=True)]),
        ("Căn chỉnh", [node("DFFS / hai mắt", source != "orl" and aligned),
                       node("Không căn", source == "orl" or not aligned, skip=True)]),
        ("Tiền xử lý", [node("Xám → 92×112<br>→ cân bằng hist."
                             + ("<br>(FaceNet: bỏ cân bằng)" if sv.FACENET in sv.STREAMS else ""), True)]),
        ("Luồng", [node(sv.STREAM_NAMES[s].replace(": ", "<br>"), s in streams) for s in sv.STREAMS]),
        ("Phân lớp", [node(c, c == classifier) for c in sv.CLASSIFIERS]),
        ("Kết quả", [node("Danh tính /<br>người lạ", True)]),
    ]
    parts = [_OV_CSS, '<div class="ov">']
    for i, (h, nodes) in enumerate(cols):
        if i:
            parts.append('<div class="a">➜</div>')
        parts.append(f'<div class="col"><div class="h">{h}</div>{"".join(nodes)}</div>')
    parts.append("</div>")
    return "".join(parts)


# ================================================================ A. nguồn -> khuôn mặt
def source_stages(img, region, how, source):
    """Các bước từ ảnh vào tới khuôn mặt đã cắt, tuỳ theo nguồn và cách tìm mặt."""
    img = np.asarray(img)
    H0, W0 = img.shape[:2]
    stages = [{"title": "Ảnh vào", "sub": f"{SOURCE_NOTE.get(source, '')} · {W0}×{H0}", "img": img}]
    if source == "orl":
        stages.append({"title": "Bỏ qua dò mặt", "sub": "ORL đã cắt sẵn 92×112, mặt ở giữa khung; không căn chỉnh",
                       "img": region.face, "skip": True})
        return stages
    if how == "chỉnh tay" or not region.candidates:
        stages.append({"title": "Khung chỉnh tay", "sub": "người dùng kéo lề trái / trên / chiều cao",
                       "img": _poly(img, [(region.quad, (232, 17, 45))])})
        stages.append({"title": "Cắt khuôn mặt", "sub": "tỉ lệ 92:112, không căn chỉnh", "img": region.face})
        return stages

    info, cands = region.info, region.candidates
    picked = cands[info["picked"]]
    others = [(_box_pts(c["box"]), (150, 150, 150)) for k, c in enumerate(cands[:12]) if k != info["picked"]]
    srcs = sorted({c["source"] for c in cands})
    stages.append({"title": f"Ứng viên ({info.get('n_candidates', len(cands))})",
                   "sub": " · ".join(srcs) + (" (ảnh thu nhỏ để quét)" if info.get("downscale", 1) < 1 else ""),
                   "img": _poly(img, others + [(_box_pts(picked["box"]), (232, 17, 45))]), "ms": info.get("scan_ms")})
    stages.append({"title": "Chọn mặt", "sub": f"#{info['picked'] + 1}: {picked['source']} · điểm {picked['score']:.1f}"
                                               " (LDA mặt/không mặt + DFFS)", "img": picked["thumb"]})
    al = info.get("align", {})
    t_align = (info["total_ms"] - info["scan_ms"]) if "total_ms" in info and "scan_ms" in info else None
    if al.get("method") == "align_face" and al.get("accepted"):
        title, sub = "Căn theo hai mắt", (f"src align_face · xoay {al['roll']:+.1f}° · mắt cách {al['eye_dist']:.1f} px"
                                          f" ở y = {al['eye_y']:.1f}")
    elif region.aligned:
        title = "Căn không gian mặt"
        sub = f"DFFS nhỏ nhất · xoay {al.get('roll', 0):+.1f}° · co giãn ×{al.get('scale_change', 1):.2f}"
        if al.get("method") == "align_face":
            sub += " (dò mắt không hợp lý nên không căn theo mắt)"
    else:
        title, sub = "Không căn chỉnh", "giữ nguyên khung ứng viên"
    stages.append({"title": title, "sub": sub, "img": _poly(img, [(region.quad, (232, 17, 45))]), "ms": t_align,
                   "skip": not region.aligned})
    stages.append({"title": "Khuôn mặt đã cắt",
                   "sub": f"cao {info.get('face_height_px', 0):.0f} px trên ảnh gốc "
                          + (f"(phóng {info.get('zoom', 1):.1f}×)" if info.get("zoom", 1) >= 1
                             else f"(thu nhỏ {info.get('zoom', 1):.2f}×)"),
                   "img": region.face})
    return stages


# ================================================================ B. tiền xử lý
def preprocess_stages(face, extra=None):
    """Đúng thứ tự src.preprocess.preprocess_image: xám -> resize -> cân bằng histogram. Trả về (stages, ảnh ra)."""
    gray, t1 = _timed(lambda: to_gray(face))
    small, t2 = _timed(lambda: resize(gray, DEFAULT_SIZE))
    x, t3 = _timed(lambda: equalize_hist(small))
    h0, w0 = gray.shape
    stages = [
        {"title": "Chuyển xám", "sub": "Y = 0.299R + 0.587G + 0.114B" if np.asarray(face).ndim == 3 else "ảnh đã xám",
         "img": gray, "ms": t1},
        {"title": "Chuẩn hoá kích thước", "img": small, "ms": t2,
         "sub": "đã đúng 92×112" if (h0, w0) == DEFAULT_SIZE else f"{w0}×{h0} → 92×112 (song tuyến tính)"},
        {"title": "Cân bằng histogram", "sub": "CDF → gần tuyến tính (tự cài)", "img": x, "ms": t3},
    ]
    if extra:
        stages.append(extra)
    return stages, x


# ================================================================ C. từng luồng
def _lbp_part(grid, x):
    codes, t_codes = _timed(lambda: lbp_uniform(x))
    feat, t_hist = _timed(lambda: grid_histogram(codes, grid))
    gy, gx = grid
    big = np.repeat(np.repeat(FL.colorize(codes), 2, axis=0), 2, axis=1)
    ys = np.linspace(0, big.shape[0], gy + 1).astype(int)
    xs = np.linspace(0, big.shape[1], gx + 1).astype(int)
    cells = [(xs[j], ys[i], xs[j + 1] - xs[j], ys[i + 1] - ys[i], (255, 255, 255)) for i in range(gy) for j in range(gx)]
    hists = feat.reshape(gy * gx, -1)
    heat = FL.colorize(_norm01(np.sqrt(hists)) * 58)
    stages = [
        {"title": "Mã LBP uniform", "sub": "so 8 láng giềng → 58 mẫu uniform + 1 nhãn chung", "img": FL.colorize(codes),
         "ms": t_codes},
        {"title": f"Lưới {gy}×{gx} ô", "sub": f"{gy * gx} ô, mỗi ô một histogram", "img": FL.draw_boxes(big, cells, 1)},
        {"title": "Histogram từng ô", "sub": f"{gy * gx} ô × {hists.shape[1]} bin (hàng = ô)",
         "img": np.repeat(np.repeat(heat, 2, axis=0), 2, axis=1), "ms": t_hist},
    ]
    return stages, feat, t_codes + t_hist


def stream_stages(bank, x, stream, k_dim=None):
    """Các bước chi tiết của MỘT luồng trên ảnh đã tiền xử lý x. Trả về (stages, vector đặc trưng).

    Luồng FaceNet: x là ảnh xám 92x112 CHƯA cân bằng histogram (pipeline.stream_input)."""
    if stream == sv.FACENET:
        return _facenet_stages(bank, x)
    shape = bank.shape
    xf = flatten_images(x[None])[0]
    if stream == "LBP":
        stages, feat, _ = _lbp_part(sv.lbp_grid(bank, stream), x)
        stages.append({"title": "Vector LBP", "sub": f"nối {feat.size} chiều · so khớp χ²", "img": FL.barcode(feat)})
        return stages, feat

    if stream == "LBP + PCA":
        stages, feat, _ = _lbp_part(sv.lbp_grid(bank, stream), x)
        pca = bank.lbp_pca
        z, t = _timed(lambda: pca.transform(feat[None])[0])
        k = z.size if k_dim is None else min(k_dim, z.size)
        stages += [
            {"title": "Histogram nối", "sub": f"{feat.size} chiều", "img": FL.barcode(feat)},
            {"title": "Trừ trung bình", "sub": "h − μ (μ học trên gallery)", "img": FL.barcode(feat - pca.mean_)},
            {"title": f"Chiếu PCA → {k}", "sub": f"z = W (h − μ), W: {k} × {feat.size}", "img": FL.barcode(z[:k]), "ms": t},
        ]
        return stages, z[:k]

    pix = {"title": "Duỗi pixel", "sub": f"{xf.size} chiều, chia 255", "img": FL.barcode(xf)}
    if stream == "PCA":
        pca = bank.pca
        z, t = _timed(lambda: pca.transform(xf[None])[0])
        k = z.size if k_dim is None else min(k_dim, z.size)
        recon = np.clip(pca.mean_ + z[:k] @ pca.components_[:k], 0, 1)
        mse = float(np.mean((recon - xf) ** 2))
        stages = [
            pix,
            {"title": "Trừ mặt trung bình", "sub": "x − μ (μ: mặt trung bình gallery)", "img": _norm01(xf - pca.mean_).reshape(shape)},
            {"title": f"{k} eigenface", "sub": "4 trục phương sai lớn nhất", "img": mosaic(pca.components_[:4], shape)},
            {"title": f"Chiếu → z ({k} chiều)", "sub": "z = W (x − μ)", "img": FL.barcode(z[:k]), "ms": t},
            {"title": "Ảnh tái tạo", "sub": f"μ + Wᵀz · MSE {mse:.4f}", "img": recon.reshape(shape)},
        ]
        return stages, z[:k]

    if stream == "LDA":
        ff = bank.fisher
        zp, t1 = _timed(lambda: ff.pca_.transform(xf[None])[0])
        z, t2 = _timed(lambda: ff.lda_.transform(zp[None])[0])
        k = z.size if k_dim is None else min(k_dim, z.size)
        recon = np.clip(ff.pca_.mean_ + zp @ ff.pca_.components_, 0, 1)
        stages = [
            pix,
            {"title": f"PCA {zp.size} chiều", "sub": "bước 1 của Fisherfaces: tránh S_W suy biến (ảnh: tái tạo)",
             "img": recon.reshape(shape), "ms": t1},
            {"title": "Fisherface", "sub": f"{ff.lda_.scalings_.shape[1]} hướng tối đa (C − 1) · 4 hướng đầu",
             "img": mosaic(ff.fisherfaces_[:4], shape)},
            {"title": f"Chiếu LDA → {k}", "sub": "max tỉ số S_B / S_W", "img": FL.barcode(z[:k]), "ms": t2},
        ]
        return stages, z[:k]
    raise ValueError(f"Luồng không hợp lệ: {stream}")


def _facenet_stages(bank, x):
    """Luồng (v) FaceNet pretrained: đệm cho vuông -> 160x160 -> chuẩn hoá -> mạng -> vector 512 chiều L2.
    Dùng đúng src.facenet.FaceNet (prepare + transform) như notebook 09."""
    from src.facenet import FaceNet
    fn = FaceNet().fit()
    face160, t1 = _timed(lambda: fn.prepare(np.asarray(x, np.uint8)[None])[0])
    std = (face160.astype(float) - 127.5) / 128.0
    emb, t2 = _timed(lambda: FaceNet(use_cache=False).fit().transform(np.asarray(x, np.uint8))[0])
    feat = sv.extract(bank, sv.FACENET, np.asarray(x)[None])[0]          # = emb, lấy qua services để khớp kiểm thử
    stages = [
        {"title": "Ảnh xám chưa cân bằng", "sub": "FaceNet học trên ảnh tự nhiên: bỏ cân bằng histogram", "img": x},
        {"title": "Đệm vuông → 160×160", "sub": "pad cột biên 92→112, resize song tuyến tính", "img": face160, "ms": t1},
        {"title": "Chuẩn hoá", "sub": "(x − 127.5) / 128, xám → 3 kênh", "img": _norm01(std)},
        {"title": "InceptionResnetV1", "sub": "trọng số VGGFace2, không học gì từ ORL", "img": FL.barcode(emb),
         "ms": t2},
        {"title": f"Embedding {feat.size} chiều", "sub": "chuẩn hoá L2 · so khớp cosine", "img": FL.barcode(feat)},
    ]
    return stages, feat


# ================================================================ D. so khớp + kết quả
def classify_stages(res, classifier, k_nn=1, ms=None):
    """Bước so khớp với gallery và kết quả. res: kết quả pipeline.classify (None = bộ phân lớp chưa cài)."""
    if res is None:
        return [{"title": classifier, "sub": "chưa cài (NotImplementedError)", "img": np.zeros((112, 92), np.uint8),
                 "result": True, "bad": True}]
    idx = list(res["neighbors"][:5])
    d = res["distances"]
    how = (f"{classifier}, k = {k_nn}" if classifier == "k-NN" else "SVM one-vs-rest, điểm w·x + b")
    stages = [{"title": "So khớp gallery", "sub": f"{res['dist_label']} · 5 ảnh gần nhất · d1 = {d[0]:.3g}",
               "img": strip([res["thumbs"][j] for j in idx]), "ms": ms}]
    j = idx[0]
    stages.append({"title": "Người lạ" if res["stranger"] else res["pred"],
                   "sub": f"{how} · gần nhất: {res['names'][j]}", "img": res["thumbs"][j],
                   "result": True, "bad": bool(res["stranger"])})
    return stages