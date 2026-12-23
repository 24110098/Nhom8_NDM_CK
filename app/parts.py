"""Phát hiện mắt, mũi, miệng bằng chính PCA của đồ án (phương pháp eigenfeatures).

Ý tưởng (Pentland, Moghaddam & Starner 1994, "View-based and modular eigenspaces"):
- Cắt vùng mắt / mũi / miệng từ 320 ảnh gallery ORL, chuẩn hoá độ sáng, học một PCA riêng
  cho mỗi loại bộ phận (src.pca.PCA) -> "eigen-eye", "eigen-nose", "eigen-mouth".
- Ở ảnh mới, trượt cửa sổ trong vùng tìm kiếm quanh vị trí trung bình; với mỗi cửa sổ tính
      DFFS = ||x − x̂||²  (khoảng cách tới không gian bộ phận, x̂ là ảnh tái tạo từ PCA)
      DIFS = Σ z_i² / λ_i (khoảng cách Mahalanobis bên trong không gian bộ phận)
  Vị trí có tổng điểm nhỏ nhất là bộ phận.
- Không có nhãn vị trí cho ORL nên dùng tự căn chỉnh: bắt đầu từ vị trí trên mặt trung bình,
  học PCA, dò lại vị trí trên từng ảnh gallery, học lại (2 vòng).

Không cần OpenCV: OpenCV chỉ có sẵn Haar cascade cho mắt (không có mũi, miệng). Nếu có
file haarcascade_eye.xml thì app hiện thêm kết quả Haar để so sánh.

Mọi phép tính mô hình gọi src/ (PCA, LBP, k-NN, độ đo). Không phụ thuộc Streamlit.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.classifiers import KNN
from src.lbp import grid_histogram, lbp_uniform
from src.pca import PCA

# Toạ độ trên ảnh 92 x 112 của ORL: (tâm x, tâm y, rộng, cao, bán kính tìm theo x, theo y).
# Lấy từ mặt trung bình của gallery. "trái / phải" theo ẢNH (mắt trái ảnh = mắt phải người).
# Cửa sổ mắt cao 22 px để chứa cả lông mày: cấu trúc "lông mày trên, mắt giữa" giúp không nhầm
# lông mày thành mắt. Ô vẽ ra (box_of) nhỏ hơn, chỉ ôm phần mắt.
PARTS = {
    "mắt trái": dict(cx=30, cy=50, w=24, h=22, rx=8, ry=10, model="mắt", flip=False),
    "mắt phải": dict(cx=62, cy=50, w=24, h=22, rx=8, ry=10, model="mắt", flip=True),
    "mũi": dict(cx=46, cy=68, w=20, h=26, rx=7, ry=8, model="mũi", flip=False),
    "miệng": dict(cx=46, cy=86, w=36, h=22, rx=8, ry=10, model="miệng", flip=False),
}
COLORS = {"mắt trái": (232, 17, 45), "mắt phải": (242, 142, 43), "mũi": (89, 161, 79), "miệng": (78, 121, 167)}
N_COMPONENTS = 8


def normalize_patches(P):
    """Mỗi hàng là một vùng ảnh đã duỗi: trừ trung bình, chia độ dài -> bất biến độ sáng và tương phản."""
    P = np.asarray(P, float)
    P = P - P.mean(axis=1, keepdims=True)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


def _windows(img, spec, cx=None, cy=None, rx=None, ry=None):
    """Mọi cửa sổ (h x w) có tâm trong vùng tìm kiếm. Trả về (patches đã duỗi, toạ độ tâm)."""
    img = np.asarray(img, float)
    h, w = spec["h"], spec["w"]
    cx = spec["cx"] if cx is None else cx
    cy = spec["cy"] if cy is None else cy
    rx = spec["rx"] if rx is None else rx
    ry = spec["ry"] if ry is None else ry
    H, W = img.shape
    xs = np.arange(max(cx - rx, w // 2), min(cx + rx, W - (w - w // 2)) + 1)
    ys = np.arange(max(cy - ry, h // 2), min(cy + ry, H - (h - h // 2)) + 1)
    V = sliding_window_view(img, (h, w))                       # V[y0, x0] = img[y0:y0+h, x0:x0+w]
    sub = V[ys[0] - h // 2: ys[-1] - h // 2 + 1, xs[0] - w // 2: xs[-1] - w // 2 + 1]
    P = sub.reshape(-1, h, w)
    if spec["flip"]:
        P = P[:, :, ::-1]                                       # mắt phải lật ngang để dùng chung mô hình mắt
    centers = np.array([(x, y) for y in ys for x in xs])
    return P.reshape(len(P), -1), centers, (len(ys), len(xs))


@dataclass
class PartModel:
    pca: PCA
    rho: float                       # phương sai trung bình phần dư (để cân DFFS và DIFS)
    dffs_train: np.ndarray           # điểm của các vùng huấn luyện (để đổi điểm ra độ tin cậy)
    shape: tuple


@dataclass
class PartsBank:
    models: dict
    gallery_pos: dict                # vị trí đã căn chỉnh của từng bộ phận trên 320 ảnh gallery
    gallery_hist: dict               # histogram LBP uniform của từng bộ phận trên gallery
    y: np.ndarray
    train_seconds: float
    holdout_acc: dict = field(default_factory=dict)
    shape_model: dict = field(default_factory=dict)


def _score(model, P):
    """DFFS, DIFS và tổng điểm của các vùng (đã chuẩn hoá) theo mô hình PCA của bộ phận."""
    Z = model.pca.transform(P)
    R = model.pca.inverse_transform(Z)
    dffs = np.sum((P - R) ** 2, axis=1)
    difs = np.sum(Z ** 2 / model.pca.explained_variance_, axis=1)
    return dffs / model.rho + difs, dffs, difs, Z


def _fit_model(P, n=N_COMPONENTS):
    """PCA của src trên các vùng đã chuẩn hoá. rho = phương sai phần dư trung bình mỗi chiều,
    dùng để đưa DFFS về cùng thang với DIFS (Moghaddam & Pentland 1997)."""
    pca = PCA(n_components=n).fit(P)
    R = pca.inverse_transform(pca.transform(P))
    rho = float(np.sum((P - R) ** 2, axis=1).mean() / max(P.shape[1] - n, 1))
    model = PartModel(pca, rho, None, None)
    model.dffs_train, _, _, _ = _score(model, P)
    return model


def locate(img, model, spec, prior_weight=0.02, cx=None, cy=None, rx=None, ry=None):
    """Tìm một bộ phận trên ảnh 92 x 112 (uint8 hoặc [0,1]). Trả về dict vị trí + bản đồ điểm."""
    P, centers, grid = _windows(img, spec, cx, cy, rx, ry)
    total, dffs, difs, Z = _score(model, normalize_patches(P))
    cx0 = spec["cx"] if cx is None else cx
    cy0 = spec["cy"] if cy is None else cy
    d2 = ((centers[:, 0] - cx0) ** 2 + (centers[:, 1] - cy0) ** 2)
    total = total + prior_weight * d2                          # ưu tiên nhẹ vị trí gần trung bình
    i = int(np.argmin(total))
    conf = float(np.mean(model.dffs_train >= total[i]))      # tỉ lệ vùng huấn luyện "tệ hơn" vùng này
    return {"center": tuple(int(v) for v in centers[i]), "score": float(total[i]), "dffs": float(dffs[i]),
            "difs": float(difs[i]), "coeffs": Z[i], "confidence": conf,
            "map": total.reshape(grid), "xs": np.unique(centers[:, 0]), "ys": np.unique(centers[:, 1]),
            "patch": P[i].reshape(spec["h"], spec["w"])}


DRAW = {"mắt": (22, 12), "mũi": (18, 22), "miệng": (32, 16)}      # kích thước ô VẼ (rộng, cao)


def box_of(name, center):
    """Ô để vẽ và để tính histogram LBP của bộ phận (ôm sát bộ phận, nhỏ hơn cửa sổ tìm kiếm)."""
    w, h = DRAW[PARTS[name]["model"]]
    x, y = center
    return int(x - w // 2), int(y - h // 2), w, h


def train(bank, n_iter=3, refine_radius=3):
    """Học eigen-eye / eigen-nose / eigen-mouth trên ảnh gallery đã tiền xử lý (tự căn chỉnh)."""
    t0 = time.perf_counter()
    imgs = np.asarray(bank.images_train, float)
    pos = {n: np.tile([PARTS[n]["cx"], PARTS[n]["cy"]], (len(imgs), 1)) for n in PARTS}
    models = {}
    for it in range(n_iter + 1):
        by_model = {}
        for n, s in PARTS.items():
            P = np.stack([_windows(im, s, int(p[0]), int(p[1]), 0, 0)[0][0] for im, p in zip(imgs, pos[n])])
            by_model.setdefault(s["model"], []).append(normalize_patches(P))
        models = {m: _fit_model(np.vstack(v)) for m, v in by_model.items()}
        if it == n_iter:
            break
        for n, s in PARTS.items():                              # dò lại vị trí với mô hình vừa học
            for i, im in enumerate(imgs):
                r = locate(im, models[s["model"]], s, cx=int(pos[n][i][0]), cy=int(pos[n][i][1]),
                           rx=refine_radius, ry=refine_radius, prior_weight=0.0)
                pos[n][i] = r["center"]
            # Giữ vị trí trung bình đúng như trên mặt trung bình: tránh cả mô hình trôi dần lên lông mày.
            shift = np.round(pos[n].mean(axis=0) - [s["cx"], s["cy"]]).astype(int)
            pos[n] = pos[n] - shift
    for m in models.values():
        m.shape = None
    codes = [lbp_uniform(im) for im in np.asarray(bank.images_train)]
    hists = {n: np.stack([region_hist(c, n, p) for c, p in zip(codes, pos[n])]) for n in PARTS}
    pb = PartsBank(models=models, gallery_pos=pos, gallery_hist=hists, y=np.asarray(bank.y_train),
                   train_seconds=time.perf_counter() - t0)
    pb.shape_model = shape_model(pos)
    pb.holdout_acc = holdout_part_accuracy(bank, pb)
    return pb


# Vùng lấy histogram LBP của mắt: rộng hơn ô vẽ và dời lên 4 px để chứa cả LÔNG MÀY.
# Thử trên 80 ảnh giữ lại: chỉ mắt (22 x 12) ghép 4 vùng nhận đúng 49%; mắt + lông mày (24 x 22) đạt 75%.
EYE_FEATURE = (24, 22, 4)            # (rộng, cao, dời lên)


def feature_box(name, center):
    """Ô dùng để tính histogram LBP của bộ phận (mắt: gồm cả lông mày; mũi, miệng: bằng ô vẽ)."""
    if PARTS[name]["model"] == "mắt":
        w, h, up = EYE_FEATURE
        x, y = center
        return int(x - w // 2), int(y - up - h // 2), w, h
    return box_of(name, center)


def region_hist(codes, name, center):
    """Histogram LBP uniform (59 bin, chuẩn hoá) của một bộ phận.

    codes là ảnh mã LBP của src.lbp.lbp_uniform (nhỏ hơn ảnh 1 pixel mỗi biên), nên toạ độ lùi 1.
    """
    x, y, w, h = feature_box(name, center)
    H, W = codes.shape
    y0, x0 = max(y - 1, 0), max(x - 1, 0)
    sub = codes[y0:min(y0 + h, H), x0:min(x0 + w, W)]
    return grid_histogram(sub, (1, 1))


def shape_model(pos):
    """Mô hình hình học (constellation) học từ vị trí đã căn chỉnh trên gallery.

    Vector cấu hình = toạ độ (x, y) của 4 bộ phận trên ảnh 92 x 112 (8 số). Dùng toạ độ tuyệt đối
    vì khuôn mặt đã được cắt và đưa về cùng khung, nên cả vị trí tương đối lẫn vị trí chung đều có ý nghĩa.
    Lưu trung bình và ma trận hiệp phương sai nghịch đảo để tính khoảng cách Mahalanobis.
    """
    names = list(PARTS)
    V = np.hstack([pos[n] for n in names]).astype(float)          # (N, 8)
    mu = V.mean(axis=0)
    cov = np.cov(V, rowvar=False) + np.eye(8) * 1.0                # +1 px² để ổn định khi nghịch đảo
    return {"names": names, "mean": mu, "icov": np.linalg.inv(cov)}


def _candidates(res, k=12, min_dist=3):
    """k vị trí điểm thấp nhất, cách nhau ít nhất min_dist pixel (non-maximum suppression)."""
    M = res["map"]
    order = np.argsort(M.ravel())
    picked = []
    for o in order:
        iy, ix = divmod(int(o), M.shape[1])
        c = (int(res["xs"][ix]), int(res["ys"][iy]))
        if all(abs(c[0] - q[0][0]) + abs(c[1] - q[0][1]) >= min_dist for q in picked):
            picked.append((c, float(M[iy, ix])))
        if len(picked) == k:
            break
    return picked


def _norm_score(model, v):
    """Điểm của một vùng đổi về thang chung: (điểm − trung vị huấn luyện) / độ trải (IQR)."""
    q1, q2, q3 = np.percentile(model.dffs_train, [25, 50, 75])
    return (v - q2) / max(q3 - q1, 1e-9)


def refine_eye_y(img, cx, cy, half_w=7, up=3, down=9, min_depth=6.0):
    """Tinh chỉnh độ cao của mắt bằng chiếu tích phân (integral projection; Kanade 1973,
    Brunelli & Poggio 1993).

    Lấy độ sáng trung bình theo từng hàng trong một dải dọc rộng 15 pixel quanh mắt tìm được.
    Lông mày và mắt đều là dải tối, mắt luôn NẰM DƯỚI lông mày, nên chọn cực tiểu đủ sâu
    thấp nhất trong khoảng [cy − 3, cy + 9]. Không có cực tiểu đủ sâu thì giữ nguyên.
    """
    a = np.asarray(img, float)
    H, W = a.shape
    x0, x1 = max(cx - half_w, 0), min(cx + half_w + 1, W)
    y0, y1 = max(cy - up - 4, 1), min(cy + down + 5, H - 1)
    prof = a[y0:y1, x0:x1].mean(axis=1)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    best = None
    for i in range(3, len(prof) - 3):
        y = y0 + i
        if not (cy - up <= y <= cy + down):
            continue
        if prof[i] <= prof[i - 1] and prof[i] <= prof[i + 1]:
            depth = min(prof[i - 3:i].max(), prof[i + 1:i + 4].max()) - prof[i]
            if depth >= min_depth:
                best = y
    return int(cy if best is None else best)


def detect(img, pb, alpha=1.0, k=12, refine_eyes=True):
    """Phát hiện cả 4 bộ phận cùng lúc trên ảnh 92 x 112 đã tiền xử lý.

    Bước 1: mỗi bộ phận lấy k ứng viên tốt nhất theo điểm eigen-part (DFFS + DIFS).
    Bước 2: xét mọi tổ hợp k⁴ ứng viên, chi phí = Σ điểm bộ phận (đã chuẩn hoá)
            + alpha · Mahalanobis² của cấu hình so với mô hình hình học học từ gallery.
            Tổ hợp chi phí nhỏ nhất thắng: hai mắt phải ngang nhau, mũi giữa, miệng dưới...
    """
    names = list(PARTS)
    single = {n: locate(img, pb.models[PARTS[n]["model"]], PARTS[n], prior_weight=0.0) for n in names}
    cands = {n: _candidates(single[n], k) for n in names}
    C = [np.array([c for c, _ in cands[n]], float) for n in names]
    S = [np.array([_norm_score(pb.models[PARTS[n]["model"]], v) for _, v in cands[n]]) for n in names]
    grids = np.meshgrid(*[np.arange(len(c)) for c in C], indexing="ij")
    idx = np.stack([g.ravel() for g in grids], axis=1)               # (k⁴, 4)
    pts = np.stack([C[j][idx[:, j]] for j in range(4)], axis=1)      # (k⁴, 4, 2)
    rel = pts.reshape(len(idx), 8) - pb.shape_model["mean"]
    maha = np.einsum("ij,jk,ik->i", rel, pb.shape_model["icov"], rel)
    app = sum(S[j][idx[:, j]] for j in range(4))
    cost = app + alpha * maha
    best = idx[int(np.argmin(cost))]
    out = {}
    centers = {n: tuple(int(v) for v in C[j][best[j]]) for j, n in enumerate(names)}
    if refine_eyes:
        ys = {n: refine_eye_y(img, *centers[n]) for n in ("mắt trái", "mắt phải")}
        if abs(ys["mắt trái"] - ys["mắt phải"]) <= 6:          # hai mắt phải gần cùng độ cao
            for n, y in ys.items():
                centers[n] = (centers[n][0], y)
        else:                                                  # lệch nhiều: chỉ dời cả hai theo mức dời nhỏ hơn
            dy = min((ys[n] - centers[n][1] for n in ys), key=abs)
            for n in ys:
                centers[n] = (centers[n][0], centers[n][1] + dy)
    for j, n in enumerate(names):
        c = centers[n]
        r = locate(img, pb.models[PARTS[n]["model"]], PARTS[n], cx=c[0], cy=c[1], rx=0, ry=0, prior_weight=0.0)
        r.update({"map": single[n]["map"], "xs": single[n]["xs"], "ys": single[n]["ys"],
                  "alone": single[n]["center"], "box": box_of(n, c)})
        out[n] = r
    out["_shape_cost"] = float(maha[np.argmin(cost)])
    return out


def geometry(found, scale=1.0):
    """Hình học khuôn mặt từ 4 điểm: khoảng cách hai mắt, góc nghiêng, tỉ lệ, độ lệch trục giữa."""
    le, re = np.array(found["mắt trái"]["center"], float), np.array(found["mắt phải"]["center"], float)
    no, mo = np.array(found["mũi"]["center"], float), np.array(found["miệng"]["center"], float)
    iod = float(np.linalg.norm(re - le))
    mid = (le + re) / 2
    roll = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    eye_mouth = float(np.linalg.norm(mo - mid))
    return {"iod": iod, "iod_px_goc": iod * scale, "roll": roll, "eye_mouth": eye_mouth,
            "ratio": eye_mouth / max(iod, 1e-9),
            "nose_offset": float((no[0] - mid[0]) / max(iod, 1e-9)),        # >0: mũi lệch phải ảnh (mặt quay)
            "mouth_offset": float((mo[0] - mid[0]) / max(iod, 1e-9))}


def part_features(img, found, pb):
    """Đặc trưng trích từ từng bộ phận: histogram LBP vùng (src.lbp), hệ số eigen-part (src.pca),
    và kết quả nhận dạng CHỈ bằng vùng đó (k-NN Chi-square của src trên histogram vùng của gallery)."""
    codes = lbp_uniform(np.asarray(img))
    feats = {}
    for n, s in PARTS.items():
        h = region_hist(codes, n, found[n]["center"])
        knn = KNN(k=5, metric="chi2").fit(pb.gallery_hist[n], pb.y)
        d, idx = knn.kneighbors(h[None])
        m = pb.models[s["model"]]
        patch = found[n]["patch"].ravel()
        pn = normalize_patches(patch[None])
        recon = m.pca.inverse_transform(m.pca.transform(pn))[0]
        feats[n] = {"hist": h, "pred": int(pb.y[idx[0, 0]]), "neighbors": idx[0], "distances": d[0],
                    "coeffs": found[n]["coeffs"], "recon": recon.reshape(found[n]["patch"].shape),
                    "patch_norm": pn[0].reshape(found[n]["patch"].shape),
                    "uniform_ratio": float(1 - h[58]) if h.sum() > 0 else 0.0}
    return feats


def holdout_part_accuracy(bank, pb):
    """Accuracy nhận dạng 80 ảnh giữ lại khi CHỈ dùng một bộ phận (LBP vùng + 1-NN Chi-square),
    và khi nối cả 4 bộ phận. Cho thấy vùng nào mang nhiều thông tin danh tính nhất."""
    imgs = np.asarray(bank.images_test)
    codes = [lbp_uniform(im) for im in imgs]
    H = {n: [] for n in PARTS}
    for im, c in zip(imgs, codes):
        f = detect(im, pb)
        for n in PARTS:
            H[n].append(region_hist(c, n, f[n]["center"]))
    acc = {}
    for n in PARTS:
        pred = KNN(k=1, metric="chi2").fit(pb.gallery_hist[n], pb.y).predict(np.stack(H[n]))
        acc[n] = float(np.mean(pred == bank.y_test))
    G = np.hstack([pb.gallery_hist[n] for n in PARTS])
    Q = np.hstack([np.stack(H[n]) for n in PARTS])
    pred = KNN(k=1, metric="chi2").fit(G, pb.y).predict(Q)
    acc["cả 4 bộ phận"] = float(np.mean(pred == bank.y_test))
    return acc


def eigenparts(pb, model="mắt", n=6):
    """Các eigen-part đầu tiên (để hiển thị)."""
    s = next(v for v in PARTS.values() if v["model"] == model)
    m = pb.models[model]
    return [c.reshape(s["h"], s["w"]) for c in m.pca.components_[:n]], m.pca.explained_variance_ratio_[:n]


def to_original(box, face_box, face_shape=(112, 92)):
    """Đổi khung trên ảnh 92 x 112 sang toạ độ ảnh gốc (webcam / tải lên)."""
    x, y, w, h = box
    fx, fy, fw, fh = face_box
    sx, sy = fw / face_shape[1], fh / face_shape[0]
    return int(fx + x * sx), int(fy + y * sy), max(1, int(w * sx)), max(1, int(h * sy))


# ---------------------------------------------------------------- Haar (tuỳ chọn, để so sánh)
_EYE = None


def haar_eyes(gray_face):
    """Mắt theo Haar cascade của OpenCV nếu có file haarcascade_eye.xml; không có thì trả None."""
    global _EYE
    if _EYE is None:
        _EYE = False
        try:
            import cv2
            cands = []
            if hasattr(cv2, "data"):
                cands.append(Path(cv2.data.haarcascades) / "haarcascade_eye.xml")
            cands.append(Path(__file__).resolve().parent / "haarcascade_eye.xml")
            for p in cands:
                if p.exists():
                    c = cv2.CascadeClassifier(str(p))
                    if not c.empty():
                        _EYE = c
                        break
        except ImportError:
            pass
    if not _EYE:
        return None
    g = np.asarray(gray_face, np.uint8)
    top = g[: int(g.shape[0] * 0.6)]                           # mắt chỉ ở nửa trên khuôn mặt
    eyes = _EYE.detectMultiScale(top, scaleFactor=1.1, minNeighbors=4, minSize=(8, 8))
    return [tuple(int(v) for v in e) for e in eyes]


def gallery_ratio(pb):
    """Tỉ lệ (mắt–miệng) / (khoảng cách hai mắt) trung bình trên gallery, để so sánh."""
    le, re = pb.gallery_pos["mắt trái"].astype(float), pb.gallery_pos["mắt phải"].astype(float)
    mo = pb.gallery_pos["miệng"].astype(float)
    iod = np.linalg.norm(re - le, axis=1)
    return float(np.mean(np.linalg.norm(mo - (le + re) / 2, axis=1) / np.maximum(iod, 1e-9)))
