"""Tìm và căn chỉnh khuôn mặt trên ảnh bất kỳ (webcam, ảnh tải lên): mặt nhỏ, lệch khung, hơi nghiêng.

Bốn bước, đều dựa trên mô hình của đồ án (src.pca.PCA) và bộ phát hiện mắt·mũi·miệng (parts.py):

1. Tìm ứng viên ở mọi tỉ lệ và vị trí (image pyramid), từ ba nguồn:
   - bộ phát hiện khuôn mặt LBP đa khối (MB-LBP cascade) có sẵn trong scikit-image
     (file lbpcascade_frontalface_opencv.xml đi kèm thư viện, không cần tải thêm); cùng họ đặc trưng
     LBP với đồ án. Khung của nó chỉ ôm mặt, nên được nới theo quy tắc học từ 320 ảnh ORL
     (lề trên 0.235, rộng 1.07, cao 1.302 lần cạnh khung) để giống khung cắt ORL;
   - Haar cascade của OpenCV nếu máy có file XML;
   - dự phòng: tự quét bằng eigenface nhỏ 23 x 28 (src.pca), điểm DFFS/ρ + DIFS.
2. Xác minh: với mỗi ứng viên, cắt, tiền xử lý về 92 x 112 rồi chấm
       (a) LDA "mặt / không phải mặt" (src.lda.LDA, 2 lớp -> 1 hướng Fisher) trên LBP lưới 4 x 4
           (src.lbp): mẫu dương = ảnh gallery bị dịch, co giãn, xoay nhẹ; mẫu âm = cửa sổ ngẫu nhiên
           trên ảnh nền của scikit-image, khung lệch hẳn khỏi mặt, ảnh không phải mặt của LFW;
       (b) độ giống khuôn mặt theo PCA của bank (DFFS so với ảnh ORL thật);
       (c) độ hợp lý của mắt·mũi·miệng (điểm eigen-part + Mahalanobis hình học).
   Ứng viên có tổng điểm nhỏ nhất thắng; sau đó tinh chỉnh vị trí và kích thước khung quanh nó.
3. Căn chỉnh bằng không gian mặt: tìm phép đồng dạng (dời, co giãn, xoay) làm DFFS của PCA 200 chiều
   (bank) nhỏ nhất, dò từng tham số với bước giảm dần. Thử nghiệm trên ảnh tổng hợp cho thấy DFFS
   cực tiểu gần đúng tại khung cắt chuẩn (lệch trung bình 0.03), tốt hơn hẳn căn theo hai mắt tìm được
   (vị trí mắt còn sai số, xoay theo nó làm khuếch đại sai số). Mắt·mũi·miệng được tìm SAU,
   trên khuôn mặt đã căn chỉnh.
4. Trả về ảnh mặt đã căn chỉnh và phép biến đổi để vẽ ngược khung / bộ phận lên ảnh gốc.

Không phụ thuộc Streamlit.
"""
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

import parts as PT
import pipeline as pl
from src.lbp import lbp_features
from src.lda import LDA
from src.pca import PCA
from src.preprocess import align_face, flatten_images, to_gray

SMALL = (28, 23)                     # (cao, rộng) của eigenface nhỏ, cùng tỉ lệ 112 : 92
FACE_W, FACE_H = 92, 112
OUT_SCALE = 2                        # khi CHẤM ĐIỂM ứng viên: cắt ở 184 x 224 rồi thu về 92 x 112 (ảnh nhận dạng: crop_face)
MAX_SIDE = 720                       # ảnh lớn được thu nhỏ để quét cho nhanh (toạ độ vẫn trả về theo ảnh gốc)


# =================================================================== tiện ích ảnh
def _resize(gray, w, h):
    return np.asarray(Image.fromarray(np.asarray(gray, np.uint8)).resize((max(1, int(w)), max(1, int(h))),
                                                                          Image.BILINEAR), float)


def _norm_rows(P):
    P = np.asarray(P, float)
    P = P - P.mean(axis=1, keepdims=True)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


# =================================================================== mô hình
@dataclass
class Affine:
    """Phép đồng dạng từ toạ độ ảnh gốc sang toạ độ khung mặt 92 x 112: p_mat = A @ p_goc + b."""
    A: np.ndarray
    b: np.ndarray

    def to_face(self, pts):
        return np.asarray(pts, float) @ self.A.T + self.b

    def to_orig(self, pts):
        return (np.asarray(pts, float) - self.b) @ np.linalg.inv(self.A).T

    @property
    def angle(self):
        return float(np.degrees(np.arctan2(self.A[1, 0], self.A[0, 0])))

    @property
    def scale(self):
        return float(np.sqrt(abs(np.linalg.det(self.A))))

    @staticmethod
    def from_box(box):
        x, y, w, h = box
        A = np.diag([FACE_W / w, FACE_H / h])
        return Affine(A, -A @ np.array([x, y], float))


@dataclass
class FaceResult:
    face: np.ndarray                 # ảnh mặt (RGB hoặc xám) đã cắt / căn chỉnh, tỉ lệ 92 : 112
    affine: Affine                   # ảnh gốc -> khung 92 x 112
    box: tuple                       # khung bao (x, y, w, h) trên ảnh gốc (để tương thích chỗ cũ)
    quad: np.ndarray                 # 4 góc khung mặt trên ảnh gốc (có thể nghiêng)
    how: str
    aligned: bool
    score: float
    candidates: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


@dataclass
class FaceFinder:
    pca: PCA                         # eigenface nhỏ 23 x 28
    rho: float
    train_scores: np.ndarray
    dffs_ref: np.ndarray             # DFFS (PCA lớn của bank) trên ảnh ORL thật, để chuẩn hoá điểm
    seconds: float
    lda: LDA = None                  # mặt / không phải mặt
    lda_sign: float = 1.0
    lda_mid: float = 0.0
    lda_spread: float = 1.0
    lda_info: dict = field(default_factory=dict)


def _small_score(finder, P):
    """Điểm eigenface nhỏ cho các cửa sổ đã chuẩn hoá: DFFS/ρ + DIFS (thấp = giống mặt)."""
    Z = finder.pca.transform(P)
    resid = np.maximum(np.sum((P - finder.pca.mean_) ** 2, axis=1) - np.sum(Z ** 2, axis=1), 0)
    return resid / finder.rho + np.sum(Z ** 2 / finder.pca.explained_variance_, axis=1)


def train(bank, n_components=20):
    """Học eigenface nhỏ 23 x 28 từ ảnh gallery (đã tiền xử lý) bằng src.pca.PCA."""
    t0 = time.perf_counter()
    imgs = np.asarray(bank.images_train)
    small = np.stack([_resize(im, SMALL[1], SMALL[0]) for im in imgs]).reshape(len(imgs), -1)
    # thêm ảnh lật ngang để bất biến trái / phải
    flipped = np.stack([_resize(im[:, ::-1], SMALL[1], SMALL[0]) for im in imgs]).reshape(len(imgs), -1)
    P = _norm_rows(np.vstack([small, flipped]))
    pca = PCA(n_components=n_components).fit(P)
    Z = pca.transform(P)
    resid = np.maximum(np.sum((P - pca.mean_) ** 2, axis=1) - np.sum(Z ** 2, axis=1), 0)
    rho = float(resid.mean() / (P.shape[1] - n_components))
    f = FaceFinder(pca, rho, None, None, 0.0)
    f.train_scores = _small_score(f, P)
    X = flatten_images(np.asarray(bank.images_test))
    Zb = bank.pca.transform(X)[:, :50]
    Xh = np.clip(bank.pca.mean_ + Zb @ bank.pca.components_[:50], 0, 1)
    f.dffs_ref = np.linalg.norm(X - Xh, axis=1)
    _train_lda(f, bank)
    f.seconds = time.perf_counter() - t0
    return f


VERSION = 3
NEG_SOURCES = ["horse", "moon", "page", "text", "retina", "hubble_deep_field", "clock", "immunohistochemistry",
               "shepp_logan_phantom", "cell", "colorwheel", "checkerboard"]


def _face_feat(xs):
    return lbp_features(np.stack(xs), grid=(4, 4), variant="uniform")


def _jitter(rot, sc, dx, dy):
    a = np.radians(rot)
    A = sc * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array([FACE_W / 2, FACE_H / 2])
    return Affine(A, c - A @ (c + np.array([dx, dy])))


def _train_lda(f, bank, n_neg=1300, seed=0):
    """LDA 2 lớp (mặt / không phải mặt) của src trên LBP lưới 4 x 4. Cần scikit-image cho ảnh nền."""
    try:
        from skimage import data
    except ImportError:
        return
    rng = np.random.default_rng(seed)
    prep = lambda im: pl.trace_preprocess(im)["equalized"]          # noqa: E731
    pos = []
    for im in bank.images_raw_train:
        pos.append(prep(im))
        for _ in range(2):                                          # mô phỏng khung cắt không chuẩn
            pos.append(prep(warp(im, _jitter(rng.uniform(-10, 10), rng.uniform(.92, 1.08),
                                             rng.uniform(-6, 6), rng.uniform(-7, 7)))))
    srcs = []
    for n in NEG_SOURCES:
        try:
            a = np.asarray(getattr(data, n)())
            srcs.append(to_gray(a[..., :3] if a.ndim == 3 else a))
        except Exception:
            pass
    neg = []
    for _ in range(n_neg if srcs else 0):
        g = srcs[rng.integers(len(srcs))]
        H, W = g.shape
        h = int(rng.uniform(40, min(H, W * FACE_H / FACE_W) * .95))
        w = int(h * FACE_W / FACE_H)
        x0, y0 = int(rng.uniform(0, W - w)), int(rng.uniform(0, H - h))
        neg.append(prep(g[y0:y0 + h, x0:x0 + w]))
    for im in bank.images_raw_train:                                # khung lệch hẳn: chỉ một phần mặt
        dx, dy = rng.choice([-1, 1]) * rng.uniform(30, 50), rng.choice([-1, 1]) * rng.uniform(35, 55)
        neg.append(prep(warp(im, _jitter(0, rng.choice([0.55, 1.7]), dx, dy))))
    try:
        lfw = np.load(os.path.join(os.path.dirname(data.__file__), "lfw_subset.npy"))
        for a in lfw[100:]:                                         # 100 ảnh KHÔNG phải mặt của LFW
            neg.append(prep((a * 255).astype(np.uint8)))
    except Exception:
        pass
    Xp, Xn = _face_feat(pos), _face_feat(neg)
    X = np.vstack([Xp, Xn])
    y = np.r_[np.ones(len(Xp), int), np.zeros(len(Xn), int)]
    lda = LDA(n_components=1, reg=1e-3).fit(X, y)
    z = lda.transform(X)[:, 0]
    sign = 1.0 if z[y == 1].mean() > z[y == 0].mean() else -1.0
    z = sign * z
    mp, mn = np.median(z[y == 1]), np.median(z[y == 0])
    f.lda, f.lda_sign, f.lda_mid, f.lda_spread = lda, sign, float((mp + mn) / 2), float(max(mp - mn, 1e-9))
    zs = (z - f.lda_mid) / f.lda_spread
    f.lda_info = {"n_pos": int(len(Xp)), "n_neg": int(len(Xn)), "dims": int(X.shape[1]),
                  "train_acc": float(np.mean((zs > 0) == (y == 1))), "z_pos": zs[y == 1], "z_neg": zs[y == 0]}


def lda_score(f, x):
    """Điểm "là mặt" chuẩn hoá: > 0 nghiêng về mặt, 0.5 ≈ trung vị mặt, −0.5 ≈ trung vị không phải mặt."""
    if f.lda is None:
        return 0.0
    z = f.lda_sign * f.lda.transform(_face_feat([x]))[0, 0]
    return float((z - f.lda_mid) / f.lda_spread)


def load_or_train(bank, path=None):
    """Nạp bộ tìm mặt từ models/facefind.pkl nếu có (cùng phiên bản và cùng gallery), nếu không thì học và lưu."""
    path = Path(path or Path(__file__).resolve().parents[1] / "models" / "facefind.pkl")
    key = (VERSION, int(len(bank.y_train)), float(np.asarray(bank.images_train, float).mean()))
    if path.exists():
        try:
            k, f = pickle.loads(path.read_bytes())
            if k == key:
                return f
        except Exception:
            pass
    f = train(bank)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps((key, f)))
    except OSError:
        pass
    return f


# =================================================================== 1. quét nhiều tỉ lệ
def scan(finder, gray, min_face=40, step_ratio=1.15, top=8):
    """Quét ảnh xám ở nhiều tỉ lệ. Trả về ứng viên (box, điểm) trên toạ độ của `gray` và thống kê."""
    H, W = gray.shape
    h_max = min(H, W * FACE_H / FACE_W) * 0.98
    heights = []
    h = float(min_face)
    while h <= h_max:
        heights.append(h)
        h *= step_ratio
    if not heights:
        heights = [h_max]
    boxes, scores, n_win = [], [], 0
    best_map = None
    for fh in heights:
        s = SMALL[0] / fh
        g = _resize(gray, W * s, H * s)
        if g.shape[0] < SMALL[0] or g.shape[1] < SMALL[1]:
            continue
        step = 1 if g.shape[0] * g.shape[1] < 40000 else 2
        V = sliding_window_view(g, SMALL)[::step, ::step]
        ny, nx = V.shape[:2]
        P = V.reshape(ny * nx, -1)
        std = P.std(axis=1)
        sc = _small_score(finder, _norm_rows(P))
        sc[std < 6] = np.inf                                    # vùng phẳng (tường, trời) không phải mặt
        n_win += len(sc)
        k = min(top * 3, len(sc))
        idx = np.argpartition(sc, k - 1)[:k]
        for i in idx:
            iy, ix = divmod(int(i), nx)
            boxes.append((ix * step / s, iy * step / s, SMALL[1] / s, SMALL[0] / s))
            scores.append(float(sc[i]))
        m = float(np.min(sc))
        if best_map is None or m < best_map[0]:
            best_map = (m, sc.reshape(ny, nx), fh)
    order = np.argsort(scores)
    keep = []
    for i in order:                                             # non-maximum suppression theo IoU
        if all(iou(boxes[i], boxes[j]) < 0.3 for j in keep):
            keep.append(i)
        if len(keep) == top:
            break
    return [(tuple(float(v) for v in boxes[i]), scores[i]) for i in keep], {
        "levels": len(heights), "windows": n_win, "map": best_map[1] if best_map else None,
        "map_height": best_map[2] if best_map else None}


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


# =================================================================== 2. xác minh
def warp(img, affine, scale=OUT_SCALE, resample=Image.BILINEAR):
    """Cắt vùng mặt theo phép biến đổi: ảnh ra cao 112·scale, rộng 92·scale."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    # Ảnh ra (u, v) ứng với khung (u/scale, v/scale); PIL cần ánh xạ NGƯỢC từ ảnh ra về ảnh gốc.
    Ainv = np.linalg.inv(affine.A)
    M = Ainv / scale
    c = -Ainv @ affine.b
    data = (M[0, 0], M[0, 1], c[0], M[1, 0], M[1, 1], c[1])
    out = im.transform((FACE_W * scale, FACE_H * scale), Image.AFFINE, data, resample=resample,
                       fillcolor=(0, 0, 0) if im.mode == "RGB" else 0)
    return np.asarray(out)


def sample_scale(affine):
    """Mỗi pixel ảnh ra lấy s x s mẫu, với s ≈ cỡ mặt trên ảnh gốc so với khung 92 x 112 (từ 1 đến 6)."""
    return int(np.clip(round(1 / affine.scale), 1, 6))


def shrink(face, s):
    """Thu ảnh s lần bằng trung bình từng ô s x s."""
    return face if s == 1 else np.asarray(Image.fromarray(face).reduce(s))


def crop_face(img, affine):
    """Khuôn mặt 92 x 112 dùng để nhận dạng: lấy mẫu đúng cỡ mặt trên ảnh gốc (bicubic) rồi trung bình từng ô.

    Cắt ở một cỡ cố định rồi thu lại thì ảnh bị nội suy hai lần và hơi mờ: mã LBP lệch hẳn so với gallery
    (80 ảnh ORL dán lên nền lạ, LBP + k-NN: 24 ảnh đúng, so với 70 khi cắt cách này). PCA, LDA hầu như không đổi.
    Ảnh ORL đã đúng 92 x 112 thì giữ nguyên từng pixel.
    """
    s = sample_scale(affine)
    return shrink(warp(img, affine, scale=s, resample=Image.BICUBIC), s)


W_LDA, W_FACE, W_PARTS, W_SHAPE = 8.0, 0.0, 0.5, 0.5
W_HITS = 2.0                         # thưởng theo log(số lần cascade bắt được), chỉ dùng khi CHỌN ứng viên


# Tinh chỉnh vị trí dùng DFFS của PCA (bank) — điểm nhạy nhất với lệch khung (xem docstring đầu file).
REFINE_W = (0.0, 1.0, 0.0, 0.0)


def evaluate(finder, bank, pb, gray, affine, weights=None):
    """Điểm của một cách cắt (thấp = tốt):
    − W_LDA·(LDA mặt/không mặt) + W_FACE·z(DFFS mặt) + W_PARTS·(điểm eigen-part) + W_SHAPE·(hình học)."""
    face = warp(gray, affine)
    x = pl.trace_preprocess(face)["equalized"]
    v = flatten_images(x[None])
    Z = bank.pca.transform(v)[:, :50]
    xh = np.clip(bank.pca.mean_ + Z @ bank.pca.components_[:50], 0, 1)
    d = float(np.linalg.norm(v - xh))
    ref = finder.dffs_ref
    z_face = (d - np.median(ref)) / (np.percentile(ref, 75) - np.percentile(ref, 25) + 1e-9)
    wl, wf, wp, ws = weights or (W_LDA, W_FACE, W_PARTS, W_SHAPE)
    found, part, shape = None, 0.0, 0.0
    if wp or ws:
        found = PT.detect(x, pb)
        part = sum(PT._norm_score(pb.models[PT.PARTS[n]["model"]], found[n]["score"]) for n in PT.PARTS) / 4
        shape = found["_shape_cost"] / 8
    lz = lda_score(finder, x) if wl else 0.0
    total = float(-wl * lz + wf * z_face + wp * part + ws * shape)
    return total, {"lda": lz, "face_z": float(z_face), "parts": float(part), "shape": float(shape),
                   "found": found, "x": x}


def compose(J, aff):
    """Áp thêm phép biến đổi J (trên khung 92 x 112) sau aff."""
    return Affine(J.A @ aff.A, J.A @ aff.b + J.b)


def refine(finder, bank, pb, gray, box, steps=((0.06, 0.06, 6.0), (0.03, 0.03, 3.0), (0.015, 0.015, 1.5)),
           max_iter=4, weights=None, rotate=True):
    """Căn chỉnh khung bằng không gian mặt: dò dời / co giãn / xoay làm DFFS nhỏ nhất, bước giảm dần.

    Trả về (Affine, điểm, chi tiết). Không đổi tỉ lệ khung (luôn 92 : 112)."""
    weights = weights or REFINE_W
    aff = Affine.from_box(box)
    best, det = evaluate(finder, bank, pb, gray, aff, weights)
    n_eval = 1
    for d_shift, d_scale, d_rot in steps:
        for _ in range(max_iter):
            moves = [(d_shift * FACE_W, 0, 1, 0), (-d_shift * FACE_W, 0, 1, 0), (0, d_shift * FACE_H, 1, 0),
                     (0, -d_shift * FACE_H, 1, 0), (0, 0, 1 + d_scale, 0), (0, 0, 1 - d_scale, 0)]
            if rotate:
                moves += [(0, 0, 1, d_rot), (0, 0, 1, -d_rot)]
            trials = []
            for dx, dy, sc, r in moves:
                cand = compose(_jitter(r, sc, dx, dy), aff)
                sc_, d_ = evaluate(finder, bank, pb, gray, cand, weights)
                n_eval += 1
                trials.append((sc_, cand, d_))
            sc_, cand, d_ = min(trials, key=lambda t: t[0])
            if sc_ >= best - 1e-6:
                break
            best, aff, det = sc_, cand, d_
    det["n_eval"] = n_eval
    return aff, best, det


# =================================================================== 4. toàn bộ
# Khung ORL tính theo khung của LBP cascade (trung vị trên 319/320 ảnh gallery):
# x = bx − 0.022·bw, y = by − 0.235·bw, rộng = 1.07·bw, cao = 1.302·bw.
LBP_TO_ORL = (-0.022, -0.235, 1.07, 1.302)
_SK_CASCADE = None


def lbp_cascade():
    """Bộ phát hiện MB-LBP của scikit-image (None nếu không có scikit-image)."""
    global _SK_CASCADE
    if _SK_CASCADE is None:
        _SK_CASCADE = False
        try:
            from skimage import data
            from skimage.feature import Cascade
            _SK_CASCADE = Cascade(data.lbp_frontal_face_cascade_filename())
        except Exception:
            pass
    return _SK_CASCADE or None


def lbp_candidates(gray, min_size=20, min_hits=2):
    """Khung mặt theo MB-LBP cascade, đã nới thành khung kiểu ORL (toạ độ của `gray`).

    Chạy cascade KHÔNG gộp khung, rồi tự gom các khung chồng nhau (IoU > 0.3) và đếm số lần bắt:
    khuôn mặt thật thường bị bắt nhiều lần ở các vị trí / tỉ lệ gần nhau, vùng nền chỉ lẻ tẻ.
    Trả về list (khung ORL, số lần bắt, "LBP cascade")."""
    casc = lbp_cascade()
    if casc is None:
        return []
    H, W = gray.shape
    big = max(min_size + 1, int(min(H, W) * 0.95))
    raw = casc.detect_multi_scale(img=np.asarray(gray, float) / 255.0, scale_factor=1.15, step_ratio=1,
                                  min_size=(min_size, min_size), max_size=(big, big),
                                  min_neighbor_number=1, intersection_score_threshold=1.01)
    boxes = [(r["c"], r["r"], r["width"], r["height"]) for r in raw]
    groups = []
    for bx in sorted(boxes, key=lambda q: -q[2]):
        for g in groups:
            if iou(bx, g["mean"]) > 0.3:
                g["members"].append(bx)
                g["mean"] = tuple(np.mean(g["members"], axis=0))
                break
        else:
            groups.append({"members": [bx], "mean": bx})
    a, b, c, d = LBP_TO_ORL
    out = []
    for g in sorted(groups, key=lambda g: -len(g["members"])):
        n = len(g["members"])
        if n < min_hits:
            continue
        x, y, w, _ = g["mean"]
        out.append(((x + a * w, y + b * w, c * w, d * w), n, "LBP cascade"))
    return out


def find(finder, bank, pb, img, use_haar=True, do_align=True, max_verify=24, pick=None):
    """Tìm khuôn mặt tốt nhất trên ảnh và cắt / căn chỉnh nó. Trả về FaceResult (hoặc None).

    pick: chỉ số ứng viên (theo thứ tự điểm) người dùng chọn thay cho ứng viên tốt nhất."""
    t0 = time.perf_counter()
    rgb = np.asarray(img)
    gray0 = to_gray(rgb)
    H0, W0 = gray0.shape
    f = min(1.0, MAX_SIDE / max(H0, W0))
    gray = _resize(gray0, W0 * f, H0 * f) if f < 1 else gray0.astype(float)
    cands = [((b[0] / f, b[1] / f, b[2] / f, b[3] / f), s, src) for b, s, src in lbp_candidates(gray)]
    st = {"levels": None, "windows": None, "map": None, "map_height": None}
    if not cands:                                               # không có scikit-image hoặc không thấy mặt
        sc, st = scan(finder, gray)
        cands = [((b[0] / f, b[1] / f, b[2] / f, b[3] / f), s, "eigenface") for b, s in sc]
    if use_haar and pl.detector_available():
        clf = pl._load_cascade()
        for (x, y, w, h) in clf.detectMultiScale(gray0.astype(np.uint8), 1.1, 5, minSize=(30, 30)):
            cands.append((pl.fit_box_to_aspect((x, y, w, h), gray0.shape), None, "Haar (OpenCV)"))
    t_scan = time.perf_counter() - t0
    if not cands:
        return None
    scored = []
    for b, hits, src in cands[:max_verify + 2]:
        total, det = evaluate(finder, bank, pb, gray0, Affine.from_box(b))
        if src == "LBP cascade" and hits:
            total -= W_HITS * float(np.log(hits))
        scored.append({"box": b, "score": total, "hits": hits if src == "LBP cascade" else None, "source": src,
                       "det": det})
    scored.sort(key=lambda c: c["score"])
    for c in scored:                                            # ảnh nhỏ của từng ứng viên để người dùng chọn
        c["thumb"] = warp(rgb, Affine.from_box(c["box"]), scale=1)
    best = scored[pick] if pick is not None and 0 <= pick < len(scored) else scored[0]
    how = best["source"]
    aff0 = Affine.from_box(best["box"])
    if do_align:
        aff, score, det = refine(finder, bank, pb, gray0, best["box"], rotate=True)
    else:
        aff, score, det = aff0, best["score"], best["det"]
    aligned = bool(do_align)
    ainfo = {"roll": -aff.angle, "shift_px": float(np.linalg.norm(aff.to_orig([[46, 56]])[0] - aff0.to_orig([[46, 56]])[0])),
             "scale_change": aff0.scale / aff.scale, "n_eval": det.get("n_eval", 0), "accepted": aligned}
    face = crop_face(rgb, aff)
    corners = np.array([[0, 0], [FACE_W, 0], [FACE_W, FACE_H], [0, FACE_H]], float)
    quad = aff.to_orig(corners)
    x0, y0 = quad.min(axis=0)
    x1, y1 = quad.max(axis=0)
    info = {"scan_ms": t_scan * 1000, "total_ms": (time.perf_counter() - t0) * 1000, "levels": st["levels"],
            "windows": st["windows"], "scan_map": st["map"], "map_height": st["map_height"] / f if st["map_height"] else None,
            "downscale": f, "face_height_px": float(np.linalg.norm(quad[3] - quad[0])),
            "zoom": FACE_H / float(np.linalg.norm(quad[3] - quad[0])), "align": ainfo,
            "lda": best["det"]["lda"], "face_z": det["face_z"],
            "n_candidates": len(cands)}
    info["picked"] = scored.index(best)
    return FaceResult(face=face, affine=aff, box=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)), quad=quad,
                      how=how, aligned=aligned, score=score,
                      candidates=[{k: v for k, v in c.items() if k != "det"} for c in scored], info=info)


# =================================================================== 3b. căn theo hai mắt
EYE_IOD_RANGE = (18.0, 48.0)          # khoảng cách hai mắt hợp lý trên khung 92 x 112 (ORL trung bình ~31.5)

# Vị trí mắt trung bình trên ảnh ORL 92 x 112 (đo từ 320 ảnh gallery bằng bộ dò mắt của app):
# mắt trái ảnh ~ (30.3, 49.5), mắt phải ảnh ~ (61.8, 49.6) -> cách nhau ~31.5 px, cao y ~49.5.
ORL_EYE_Y = 49.5
ORL_EYE_DIST = 31.5


def desired_left_eye_for(eye_y, eye_dist, size=(FACE_H, FACE_W)):
    """Đổi (độ cao mắt, khoảng cách hai mắt) tính bằng px trên khung `size` sang tham số tương đối
    desired_left_eye = (tỉ lệ rộng, tỉ lệ cao) của src.preprocess.align_face (bản nhóm cài):
    align_face đặt mắt trái ở x = x_l * rộng, mắt phải ở (1 - x_l) * rộng, nên x_l = (1 - eye_dist / rộng) / 2."""
    h, w = size
    return ((1.0 - eye_dist / w) / 2.0, eye_y / h)


def eye_affine(left_eye, right_eye, desired_left_eye, size=(FACE_H, FACE_W)):
    """Phép đồng dạng ảnh gốc -> khung `size` mà src.preprocess.align_face thực hiện (chiều XUÔI).

    align_face dùng ánh xạ ngược  p_goc = c + R(theta) (p_ra - t) / scale; ở đây đảo lại:
        p_ra = t + scale * R(-theta) (p_goc - c)
    với c = trung điểm hai mắt gốc, t = (rộng / 2, y_l * cao), scale = (1 - 2 x_l) * rộng / khoảng cách hai mắt.
    App cần chiều xuôi để vẽ khung lên ảnh gốc và đổi toạ độ bộ phận giữa hai ảnh."""
    h, w = size
    L = np.asarray(left_eye, float)
    R = np.asarray(right_eye, float)
    d = R - L
    theta = np.arctan2(d[1], d[0])
    scale = (1.0 - 2.0 * desired_left_eye[0]) * w / max(np.hypot(d[0], d[1]), 1e-9)
    c, s = np.cos(-theta), np.sin(-theta)
    A = scale * np.array([[c, -s], [s, c]])
    t = np.array([0.5 * w, desired_left_eye[1] * h])
    return A, t - A @ ((L + R) / 2.0)


def align_by_eyes(bank, pb, img, region, fixed_iod=False):
    """Căn chỉnh lại bằng src.preprocess.align_face: dò hai mắt trên mặt đã tìm, đưa về ảnh gốc,
    rồi xoay quanh trung điểm hai mắt để đường nối hai mắt nằm ngang.

    fixed_iod=False (mặc định): giữ khoảng cách hai mắt và độ cao mắt như kết quả căn bằng không gian
        mặt, chỉ sửa góc nghiêng và đưa hai mắt vào giữa. Lý do: ảnh gallery ORL KHÔNG được căn theo mắt
        (khoảng cách hai mắt dao động 17–51 px, độ lệch chuẩn ~6 px), nên ép mọi ảnh truy vấn về 31.5 px
        làm tỉ lệ lệch với gallery. Thử trên 60 ảnh tổng hợp nghiêng ±20°: giữ tỉ lệ nhận đúng 44/60
        (PCA) như căn không gian mặt; ép 31.5 px chỉ còn 29/60.
    fixed_iod=True: đúng định nghĩa align_face, hai mắt cách nhau 31.5 px ở độ cao 49.5 px.

    Mắt được dò trên `region.face` (đã căn bằng không gian mặt nên dò ổn định hơn). Nếu mắt dò
    được không hợp lý (quá gần / quá xa / nghiêng quá 35°) thì giữ nguyên `region`."""
    rgb = np.asarray(img)
    x = pl.trace_preprocess(region.face)["equalized"]
    found = PT.detect(x, pb)
    Lf = np.array(found["mắt trái"]["center"], float)
    Rf = np.array(found["mắt phải"]["center"], float)
    d = Rf - Lf
    iod = float(np.hypot(*d))
    tilt = float(np.degrees(np.arctan2(d[1], d[0])))
    L, R = region.affine.to_orig(np.stack([Lf, Rf]))
    info = dict(region.info)
    eyes = {"eyes_face_before": (Lf.tolist(), Rf.tolist()), "eyes_orig": (L.tolist(), R.tolist()),
            "iod_face_before": iod, "method": "align_face"}
    if not (EYE_IOD_RANGE[0] <= iod <= EYE_IOD_RANGE[1]) or abs(tilt) > 35:
        info["align"] = {**info.get("align", {}), **eyes, "accepted": False,
                         "reason": f"mắt dò được không hợp lý (cách {iod:.0f} px, nghiêng {tilt:+.0f}°)"}
        return FaceResult(face=region.face, affine=region.affine, box=region.box, quad=region.quad,
                          how=region.how, aligned=region.aligned, score=region.score,
                          candidates=region.candidates, info=info)
    eye_y, eye_dist = (ORL_EYE_Y, ORL_EYE_DIST) if fixed_iod else ((Lf[1] + Rf[1]) / 2, iod)
    desired = desired_left_eye_for(eye_y, eye_dist)                      # tham số tương đối của align_face
    A, b = eye_affine(L, R, desired)                                     # ảnh gốc -> khung 92 x 112
    aff = Affine(A, b)
    # desired_left_eye là tỉ lệ nên dùng chung được cho khung phóng to s lần (xem crop_face).
    s = sample_scale(aff)
    face = shrink(align_face(rgb, L, R, size=(FACE_H * s, FACE_W * s), desired_left_eye=desired), s)
    eyes.update(eye_y=float(eye_y), eye_dist=float(eye_dist), desired_left_eye=tuple(map(float, desired)),
                fixed_iod=bool(fixed_iod))
    corners = np.array([[0, 0], [FACE_W, 0], [FACE_W, FACE_H], [0, FACE_H]], float)
    quad = aff.to_orig(corners)
    x0, y0 = quad.min(axis=0)
    x1, y1 = quad.max(axis=0)
    a0 = Affine.from_box(region.candidates[info["picked"]]["box"]) if region.candidates else region.affine
    info["align"] = {"roll": -aff.angle,
                     "shift_px": float(np.linalg.norm(aff.to_orig([[46, 56]])[0] - a0.to_orig([[46, 56]])[0])),
                     "scale_change": a0.scale / aff.scale, "accepted": True, **eyes,
                     "roll_dffs": info.get("align", {}).get("roll")}
    fh = float(np.linalg.norm(quad[3] - quad[0]))
    info["face_height_px"], info["zoom"] = fh, FACE_H / fh
    return FaceResult(face=face, affine=aff, box=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)), quad=quad,
                      how=region.how, aligned=True, score=region.score, candidates=region.candidates, info=info)


def manual(img, box):
    """Khung do người dùng chỉnh tay (không căn chỉnh), hoặc cả ảnh ORL đã cắt sẵn."""
    aff = Affine.from_box(box)
    corners = np.array([[0, 0], [FACE_W, 0], [FACE_W, FACE_H], [0, FACE_H]], float)
    return FaceResult(face=crop_face(img, aff), affine=aff, box=tuple(int(v) for v in box),
                      quad=aff.to_orig(corners), how="chỉnh tay", aligned=False, score=float("nan"))
