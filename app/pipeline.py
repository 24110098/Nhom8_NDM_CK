"""Ghi vết (trace) từng bước của các mô hình để app hiển thị.

Nguyên tắc: file này KHÔNG cài lại thuật toán. Mọi phép tính lõi gọi thẳng code của
nhóm trong src/ (tiền xử lý, LBP, PCA, LDA, k-NN, SVM, K-Means, DBSCAN). Ở đây chỉ
giữ lại các kết quả TRUNG GIAN để vẽ, và ghép các bước lại thành một luồng.

Không phụ thuộc Streamlit hay Plotly: kiểm thử bằng python app/test_pipeline.py.
"""
from pathlib import Path

import numpy as np

import services as sv
from src.classifiers import KNN, LinearSVM
from src.clustering import DBSCAN, Agglomerative, KMeans, pairwise_distances
from src.lbp import NEIGHBOR_OFFSETS, count_transitions, grid_histogram, lbp_basic, lbp_uniform, uniform_table
from src.pca import PCA
from src.preprocess import DEFAULT_SIZE, equalize_hist, flatten_images, resize, to_gray

UNIFORM_TABLE = uniform_table()
H, W = DEFAULT_SIZE                      # 112 x 92 của ORL
ASPECT = W / H                           # rộng / cao


# =========================== B1. Phát hiện khuôn mặt ===========================
_CASCADE = None


def _load_cascade():
    """Haar cascade của OpenCV. Trả về None nếu không có OpenCV hoặc thiếu file XML
    (một số bản OpenCV mới không kèm file; khi đó app cho chỉnh khung cắt bằng tay)."""
    global _CASCADE
    if _CASCADE is not None:
        return _CASCADE or None
    _CASCADE = False
    try:
        import cv2
        candidates = []
        if hasattr(cv2, "data"):
            candidates.append(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        candidates.append(Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml")
        for path in candidates:
            if path.exists():
                clf = cv2.CascadeClassifier(str(path))
                if not clf.empty():
                    _CASCADE = clf
                    break
    except ImportError:
        pass
    return _CASCADE or None


def detector_available():
    return _load_cascade() is not None


def fit_box_to_aspect(box, img_shape, scale=1.25):
    """Nới khung mặt theo tỉ lệ khung hình ORL (92:112), cắt cả trán và cằm như ảnh ORL.

    box = (x, y, w, h). Trả về khung mới nằm trong ảnh.
    """
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2 + 0.05 * h        # dời xuống chút để lấy cằm
    hh = h * scale
    ww = hh * ASPECT
    ih, iw = img_shape[:2]
    hh, ww = min(hh, ih), min(ww, iw)
    x0 = int(np.clip(cx - ww / 2, 0, iw - ww))
    y0 = int(np.clip(cy - hh / 2, 0, ih - hh))
    return x0, y0, int(ww), int(hh)


def default_box(img_shape):
    """Khung giữa ảnh theo tỉ lệ ORL, dùng khi không phát hiện được mặt."""
    ih, iw = img_shape[:2]
    hh = ih * 0.9
    ww = min(hh * ASPECT, iw * 0.9)
    hh = ww / ASPECT
    return int((iw - ww) / 2), int((ih - hh) / 2), int(ww), int(hh)


def detect_face(img):
    """Tìm khuôn mặt lớn nhất. Trả về (box, cách_tìm) với box = (x, y, w, h).

    cách_tìm: "haar" nếu phát hiện được, "giữa ảnh" nếu không (hoặc thiếu cascade).
    """
    gray = to_gray(img)
    clf = _load_cascade()
    if clf is not None:
        faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            return fit_box_to_aspect((x, y, w, h), gray.shape), "haar"
    return default_box(gray.shape), "giữa ảnh"


def crop(img, box):
    x, y, w, h = box
    return np.asarray(img)[y:y + h, x:x + w]


# =========================== B2. Tiền xử lý ===========================
def trace_preprocess(face):
    """Đúng thứ tự của src.preprocess.preprocess_image: xám -> resize -> cân bằng histogram."""
    gray = to_gray(face)
    resized = resize(gray, DEFAULT_SIZE)
    equalized = equalize_hist(resized)
    hist_before = np.bincount(resized.ravel(), minlength=256)
    hist_after = np.bincount(equalized.ravel(), minlength=256)
    return {
        "gray": gray, "resized": resized, "equalized": equalized,
        "hist_before": hist_before, "hist_after": hist_after,
        "cdf_before": np.cumsum(hist_before) / resized.size,
        "cdf_after": np.cumsum(hist_after) / equalized.size,
    }


def stream_input(pre, stream):
    """Ảnh đầu vào của một luồng từ kết quả trace_preprocess: FaceNet dùng ảnh xám đã resize
    92x112 nhưng CHƯA cân bằng histogram (mạng học trên ảnh tự nhiên); các luồng khác dùng ảnh đã cân bằng."""
    return pre["resized"] if stream == sv.FACENET else pre["equalized"]


# =========================== B3. LBP ===========================
def lbp_pixel(img, r, c):
    """Giải thích mã LBP tại pixel (r, c) của ảnh đã tiền xử lý (1 <= r < H-1).

    Đọc kết quả từ src.lbp.lbp_basic / lbp_uniform rồi dựng lại các bước trung gian
    (lân cận, bit, trọng số) để hiển thị; có kiểm tra khớp với kết quả của src.
    """
    img = np.asarray(img)
    r = int(np.clip(r, 1, img.shape[0] - 2))
    c = int(np.clip(c, 1, img.shape[1] - 2))
    patch = img[r - 1:r + 2, c - 1:c + 2].astype(int)
    center = patch[1, 1]
    neighbors = [int(img[r + dy, c + dx]) for dy, dx in NEIGHBOR_OFFSETS]
    bits = [int(g >= center) for g in neighbors]
    weights = [2 ** p for p in range(8)]
    code = int(lbp_basic(img)[r - 1, c - 1])
    assert code == sum(b * w for b, w in zip(bits, weights)), "Mã LBP không khớp src.lbp"
    return {
        "r": r, "c": c, "patch": patch, "center": int(center),
        "neighbors": neighbors, "bits": bits, "weights": weights, "code": code,
        "transitions": count_transitions(code), "uniform_label": int(UNIFORM_TABLE[code]),
        "is_uniform": count_transitions(code) <= 2,
        "offsets": NEIGHBOR_OFFSETS,
    }


def trace_lbp(img, grid=(7, 7)):
    """Ảnh mã LBP và histogram từng ô (dạng ma trận ô x bin) bằng src.lbp."""
    codes_basic = lbp_basic(img)
    codes_uni = lbp_uniform(img)
    feat = grid_histogram(codes_uni, grid)
    hists = feat.reshape(grid[0] * grid[1], -1)
    h, w = codes_uni.shape
    ys = np.linspace(0, h, grid[0] + 1).astype(int)
    xs = np.linspace(0, w, grid[1] + 1).astype(int)
    return {"codes_basic": codes_basic, "codes_uniform": codes_uni, "feature": feat,
            "hists": hists, "ys": ys, "xs": xs, "grid": grid}


# =========================== B4–B5. PCA / LDA ===========================
def trace_pca(bank, img, ks=(1, 5, 10, 20, 50, 100, 200)):
    """Trừ mặt trung bình, chiếu lên eigenface, tái tạo tăng dần (bank.pca của src)."""
    x = flatten_images(img[None])[0]
    pca = bank.pca
    centered = x - pca.mean_
    coeffs = pca.transform(x[None])[0]
    ks = [k for k in ks if k <= pca.n_components_]
    recons = {k: np.clip(pca.mean_ + coeffs[:k] @ pca.components_[:k], 0, 1).reshape(bank.shape) for k in ks}
    errors = {k: float(np.mean((recons[k].ravel() - x) ** 2)) for k in ks}
    return {"x": x.reshape(bank.shape), "mean": pca.mean_.reshape(bank.shape),
            "centered": centered.reshape(bank.shape), "coeffs": coeffs,
            "recons": recons, "errors": errors}


SPACE_STREAM = {"PCA": "PCA", "LDA": "LDA", "LBP": "LBP + PCA", "LBP + PCA": "LBP + PCA"}
_FACENET_PCA3 = {}


def _facenet_pca3(bank):
    """PCA 3 chiều (src.pca) của 320 embedding FaceNet gallery, chỉ để VẼ (phân lớp vẫn dùng đủ 512 chiều)."""
    key = id(bank)
    if key not in _FACENET_PCA3:
        _FACENET_PCA3[key] = PCA(3).fit(sv.gallery_features(bank, sv.FACENET))
    return _FACENET_PCA3[key]


def embed3d(bank, stream, img=None, extra_imgs=None):
    """Toạ độ 3 chiều đầu của gallery trong không gian của luồng (PCA, LDA hoặc LBP+PCA).

    Luồng LBP (không giảm chiều) được vẽ trong không gian LBP+PCA.
    Luồng FaceNet (512 chiều) được vẽ bằng PCA 3 chiều của các embedding gallery;
    khi đó img và extra_imgs là ảnh xám CHƯA cân bằng histogram (xem stream_input).
    Trả về (G3, q3 hoặc None, E3 hoặc None) cho gallery, ảnh truy vấn, ảnh đã đăng ký.
    """
    if stream == sv.FACENET:
        p3 = _facenet_pca3(bank)
        G3 = p3.transform(sv.gallery_features(bank, sv.FACENET))
        q3 = p3.transform(sv.extract(bank, stream, img[None]))[0] if img is not None else None
        E3 = p3.transform(sv.extract(bank, stream, np.stack(extra_imgs))) if extra_imgs else None
        return G3, q3, E3
    s = SPACE_STREAM[stream]
    G3 = bank.gallery[s][:, :3]
    q3 = sv.extract(bank, s, img[None], 3)[0] if img is not None else None
    E3 = sv.extract(bank, s, np.stack(extra_imgs), 3) if extra_imgs else None
    return G3, q3, E3


# =========================== B6. Phân lớp ===========================
def enrolled_names(enrolled):
    return [e[0] for e in enrolled or []]


def enrolled_images(enrolled, stream=None):
    """Ảnh của các khuôn mặt đã đăng ký, đúng loại đầu vào của luồng.

    Mỗi phần tử enrolled là (tên, ảnh đã cân bằng) hoặc (tên, ảnh đã cân bằng, ảnh chưa cân bằng).
    FaceNet lấy ảnh chưa cân bằng nếu có (ảnh đăng ký từ bản app cũ chỉ có ảnh đã cân bằng)."""
    if stream == sv.FACENET:
        return [e[2] if len(e) > 2 else e[1] for e in enrolled or []]
    return [e[1] for e in enrolled or []]


def gallery_with_enrolled(bank, stream, k_dim, enrolled):
    """Đặc trưng + tên + ảnh hiển thị của gallery ORL cộng các khuôn mặt đã đăng ký.

    enrolled: list (tên, ảnh_đã_tiền_xử_lý[, ảnh chưa cân bằng cho FaceNet]). Mô hình giảm chiều
    KHÔNG học lại; ảnh mới chỉ được chiếu vào không gian sẵn có (giống thêm người vào CSDL của hệ thống thật).
    """
    G = sv.gallery_features(bank, stream, k_dim)
    names = np.array([f"Người {i + 1}" for i in bank.y_train], dtype=object)
    thumbs = list(bank.images_raw_train)
    if enrolled:
        E = sv.extract(bank, stream, np.stack(enrolled_images(enrolled, stream)), k_dim)
        G = np.vstack([G, E])
        names = np.concatenate([names, np.array(enrolled_names(enrolled), dtype=object)])
        thumbs += enrolled_images(enrolled)
    return G, names, thumbs


def classify(bank, img, stream, classifier="k-NN", k_dim=None, k_nn=1, n_show=5,
             enrolled=None, threshold=None):
    """Nhận dạng một khuôn mặt đã tiền xử lý bằng KNN / LinearSVM của src.

    img: ảnh đầu vào của luồng (stream_input): FaceNet nhận ảnh chưa cân bằng histogram.

    threshold: nếu khoảng cách tới láng giềng gần nhất > threshold thì báo "người lạ".
    Ném NotImplementedError khi chọn bộ phân lớp nhóm chưa cài.
    """
    G, names, thumbs = gallery_with_enrolled(bank, stream, k_dim, enrolled)
    q = sv.extract(bank, stream, img[None], k_dim)
    metric = sv.default_metric(stream)
    uniq, y_int = np.unique(names, return_inverse=True)

    finder = KNN(k=min(n_show, len(G)), metric=metric).fit(G, y_int)
    dists, idx = finder.kneighbors(q)
    dists, idx = dists[0], idx[0]

    scores = None
    if classifier == "k-NN":
        pred = KNN(k=k_nn, metric=metric).fit(G, y_int).predict(q)[0]
        # "Phiếu bầu" của k láng giềng, để vẽ biểu đồ.
        votes = {}
        for j in idx[:k_nn]:
            votes[names[j]] = votes.get(names[j], 0) + 1
        scores = votes
    elif classifier == "SVM tuyến tính":
        svm = sv.fitted_svm(G, y_int, sv.default_params(bank, stream)["lr"])
        pred = svm.predict(q)[0]
        if hasattr(svm, "decision_function"):
            s = np.asarray(svm.decision_function(q))[0]
            top = np.argsort(s)[::-1][:5]
            scores = {uniq[t]: float(s[t]) for t in top}
    else:
        raise ValueError(f"Bộ phân lớp không hợp lệ: {classifier}")

    stranger = threshold is not None and dists[0] > threshold
    return {"pred": str(uniq[pred]), "stranger": bool(stranger), "neighbors": idx,
            "distances": dists, "names": names, "thumbs": thumbs, "scores": scores,
            "metric": metric,
            "dist_label": "d² (Euclid bình phương)" if metric == "euclidean" else f"d ({metric})"}


def calibrate_threshold(bank, stream, k_dim=None):
    """Chọn ngưỡng "người lạ" từ dữ liệu, không đoán tay.

    - Người quen: khoảng cách láng giềng gần nhất của các ảnh giữ lại tới gallery.
    - Người lạ (mô phỏng): với mỗi người p, bỏ hết ảnh của p khỏi gallery rồi đo
      khoảng cách láng giềng gần nhất của ảnh giữ lại của p.
    Ngưỡng = giá trị tách hai nhóm tốt nhất (cực đại trung bình hai tỉ lệ đúng).
    """
    G = sv.gallery_features(bank, stream, k_dim)
    Q = sv.extract(bank, stream, sv.stream_images(bank, stream), k_dim)
    metric = sv.default_metric(stream)
    known = KNN(k=1, metric=metric).fit(G, bank.y_train).kneighbors(Q)[0][:, 0]
    unknown = np.empty(len(Q))
    for p in np.unique(bank.y_test):
        keep = bank.y_train != p
        rows = bank.y_test == p
        unknown[rows] = KNN(k=1, metric=metric).fit(G[keep], bank.y_train[keep]).kneighbors(Q[rows])[0][:, 0]
    cand = np.unique(np.concatenate([known, unknown]))
    bal = [((known <= t).mean() + (unknown > t).mean()) / 2 for t in cand]
    best = int(np.argmax(bal))
    return {"threshold": float(cand[best]), "balanced_accuracy": float(bal[best]),
            "known": known, "unknown": unknown}


# =========================== B7. Phân cụm ===========================
def query_cluster(bank, img, stream, k_dim=50, method="K-Means", n_clusters=40,
                  eps=None, min_samples=4):
    """Khuôn mặt mới rơi vào cụm nào (mô hình phân cụm fit trên gallery bằng src).

    K-Means: tâm gần nhất (KMeans.predict).
    Ward   : cụm mà khi thêm điểm mới vào thì tổng bình phương trong cụm tăng ít nhất:
             Δ_c = n_c / (n_c + 1) · ‖q − μ_c‖²  (cùng tiêu chí Ward dùng để gộp cụm).
    DBSCAN : đếm láng giềng trong bán kính eps của điểm mới:
             >= min_samples (tính cả nó) -> sẽ là điểm LÕI; nằm trong eps của một điểm lõi
             -> điểm BIÊN của cụm đó; còn lại -> NHIỄU.
    """
    F = sv.gallery_features(bank, stream, k_dim)
    q = sv.extract(bank, stream, img[None], k_dim)
    if method == "K-Means":
        km = KMeans(n_clusters=n_clusters, n_init=5, seed=0).fit(F)
        c = int(km.predict(q)[0])
        members = np.flatnonzero(km.labels_ == c)
        return {"cluster": c, "status": "thuộc cụm", "members": members, "labels": km.labels_}
    if method == sv.WARD:
        labels = Agglomerative(n_clusters=n_clusters).fit(F).labels_
        ids = np.unique(labels)
        n_c = np.array([(labels == c).sum() for c in ids], float)
        mu = np.stack([F[labels == c].mean(axis=0) for c in ids])
        cost = n_c / (n_c + 1) * np.sum((mu - q) ** 2, axis=1)
        c = int(ids[np.argmin(cost)])
        members = np.flatnonzero(labels == c)
        return {"cluster": c, "status": "thuộc cụm", "members": members, "labels": labels,
                "ward_cost": float(cost.min())}
    metric = sv.cluster_metric(stream)
    if eps is None:
        from src.clustering import k_distance
        eps = float(np.median(k_distance(F, min_samples, metric)))
    db = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(F)
    d = pairwise_distances(np.vstack([F, q]), metric)[-1, :-1]
    near = np.flatnonzero(d <= eps)
    core_near = near[db.core_sample_mask_[near]]
    if len(near) + 1 >= min_samples:
        status = "điểm lõi"
    elif len(core_near):
        status = "điểm biên"
    else:
        status = "nhiễu"
    cluster = -1
    if len(core_near):
        cluster = int(db.labels_[core_near[np.argmin(d[core_near])]])
    elif len(near):
        cluster = int(db.labels_[near[np.argmin(d[near])]])
    if status == "nhiễu":
        cluster = -1
    members = np.flatnonzero(db.labels_ == cluster) if cluster >= 0 else near
    return {"cluster": cluster, "status": status, "members": members, "labels": db.labels_,
            "eps": eps, "n_near": int(len(near))}


# =========================== Trang "Mô hình 3D" ===========================
def pca_toy(bank, pixels=((40, 30), (40, 62), (85, 46)), n_people=6):
    """PCA trên đám mây điểm THẬT nhưng chỉ 3 chiều: cường độ của 3 pixel
    (mặc định: mắt trái, mắt phải, miệng) trên ảnh của vài người. Dùng src.pca.PCA.

    Trả về điểm gốc, điểm đã trừ trung bình, các trục chính, và hình chiếu xuống
    mặt phẳng (2 trục) / đường thẳng (1 trục) biểu diễn lại trong 3D.
    """
    keep = bank.y_train < n_people
    imgs = bank.images_train[keep].astype(float) / 255.0
    X = np.stack([imgs[:, r, c] for r, c in pixels], axis=1)
    pca = PCA(3).fit(X)
    Z = pca.transform(X)
    Xc = X - pca.mean_
    plane = Z[:, :2] @ pca.components_[:2]          # đã trừ trung bình, nằm trên mặt phẳng PC1-PC2
    line = Z[:, :1] @ pca.components_[:1]
    return {"X": X, "Xc": Xc, "mean": pca.mean_, "components": pca.components_,
            "std": np.sqrt(pca.explained_variance_), "ratio": pca.explained_variance_ratio_,
            "plane": plane, "line": line, "y": bank.y_train[keep], "pixels": pixels}


def people_subset(bank, n_people=8):
    keep = bank.y_train < n_people
    return keep, bank.y_train[keep]


def pca_vs_lda(bank, n_people=8):
    """Cùng nhóm người trong 3D của PCA và LDA, kèm tỉ số tán xạ (giữa lớp / trong lớp)."""
    keep, y = people_subset(bank, n_people)
    out = {"y": y}
    for s in ("PCA", "LDA"):
        Z = bank.gallery[s][keep, :3]
        mu = Z.mean(axis=0)
        sw = sum(((Z[y == c] - Z[y == c].mean(axis=0)) ** 2).sum() for c in np.unique(y))
        sb = sum((y == c).sum() * ((Z[y == c].mean(axis=0) - mu) ** 2).sum() for c in np.unique(y))
        out[s] = Z
        out[s + "_ratio"] = float(sb / sw)
    return out


def knn_3d(bank, n_people=8, query_index=0, k=5):
    """k-NN của src chạy THẲNG trên toạ độ PCA 3D (để quả cầu bán kính có nghĩa hình học)."""
    keep, y = people_subset(bank, n_people)
    G = bank.gallery["PCA"][keep, :3]
    test_keep = bank.y_test < n_people
    Q = sv.extract(bank, "PCA", bank.images_test[test_keep], 3)
    qi = int(np.clip(query_index, 0, len(Q) - 1))
    knn = KNN(k=k, metric="euclidean").fit(G, y)
    d, idx = knn.kneighbors(Q[qi:qi + 1])
    return {"G": G, "y": y, "q": Q[qi], "q_label": int(bank.y_test[test_keep][qi]),
            # KNN của src trả về khoảng cách Euclid BÌNH PHƯƠNG; lấy căn để làm bán kính quả cầu.
            "neighbors": idx[0], "distances": np.sqrt(d[0]), "pred": int(knn.predict(Q[qi:qi + 1])[0]),
            "n_queries": len(Q)}


def kmeans_history(X, n_clusters, max_steps=15, seed=0):
    """Trạng thái K-Means của src sau từng vòng lặp, để làm hoạt ảnh.

    Chạy src.clustering.KMeans với n_init=1 và max_iter = t: cùng seed nên cùng khởi tạo
    k-means++, kết quả là trạng thái thật sau đúng t vòng. Bước 0 = tâm khởi tạo.
    """
    X = np.asarray(X, dtype=float)
    init = KMeans(n_clusters=n_clusters, n_init=1, seed=seed)
    centers0 = init._init_centers(X, np.random.default_rng(seed))
    from src.classifiers import euclidean_distances
    D0 = euclidean_distances(X, centers0)
    history = [{"t": 0, "labels": D0.argmin(axis=1), "centers": centers0,
                "inertia": float(D0.min(axis=1).sum())}]
    for t in range(1, max_steps + 1):
        km = KMeans(n_clusters=n_clusters, n_init=1, max_iter=t, seed=seed).fit(X)
        history.append({"t": t, "labels": km.labels_, "centers": km.cluster_centers_.copy(),
                        "inertia": float(km.inertia_)})
        if np.array_equal(history[-1]["labels"], history[-2]["labels"]) and t > 1:
            break
    return history


def ward_3d(X, n_clusters):
    """Phân cấp Ward của src (Agglomerative, nhóm tự cài) trên toạ độ 3D, kèm nhãn sau MỖI lần gộp
    để làm hoạt ảnh. steps[s] = nhãn khi còn N − s cụm (s = 0: mỗi điểm một cụm)."""
    X = np.asarray(X, dtype=float)
    ag = Agglomerative(n_clusters=n_clusters).fit(X)
    return {"labels": ag.labels_, "merges": ag.merges_, "steps": merge_steps(ag.merges_, len(X))}


def merge_steps(merges, n):
    """Dựng lại nhãn cụm sau từng lần gộp từ bảng merges_ (nút mới của bước s có số hiệu n + s)."""
    owner = np.arange(n)                        # cụm hiện tại (số hiệu nút) của từng điểm
    steps = [owner.copy()]
    for s, (a, b, _, _) in enumerate(merges):
        owner[(owner == int(a)) | (owner == int(b))] = n + s
        steps.append(owner.copy())
    return steps


def dbscan_3d(X, eps, min_samples):
    """DBSCAN của src trên toạ độ 3D (minh hoạ quả cầu eps). Ném NotImplementedError nếu chưa cài."""
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X)
    core = np.asarray(db.core_sample_mask_, dtype=bool)
    labels = np.asarray(db.labels_)
    kind = np.where(core, "lõi", np.where(labels >= 0, "biên", "nhiễu"))
    return {"labels": labels, "core": core, "kind": kind}