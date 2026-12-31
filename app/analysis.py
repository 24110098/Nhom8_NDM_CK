"""Thông số phân tích cho app: chất lượng ảnh, đặc trưng, độ tin cậy, thời gian xử lý,
báo cáo phân lớp, phân tích người quen / người lạ, phân tích số chiều và phân cụm.

Mọi mô hình và độ đo lõi gọi từ src/ (KNN, KMeans, metrics...). File này chỉ ghép
và tóm tắt số liệu để hiển thị. Không phụ thuộc Streamlit.
"""
import time

import numpy as np

import pipeline as pl
import services as sv
from src import metrics
from src.classifiers import KNN
from src.lbp import grid_histogram, lbp_uniform
from src.preprocess import flatten_images

PATTERN_NAMES = None


# =================================================================== thống kê từng bước
def image_stats(img):
    """Thống kê một ảnh xám uint8: trung bình, độ lệch chuẩn (tương phản RMS), dải động, entropy."""
    a = np.asarray(img, float)
    hist = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256) / a.size
    nz = hist[hist > 0]
    return {"mean": float(a.mean()), "std": float(a.std()), "min": int(a.min()), "max": int(a.max()),
            "range": int(a.max() - a.min()), "entropy": float(-(nz * np.log2(nz)).sum()),
            "levels": int((hist > 0).sum())}


def lbp_stats(lb):
    """Tỉ lệ mẫu uniform, entropy histogram, độ thưa của vector, 5 mẫu phổ biến nhất."""
    codes = lb["codes_uniform"]
    counts = np.bincount(codes.ravel(), minlength=59)
    p = counts / counts.sum()
    nz = p[p > 0]
    top = np.argsort(counts)[::-1][:5]
    return {"uniform_ratio": float(1 - p[58]), "entropy": float(-(nz * np.log2(nz)).sum()),
            "dims": int(lb["feature"].size), "nonzero": float(np.mean(lb["feature"] > 0)),
            "top": [(int(t), float(p[t])) for t in top]}


def pca_stats(bank, tp, k):
    """Phương sai giữ lại với k thành phần, sai số tái tạo, PSNR và DFFS.

    DFFS (distance from face space) = ||x − x̂_k||: ảnh càng "không giống mặt" (hoặc khác xa
    gallery về ánh sáng, góc chụp) thì càng xa không gian mặt.
    """
    k = int(min(k, bank.pca.n_components_))
    x = tp["x"].ravel()
    xh = np.clip(bank.pca.mean_ + tp["coeffs"][:k] @ bank.pca.components_[:k], 0, 1)
    mse = float(np.mean((x - xh) ** 2))
    return {"k": k, "variance": float(bank.pca.explained_variance_ratio_[:k].sum()), "mse": mse,
            "psnr": float(10 * np.log10(1.0 / max(mse, 1e-12))), "dffs": float(np.linalg.norm(x - xh)),
            "energy_top3": float(np.sum(tp["coeffs"][:3] ** 2) / max(np.sum(tp["coeffs"] ** 2), 1e-12))}


def gallery_dffs(bank, k):
    """DFFS của các ảnh giữ lại (ảnh mặt ORL thật) để so sánh với khuôn mặt đang xét."""
    X = flatten_images(bank.images_test)
    Z = bank.pca.transform(X)[:, :k]
    Xh = np.clip(bank.pca.mean_ + Z @ bank.pca.components_[:k], 0, 1)
    return np.linalg.norm(X - Xh, axis=1)


def timed_steps(bank, face, stream, k_dim, classifier="k-NN", k_nn=1, enrolled=None, repeat=3):
    """Thời gian (ms) từng bước cho MỘT khuôn mặt, lấy trung vị của `repeat` lần đo."""
    def ms(fn):
        ts = []
        out = None
        for _ in range(repeat):
            t = time.perf_counter()
            out = fn()
            ts.append((time.perf_counter() - t) * 1000)
        return out, float(np.median(ts))

    tr, t_pre = ms(lambda: pl.trace_preprocess(face))
    pre = tr["equalized"]
    _, t_lbp = ms(lambda: grid_histogram(lbp_uniform(pre), sv.lbp_grid(bank, stream)))
    _, t_pca = ms(lambda: bank.pca.transform(flatten_images(pre[None])))
    _, t_lda = ms(lambda: bank.fisher.transform(flatten_images(pre[None])))
    out = {"Tiền xử lý": t_pre, "LBP": t_lbp, "Chiếu PCA": t_pca, "Chiếu LDA": t_lda}
    if stream == sv.FACENET:
        # use_cache=False: đo thời gian chạy mạng thật, không lấy embedding đã nhớ.
        from src.facenet import FaceNet
        fn = FaceNet(use_cache=False).fit()
        _, out["FaceNet (mạng)"] = ms(lambda: fn.transform(tr["resized"]))
    try:
        x_in = pl.stream_input(tr, stream)
        _, t_cls = ms(lambda: pl.classify(bank, x_in, stream, classifier, k_dim, k_nn, enrolled=enrolled))
    except NotImplementedError:
        t_cls = float("nan")
    out[f"Phân lớp ({stream})"] = t_cls
    return out


def confidence(res):
    """Độ tin cậy của dự đoán k-NN theo tỉ số khoảng cách.

    d1 = khoảng cách tới ảnh gần nhất; d2 = khoảng cách tới ảnh gần nhất của MỘT NGƯỜI KHÁC.
    tin cậy = 1 − d1/d2 (0: hai người gần như ngang nhau, càng gần 1 càng chắc chắn).
    """
    names, d, idx = res["names"], res["distances"], res["neighbors"]
    first = names[idx[0]]
    d1 = float(d[0])
    other = [float(dist) for j, dist in zip(idx, d) if names[j] != first]
    if not other:
        return {"d1": d1, "d2": float("nan"), "ratio": float("nan"), "confidence": 1.0, "runner_up": "-"}
    j2 = next(j for j in idx if names[j] != first)
    d2 = other[0]
    ratio = d1 / d2 if d2 > 0 else 1.0
    return {"d1": d1, "d2": d2, "ratio": ratio, "confidence": float(np.clip(1 - ratio, 0, 1)),
            "runner_up": str(names[j2])}


# =================================================================== báo cáo phân lớp
def holdout_report(bank, stream, k_dim=None, k_nn=1):
    """Đánh giá k-NN của src trên 80 ảnh giữ lại: accuracy, P/R/F1 macro, ma trận nhầm lẫn,
    P/R/F1 từng người, các cặp hay nhầm, thời gian mỗi ảnh."""
    G = sv.gallery_features(bank, stream, k_dim)
    t0 = time.perf_counter()
    if stream == sv.FACENET:
        # Bỏ bộ đệm embedding để ms/ảnh là thời gian chạy mạng thật (bộ đệm làm số gần 0, sai lệch).
        from src.facenet import FaceNet
        Q = FaceNet(use_cache=False).fit().transform(sv.stream_images(bank, stream))
    else:
        Q = sv.extract(bank, stream, sv.stream_images(bank, stream), k_dim)
    t_feat = (time.perf_counter() - t0) * 1000 / len(Q)
    t0 = time.perf_counter()
    pred = KNN(k=k_nn, metric=sv.default_metric(stream)).fit(G, bank.y_train).predict(Q)
    t_cls = (time.perf_counter() - t0) * 1000 / len(Q)
    C = len(np.unique(bank.y_train))
    y = bank.y_test
    M = metrics.confusion_matrix(y, pred, C)
    p, r, f = metrics.precision_recall_f1(y, pred, C)
    tp = np.diag(M).astype(float)
    col, row = M.sum(axis=0), M.sum(axis=1)
    pc = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    rc = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    fc = np.divide(2 * pc * rc, pc + rc, out=np.zeros_like(tp), where=(pc + rc) > 0)
    off = M.copy()
    np.fill_diagonal(off, 0)
    pairs = [(int(i), int(j), int(off[i, j])) for i, j in zip(*np.nonzero(off))]
    pairs.sort(key=lambda t: -t[2])
    wrong = np.flatnonzero(pred != y)
    return {"accuracy": metrics.accuracy(y, pred), "precision": p, "recall": r, "f1": f,
            "confusion": M, "per_class": {"precision": pc, "recall": rc, "f1": fc},
            "pairs": pairs, "wrong": wrong, "pred": pred, "dims": int(G.shape[1]),
            "ms_feature": t_feat, "ms_classify": t_cls}


def compare_streams(bank, k_nn=None):
    """Bảng so sánh các luồng (4 luồng, thêm FaceNet nếu đã cài): số chiều, accuracy, P/R/F1, thời gian, độ tách người quen/lạ (d').

    Số chiều lấy theo sv.default_params; k_nn = None thì k cũng vậy (mỗi luồng một k do validation chọn)."""
    rows = []
    for s in sv.STREAMS:
        p = sv.default_params(bank, s)
        k, k_s = p["k_dim"], k_nn or p["k"]
        rep = holdout_report(bank, s, k, k_s)
        gi = genuine_impostor(bank, s, k)
        thr = pl.calibrate_threshold(bank, s, k)
        rows.append({"Luồng": s, "Số chiều": rep["dims"], "k": k_s, "Accuracy": rep["accuracy"],
                     "Precision": rep["precision"], "Recall": rep["recall"], "F1 macro": rep["f1"],
                     "ms/ảnh": rep["ms_feature"] + rep["ms_classify"], "d'": gi["d_prime"], "EER": gi["eer"],
                     "Phát hiện người lạ": thr["balanced_accuracy"]})
    return rows


# =================================================================== người quen / người lạ
def genuine_impostor(bank, stream, k_dim=None):
    """Phân bố khoảng cách giữa ẢNH GIỮ LẠI (chưa dùng khi huấn luyện) và ảnh gallery:
    cặp CÙNG người (genuine, 80 × 8 = 640 cặp) và KHÁC người (impostor, 80 × 312 cặp).

    Không dùng cặp gallery–gallery vì PCA/LDA đã học trên chính các ảnh đó (LDA sẽ đẹp giả tạo).
    d' = |μ_imp − μ_gen| / sqrt((σ_gen² + σ_imp²) / 2): càng lớn hai phân bố càng tách.
    FAR(t) = tỉ lệ cặp khác người có d ≤ t (nhận nhầm); FRR(t) = tỉ lệ cặp cùng người có d > t
    (từ chối nhầm). EER = giá trị tại đó FAR = FRR.
    """
    G = sv.gallery_features(bank, stream, k_dim)
    Q = sv.extract(bank, stream, sv.stream_images(bank, stream), k_dim)
    finder = KNN(k=len(G), metric=sv.default_metric(stream)).fit(G, bank.y_train)
    D, idx = finder.kneighbors(Q)                      # khoảng cách tới MỌI ảnh gallery (đã sắp)
    full = np.empty_like(D)
    np.put_along_axis(full, idx, D, axis=1)            # đưa về đúng thứ tự gallery
    same = bank.y_test[:, None] == bank.y_train[None, :]
    gen, imp = full[same], full[~same]
    d_prime = abs(imp.mean() - gen.mean()) / np.sqrt((gen.var() + imp.var()) / 2)
    ts = np.quantile(np.concatenate([gen, imp]), np.linspace(0, 1, 201))
    far = np.array([(imp <= t).mean() for t in ts])
    frr = np.array([(gen > t).mean() for t in ts])
    e = int(np.argmin(np.abs(far - frr)))
    return {"genuine": gen, "impostor": imp, "d_prime": float(d_prime), "thresholds": ts, "far": far,
            "frr": frr, "eer": float((far[e] + frr[e]) / 2), "eer_threshold": float(ts[e])}


# =================================================================== số chiều
def accuracy_surface(bank, stream, dims, ks=(1, 3, 5, 7)):
    """Accuracy k-NN trên ảnh giữ lại theo (số chiều, k): dữ liệu cho bề mặt 3D."""
    top = sv.max_dim(bank, stream) or max(dims)
    dims = [d for d in dims if d <= top]
    Z = np.array([[sv.holdout_scores(bank, stream, d, k)[0] for d in dims] for k in ks])
    return {"dims": dims, "ks": list(ks), "acc": Z}


# =================================================================== phân cụm
def kmeans_vs_k(bank, stream, k_dim, Ks, method="K-Means"):
    """Silhouette, RI, ARI, purity theo số cụm K, cho K-Means hoặc phân cấp Ward (src)."""
    rows = []
    for K in Ks:
        out = sv.cluster(bank, stream, method, int(K), k_dim)
        rows.append({"K": int(K), **out["scores"]})
    return rows