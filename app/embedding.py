"""Trực quan hoá không gian đặc trưng (mục 4.2) cho app: PCA, kernel PCA, t-SNE, UMAP.
Có thêm embedding FaceNet (nâng cao 4.1) nếu máy đã cài torch + facenet-pytorch.

Cùng cách làm với notebook 07:
- Dùng đủ 400 ảnh (gallery + ảnh giữ lại của bank). Chọn n người để VẼ; các không gian (PCA, LDA,
  kernel PCA) được HỌC trên những người còn lại, nên LDA không thấy nhãn của các điểm được vẽ.
- Kernel PCA dùng src.kernel_pca.KernelPCA (nhóm tự cài; ném NotImplementedError nếu chưa cài).
- t-SNE dùng sklearn.manifold.TSNE, UMAP dùng gói umap-learn (tuỳ chọn), đúng như hướng dẫn mục 4.2:
  chỉ để NHÌN, không dùng làm đặc trưng.

Không phụ thuộc Streamlit.
"""
import time

import numpy as np

from src.classifiers import euclidean_distances
from src.kernel_pca import KernelPCA, median_gamma
from src.lbp import lbp_features
from src.lda import Fisherfaces
from src.pca import PCA
from src.preprocess import flatten_images

FEATURES = ["Pixel → PCA 50", "LBP → PCA 50", "LDA (Fisherfaces)"]
FACENET_FEATURE = "FaceNet 512 (pretrained)"
try:                                                  # luồng (v): chỉ khi đã cài torch + facenet-pytorch
    import services as _sv
    if _sv.FACENET in _sv.STREAMS:
        FEATURES.append(FACENET_FEATURE)
except Exception:
    pass
METHODS = ["PCA", "Kernel PCA", "t-SNE", "UMAP"]

try:
    import umap as _umap                              # pip install umap-learn
except Exception:                                    # gói không có hoặc lỗi phụ thuộc
    _umap = None


def umap_available():
    return _umap is not None


def all_images(bank):
    """Đủ 400 ảnh đã tiền xử lý và nhãn (gallery + ảnh giữ lại)."""
    imgs = np.concatenate([bank.images_train, bank.images_test])
    y = np.concatenate([bank.y_train, bank.y_test])
    return imgs, y


def features(bank, n_show=12, lbp_cache=None):
    """Đặc trưng của n_show người đầu (đem vẽ), với các không gian học trên những người còn lại.

    Trả về (dict tên -> ma trận đặc trưng của người được vẽ, nhãn của người được vẽ, thông tin)."""
    imgs, y = all_images(bank)
    show = y < n_show
    fit = ~show
    C_fit = len(np.unique(y[fit]))
    X_pix = flatten_images(imgs)
    X_lbp = lbp_cache if lbp_cache is not None else lbp_features(imgs, grid=bank.grid, variant="uniform")
    pca_pix = PCA(n_components=50).fit(X_pix[fit])
    pca_lbp = PCA(n_components=50).fit(X_lbp[fit])
    n_lda = C_fit - 1
    ff = Fisherfaces(n_pca=min(150, int(fit.sum()) - C_fit), n_components=n_lda).fit(X_pix[fit], y[fit])
    F = {
        "Pixel → PCA 50": pca_pix.transform(X_pix[show]),
        "LBP → PCA 50": pca_lbp.transform(X_lbp[show]),
        "LDA (Fisherfaces)": ff.transform(X_pix[show]),
    }
    if FACENET_FEATURE in FEATURES:
        # FaceNet không học gì từ ORL nên không cần tách người học / người vẽ; nhận ảnh GỐC (chưa cân bằng).
        from src.facenet import FaceNet
        raw = np.concatenate([bank.images_raw_train, bank.images_raw_test])
        F[FACENET_FEATURE] = FaceNet().fit().transform(raw[show])
    info = {"n_show": int(n_show), "n_fit_people": int(C_fit), "n_points": int(show.sum()), "lda_dims": int(n_lda)}
    return F, y[show], info


def embed(F, method, dims=3, param=None, seed=0):
    """Chiếu ma trận đặc trưng F xuống `dims` chiều. Trả về (toạ độ, thông tin).

    param: Kernel PCA -> hệ số nhân với gamma trung vị; t-SNE -> perplexity; UMAP -> n_neighbors."""
    t0 = time.perf_counter()
    F = np.asarray(F, float)
    info = {}
    if method == "PCA":
        Z = PCA(n_components=dims).fit(F).transform(F)
    elif method == "Kernel PCA":
        g = median_gamma(F) * (param or 1.0)
        Z = KernelPCA(n_components=dims, gamma=g).fit_transform(F)       # NotImplementedError nếu chưa cài
        info["gamma"] = g
    elif method == "t-SNE":
        from sklearn.manifold import TSNE
        perp = float(param or 10)
        perp = min(perp, (len(F) - 1) / 3.0)
        Z = TSNE(n_components=dims, perplexity=perp, init="pca", random_state=seed).fit_transform(F)
        info["perplexity"] = perp
    elif method == "UMAP":
        if _umap is None:
            raise ImportError("Chưa cài umap-learn (python -m pip install umap-learn)")
        nn = int(param or 10)
        Z = _umap.UMAP(n_components=dims, n_neighbors=nn, min_dist=0.1, random_state=seed).fit_transform(F)
        info["n_neighbors"] = nn
    else:
        raise ValueError(method)
    Z = np.asarray(Z, float)
    Z = Z - Z.mean(axis=0)
    info["seconds"] = time.perf_counter() - t0
    return Z, info


def nn_accuracy(Z, labels):
    """1-NN bỏ-một-ra trong không gian chiếu: ảnh gần nhất (không tính chính nó) có cùng người không."""
    D = euclidean_distances(Z, Z)
    np.fill_diagonal(D, np.inf)
    return float(np.mean(np.asarray(labels)[D.argmin(axis=1)] == labels))


def trust(F, Z, k=5):
    """Trustworthiness (scikit-learn): láng giềng trong không gian chiếu có đúng là láng giềng gốc không."""
    from sklearn.manifold import trustworthiness
    return float(trustworthiness(F, Z, n_neighbors=k))


def separation(Z, labels):
    """Tỉ số tán xạ giữa lớp / trong lớp trong không gian chiếu (lớn = các người tách nhau)."""
    Z, labels = np.asarray(Z, float), np.asarray(labels)
    mu = Z.mean(axis=0)
    sw = sum(((Z[labels == c] - Z[labels == c].mean(axis=0)) ** 2).sum() for c in np.unique(labels))
    sb = sum((labels == c).sum() * ((Z[labels == c].mean(axis=0) - mu) ** 2).sum() for c in np.unique(labels))
    return float(sb / max(sw, 1e-12))


def compare(F_all, labels, dims=2, params=None, seed=0):
    """Bảng so sánh mọi (đặc trưng, phương pháp). Phương pháp chưa cài / thiếu gói được ghi chú thay vì lỗi."""
    params = params or {}
    rows = []
    for fname, F in F_all.items():
        for m in METHODS:
            row = {"Đặc trưng": fname, "Phương pháp": m}
            try:
                Z, inf = embed(F, m, dims, params.get(m), seed)
                row.update({"1-NN": round(nn_accuracy(Z, labels), 3), "Trustworthiness": round(trust(F, Z), 3),
                            "Tách lớp": round(separation(Z, labels), 2), "Giây": round(inf["seconds"], 2),
                            "Ghi chú": ""})
            except NotImplementedError:
                row.update({"1-NN": None, "Trustworthiness": None, "Tách lớp": None, "Giây": None,
                            "Ghi chú": "chưa cài KernelPCA (src/kernel_pca.py)"})
            except ImportError:
                row.update({"1-NN": None, "Trustworthiness": None, "Tách lớp": None, "Giây": None,
                            "Ghi chú": "chưa cài umap-learn"})
            rows.append(row)
    return rows