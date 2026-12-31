"""Logic của web app, KHÔNG phụ thuộc Streamlit.

Tách riêng phần tính toán khỏi giao diện để:
  - kiểm thử được bằng Python thường (python app/test_services.py),
  - app.py chỉ còn việc đọc lựa chọn của người dùng và hiển thị kết quả.

Khái niệm chính: "Bank" là toàn bộ những gì app cần sau khi huấn luyện, gồm
ảnh thư viện (gallery), các mô hình giảm chiều đã fit, và đặc trưng của gallery
theo từng luồng. Bank được huấn luyện một lần (train_models.py), lưu ra file,
và app nạp lại khi khởi động.
"""
import pickle
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import metrics                                        # noqa: E402
from src.classifiers import KNN, LinearSVM                     # noqa: E402
from src.clustering import DBSCAN, Agglomerative, KMeans, k_distance  # noqa: E402
from src.data import load_orl                                  # noqa: E402
from src.evaluation import stratified_kfold                     # noqa: E402
from src.lbp import lbp_features                               # noqa: E402
from src.lda import Fisherfaces                                # noqa: E402
from src.model_selection import describe, load_params          # noqa: E402
from src.pca import PCA                                        # noqa: E402
from src.preprocess import flatten_images, preprocess_dataset, preprocess_image  # noqa: E402

FACENET = "FaceNet"


def facenet_available():
    """True nếu máy đã cài torch và facenet-pytorch (luồng v, nâng cao 4.1). Không import torch ở đây."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "facenet_pytorch"))


# Luồng FaceNet chỉ hiện khi đã cài torch + facenet-pytorch; máy chưa cài vẫn chạy app với 4 luồng.
STREAMS = ["LBP", "PCA", "LDA", "LBP + PCA"] + ([FACENET] if facenet_available() else [])
STREAM_NAMES = {
    "LBP": "(i) LBP: histogram lưới ô",
    "PCA": "(ii) PCA: Eigenfaces",
    "LDA": "(iii) LDA: Fisherfaces",
    "LBP + PCA": "(iv) LBP + PCA",
    FACENET: "(v) FaceNet: học sâu pretrained",
}
FACENET_CACHE = ROOT / "models" / "facenet_orl_pad.npz"     # cùng file bộ đệm với notebook 09
CLASSIFIERS = ["k-NN", "SVM tuyến tính"]
WARD = "Phân cấp (Ward)"
CLUSTERERS = ["K-Means", "DBSCAN", WARD]
DEFAULT_BANK_PATH = ROOT / "models" / "bank.pkl"

# Siêu tham số do notebook 04 chọn bằng validation, và tên luồng / bộ phân lớp của app trong file đó.
PARAMS_PATH = ROOT / "outputs" / "tables" / "04_sieu_tham_so.csv"
PARAM_STREAMS = {"LBP": "(i) LBP", "PCA": "(ii) PCA", "LDA": "(iii) LDA", "LBP + PCA": "(iv) LBP+PCA"}
PARAM_CLASSIFIERS = {"k-NN": "k-NN", "SVM tuyến tính": "SVM"}


@dataclass
class Bank:
    """Mọi thứ app cần sau khi huấn luyện.

    Bank gốc dùng cấu hình cố định (lưới 7×7, n_pca 150) cho phân cụm và trực quan hoá, giống notebook 06 và 08.
    Phần nhận dạng dùng các Bank trong `tuned`: mỗi bộ phân lớp một bản, với siêu tham số validation đã chọn.
    """
    shape: tuple                 # (cao, rộng) của ảnh đã tiền xử lý
    grid: tuple                  # lưới LBP của luồng LBP
    images_raw_train: np.ndarray  # ảnh gallery gốc (để hiển thị)
    images_train: np.ndarray      # ảnh gallery đã tiền xử lý
    y_train: np.ndarray
    images_raw_test: np.ndarray   # ảnh giữ lại, KHÔNG dùng khi huấn luyện (để demo)
    images_test: np.ndarray
    y_test: np.ndarray
    pca: PCA                      # PCA trên pixel
    fisher: Fisherfaces           # PCA rồi LDA trên pixel
    lbp_pca: PCA                  # PCA trên histogram LBP
    gallery: dict = field(default_factory=dict)   # tên luồng -> đặc trưng gallery (đủ số chiều)
    grid_pca: tuple = None        # lưới LBP của luồng LBP + PCA (None: giống grid)
    params: dict = field(default_factory=dict)    # tên luồng -> {"k_dim", "k", "lr", "text"} do validation chọn
    tuned: dict = field(default_factory=dict)     # tên bộ phân lớp -> Bank với siêu tham số do validation chọn


# ------------------------------ Huấn luyện / lưu / nạp ---------------------
def build_bank(data_dir=ROOT / "data" / "orl", n_pca=200, n_pca_fisher=150, grid=(7, 7), seed=0):
    """Huấn luyện mọi mô hình giảm chiều trên phần gallery.

    Chia dữ liệu: fold 0 của 5-fold phân tầng -> mỗi người 8 ảnh vào gallery,
    2 ảnh giữ lại làm ảnh demo. Nhờ đó khi demo với ảnh giữ lại, kết quả là
    nhận dạng thật trên ảnh chưa thấy, không phải tìm lại chính ảnh đó.

    Siêu tham số của phần nhận dạng đọc từ 04_sieu_tham_so.csv, dòng fold 0: cùng 320 ảnh này,
    nên ảnh giữ lại không tham gia việc chọn (chỉ đúng với seed = 0 như notebook).
    """
    chosen = load_params(PARAMS_PATH)            # đọc trước: báo lỗi ngay nếu chưa chạy notebook 04
    images_raw, y, _ = load_orl(data_dir)
    images = preprocess_dataset(images_raw)
    train, test = stratified_kfold(y, n_splits=5, seed=seed)[0]

    X_train = flatten_images(images[train])
    F_train = lbp_features(images[train], grid=grid, variant="uniform")
    pca = PCA(n_pca).fit(X_train)
    fisher = Fisherfaces(n_pca=n_pca_fisher).fit(X_train, y[train])
    lbp_pca = PCA(n_pca).fit(F_train)

    bank = Bank(
        shape=images.shape[1:], grid=grid,
        images_raw_train=images_raw[train], images_train=images[train], y_train=y[train],
        images_raw_test=images_raw[test], images_test=images[test], y_test=y[test],
        pca=pca, fisher=fisher, lbp_pca=lbp_pca,
    )
    # Tính sẵn đặc trưng gallery với số chiều lớn nhất. Khi người dùng chọn số chiều k
    # nhỏ hơn, chỉ cần lấy k cột đầu (hợp lệ vì PCA và LDA xếp hướng theo trị riêng giảm dần).
    # FaceNet nhận ẢNH GỐC (không cân bằng histogram) nên dùng stream_images thay cho images_train.
    if FACENET in STREAMS:
        _facenet_precompute(images_raw)
    bank.gallery = {s: extract(bank, s, stream_images(bank, s, "train")) for s in STREAMS}
    bank.tuned = {clf: _tuned_bank(bank, {s: chosen[name, clf_name][0] for s, name in PARAM_STREAMS.items()})
                  for clf, clf_name in PARAM_CLASSIFIERS.items()}
    return bank


def _tuned_bank(bank, chosen):
    """Bản sao của bank với siêu tham số validation đã chọn cho MỘT bộ phân lớp.

    chosen: tên luồng -> {"stream", "clf"} (kết quả của src.model_selection.choose_params).
    Ảnh và PCA trên pixel dùng chung với bank gốc: PCA lưu đủ 200 thành phần nên chỉ khác số chiều mặc định.
    Fisherfaces và PCA trên LBP phải học lại vì phụ thuộc n_pca và lưới ô.
    """
    grid_pca = chosen["LBP + PCA"]["stream"]["grid"]
    out = replace(
        bank, grid=chosen["LBP"]["stream"]["grid"], grid_pca=grid_pca,
        fisher=Fisherfaces(n_pca=chosen["LDA"]["stream"]["n_pca"]).fit(flatten_images(bank.images_train), bank.y_train),
        lbp_pca=PCA(bank.lbp_pca.n_components_).fit(lbp_features(bank.images_train, grid=grid_pca, variant="uniform")),
        params={s: {"k_dim": c["stream"].get("n_components"), "k": c["clf"].get("k", 1), "lr": c["clf"].get("lr", 0.1),
                    "text": describe(c)} for s, c in chosen.items()},
        tuned={},
    )
    out.gallery = {s: F if s in ("PCA", FACENET) else extract(out, s, bank.images_train) for s, F in bank.gallery.items()}
    return out


def tuned(bank, classifier):
    """Bank với siêu tham số validation đã chọn cho bộ phân lớp này; dùng cho mọi phần nhận dạng của app."""
    return bank.tuned[classifier]


def default_params(bank, stream):
    """Tham số mặc định của một luồng: {"k_dim", "k", "lr", "text"} (text: mô tả bằng chữ để hiển thị).

    Luồng không có trong bank.params (FaceNet, hoặc mọi luồng của bank gốc) dùng k = 1, learning rate 0.1.
    """
    return {"k_dim": None, "k": 1, "lr": 0.1, "text": "tham số cố định", **bank.params.get(stream, {})}


def lbp_grid(bank, stream):
    """Lưới ô LBP của một luồng: LBP và LBP + PCA có thể dùng hai lưới khác nhau."""
    return (bank.grid_pca or bank.grid) if stream == "LBP + PCA" else bank.grid


def _facenet_precompute(images_raw=None):
    """Tính embedding FaceNet của cả 400 ảnh ORL một lần và lưu models/facenet_orl_pad.npz.

    Ảnh theo đúng thứ tự load_orl như notebook 09, nên app và notebook dùng chung một file bộ đệm
    (ai chạy trước thì người sau chỉ nạp lại, không chạy mạng)."""
    from src.facenet import FaceNet
    if images_raw is None:
        images_raw = load_orl(ROOT / "data" / "orl")[0]
    FaceNet().fit().precompute(images_raw, FACENET_CACHE)


def stream_images(bank, stream, split="test"):
    """Ảnh đầu vào của một luồng: FaceNet dùng ảnh gốc (images_raw_*), các luồng khác dùng ảnh
    đã tiền xử lý (images_*). split: "train" (gallery) hoặc "test" (ảnh giữ lại)."""
    if stream == FACENET:
        return bank.images_raw_train if split == "train" else bank.images_raw_test
    return bank.images_train if split == "train" else bank.images_test


def save_bank(bank, path=DEFAULT_BANK_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bank, f)
    return path


def load_bank(path=DEFAULT_BANK_PATH):
    # Chỉ nạp file pickle do chính nhóm tạo ra: pickle có thể chạy mã tuỳ ý khi nạp.
    with open(path, "rb") as f:
        return pickle.load(f)


def load_or_build(path=DEFAULT_BANK_PATH):
    """Nạp bank.pkl; chưa có file, hoặc file do bản app cũ tạo (chưa có `tuned`), thì huấn luyện lại rồi lưu."""
    if Path(path).exists():
        bank = load_bank(path)
        if getattr(bank, "tuned", None):
            return bank
    bank = build_bank()
    save_bank(bank, path)
    return bank


# ------------------------------ Đặc trưng ----------------------------------
def extract(bank, stream, images, k=None):
    """Trích đặc trưng theo một luồng cho các ảnh ĐÃ tiền xử lý (N, H, W).

    k: số chiều giữ lại (None = tối đa). Luồng LBP và FaceNet không giảm chiều nên bỏ qua k.
    Riêng FaceNet: images là ảnh xám 112x92 uint8 CHƯA cân bằng histogram (xem stream_images).
    """
    images = np.asarray(images)
    if stream == "LBP":
        return lbp_features(images, grid=lbp_grid(bank, stream), variant="uniform")
    if stream == FACENET:
        from src.facenet import FaceNet          # import muộn: máy chưa cài torch vẫn nạp được file này
        return FaceNet().fit().transform(images.astype(np.uint8))
    if stream == "PCA":
        F = bank.pca.transform(flatten_images(images))
    elif stream == "LDA":
        F = bank.fisher.transform(flatten_images(images))
    elif stream == "LBP + PCA":
        F = bank.lbp_pca.transform(lbp_features(images, grid=lbp_grid(bank, stream), variant="uniform"))
    else:
        raise ValueError(f"Luồng không hợp lệ: {stream}")
    return F if k is None else F[:, :k]


def max_dim(bank, stream):
    """Số chiều lớn nhất chọn được cho một luồng (None nếu luồng không giảm chiều)."""
    return None if stream in ("LBP", FACENET) else bank.gallery[stream].shape[1]


def gallery_features(bank, stream, k=None):
    if stream == FACENET and FACENET not in bank.gallery:
        # bank.pkl cũ (tạo trước khi thêm FaceNet): tính bổ sung một lần, không phải huấn luyện lại.
        _facenet_precompute()
        bank.gallery[FACENET] = extract(bank, FACENET, bank.images_raw_train)
    F = bank.gallery[stream]
    return F if (k is None or stream in ("LBP", FACENET)) else F[:, :k]


def default_metric(stream):
    """Chi-square cho histogram LBP, cosine cho embedding FaceNet, Euclid cho các luồng còn lại."""
    return {"LBP": "chi2", FACENET: "cosine"}.get(stream, "euclidean")


# ------------------------------ Nhận dạng ----------------------------------
def prepare_query(img):
    """Tiền xử lý một ảnh người dùng đưa vào (mảng xám hoặc màu, kích thước bất kỳ)."""
    return preprocess_image(np.asarray(img))


def identify(bank, image_pre, stream, classifier="k-NN", k_dim=None, k_nn=1, n_show=5):
    """Nhận dạng một ảnh đã tiền xử lý (FaceNet: ảnh xám chưa cân bằng histogram).

    Trả về dict:
      pred       : nhãn dự đoán (0..C-1)
      neighbors  : chỉ số trong gallery của n_show ảnh gần nhất
      distances  : khoảng cách tương ứng
    Ném NotImplementedError nếu chọn bộ phân lớp nhóm chưa cài (SVM tuyến tính).
    """
    G = gallery_features(bank, stream, k_dim)
    q = extract(bank, stream, image_pre[None], k_dim)
    metric = default_metric(stream)

    # Luôn tìm láng giềng gần nhất để hiển thị, kể cả khi dự đoán bằng bộ phân lớp khác.
    finder = KNN(k=min(n_show, len(G)), metric=metric).fit(G, bank.y_train)
    dists, idx = finder.kneighbors(q)

    if classifier == "k-NN":
        pred = KNN(k=k_nn, metric=metric).fit(G, bank.y_train).predict(q)[0]
    elif classifier == "SVM tuyến tính":
        pred = fitted_svm(G, bank.y_train, default_params(bank, stream)["lr"]).predict(q)[0]
    else:
        raise ValueError(f"Bộ phân lớp không hợp lệ: {classifier}")
    return {"pred": int(pred), "neighbors": idx[0], "distances": dists[0]}


_SVM_CACHE = {}


def fitted_svm(G, y, lr=0.1, max_items=8):
    """LinearSVM của src đã huấn luyện trên gallery G, nhãn y với learning rate lr; lưu lại theo nội dung dữ liệu.

    Huấn luyện SVM trên 320 ảnh LBP (vài nghìn chiều) mất vài giây, trong khi Streamlit chạy lại
    mỗi lần kéo thanh trượt. Gallery chỉ đổi khi đổi luồng / số chiều hoặc đăng ký thêm mặt,
    nên giữ mô hình theo lr và mã băm của (G, y), và chỉ huấn luyện lại khi dữ liệu thực sự đổi.
    """
    import hashlib
    G = np.ascontiguousarray(G, dtype=np.float64)
    y = np.asarray(y)
    key = (lr, G.shape, hashlib.md5(G.tobytes()).hexdigest(), hashlib.md5(np.ascontiguousarray(y).tobytes()).hexdigest())
    if key not in _SVM_CACHE:
        if len(_SVM_CACHE) >= max_items:
            _SVM_CACHE.pop(next(iter(_SVM_CACHE)))
        _SVM_CACHE[key] = LinearSVM(lr=lr).fit(G, y)
    return _SVM_CACHE[key]


def holdout_scores(bank, stream, k_dim=None, k_nn=1, classifier="k-NN"):
    """Accuracy và F1 macro trên các ảnh giữ lại, cho cấu hình đang chọn."""
    G = gallery_features(bank, stream, k_dim)
    Q = extract(bank, stream, stream_images(bank, stream), k_dim)
    clf = (KNN(k=k_nn, metric=default_metric(stream)).fit(G, bank.y_train) if classifier == "k-NN"
           else fitted_svm(G, bank.y_train, default_params(bank, stream)["lr"]))
    pred = clf.predict(Q)
    n_classes = len(np.unique(bank.y_train))
    return metrics.accuracy(bank.y_test, pred), metrics.f1_macro(bank.y_test, pred, n_classes)


# ------------------------------ Giảm chiều ---------------------------------
def reconstruct(bank, image_pre, k):
    """Tái tạo ảnh từ k eigenface đầu tiên. Trả về ảnh float (H, W) trong [0, 1]."""
    x = flatten_images(image_pre[None])[0]
    z = (x - bank.pca.mean_) @ bank.pca.components_[:k].T
    x_hat = bank.pca.mean_ + z @ bank.pca.components_[:k]
    return np.clip(x_hat, 0, 1).reshape(bank.shape)


def accuracy_vs_dim(bank, stream, ks, k_nn=1):
    """Accuracy trên ảnh giữ lại theo số chiều, cho biểu đồ ở trang Giảm chiều.

    Đây là đường cong trên MỘT lần chia (gallery / ảnh giữ lại) để app phản hồi nhanh.
    Trong báo cáo phải dùng cross-validation đủ 5 fold (src.evaluation.survey_dimensions).
    """
    ks = [k for k in ks if k <= max_dim(bank, stream)]
    return ks, [holdout_scores(bank, stream, k, k_nn)[0] for k in ks]


# ------------------------------ Phân cụm -----------------------------------
def cluster_metric(stream):
    """Khoảng cách cho DBSCAN: cosine với PCA/LDA/FaceNet (tốt hơn Euclid trên ORL), Euclid với LBP."""
    return "euclidean" if stream == "LBP" else "cosine"


def kdistance_curve(bank, stream, k_dim=50, min_samples=4):
    """Đường k-distance của gallery, dùng để chọn eps cho DBSCAN."""
    F = gallery_features(bank, stream, k_dim)
    return k_distance(F, min_samples, cluster_metric(stream))


def cluster(bank, stream, method="K-Means", n_clusters=40, k_dim=50, seed=0,
            eps=None, min_samples=4):
    """Phân cụm ảnh gallery theo một luồng đặc trưng.

    K-Means dùng n_clusters; DBSCAN dùng eps và min_samples (eps=None:
    lấy trung vị của đường k-distance); phân cấp Ward (src.clustering.Agglomerative,
    nhóm tự cài) dùng n_clusters, luôn với khoảng cách Euclid (tiêu chí Ward định nghĩa trên Euclid).
    Trả về dict: labels (nhiễu = -1), scores (n_clusters, noise_ratio, silhouette,
    rand_index, adjusted_rand_index, purity), Z2 (hai thành phần PCA đầu, để vẽ).
    Ném NotImplementedError nếu chọn phương pháp nhóm chưa cài.
    """
    F = gallery_features(bank, stream, k_dim)
    if method == "K-Means":
        labels = KMeans(n_clusters=n_clusters, n_init=5, seed=seed).fit(F).labels_
    elif method == "DBSCAN":
        metric = cluster_metric(stream)
        if eps is None:
            eps = float(np.median(k_distance(F, min_samples, metric)))
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(F).labels_
    elif method == WARD:
        ag = Agglomerative(n_clusters=n_clusters).fit(F)
        labels, merges = ag.labels_, ag.merges_
    else:
        raise ValueError(f"Phương pháp không hợp lệ: {method}")
    scores = metrics.clustering_scores(F, bank.y_train, labels)
    out = {"labels": labels, "scores": scores, "Z2": bank.gallery["PCA"][:, :2]}
    if method == WARD:
        out["merges"] = merges          # (N-1, 4): cụm a, cụm b, khoảng cách gộp, kích thước -> dendrogram
    return out