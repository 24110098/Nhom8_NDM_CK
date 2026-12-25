"""Cross-validation và các luồng đặc trưng.

Một "luồng đặc trưng" là đối tượng có hai phương thức:
    fit(images_train, y_train)  -> học mọi tham số CHỈ từ tập huấn luyện
    transform(images)           -> trả về ma trận đặc trưng (N, số_chiều)
Nhờ giao diện chung này, hàm cross_validate chạy được mọi tổ hợp luồng x bộ phân lớp
qua cùng một đường code, và không thể vô tình rò rỉ dữ liệu kiểm thử vào bước fit.
"""
import numpy as np

from . import metrics
from .lbp import lbp_features
from .lda import Fisherfaces
from .pca import PCA
from .facenet import FaceNet
from .preprocess import flatten_images


def stratified_kfold(y, n_splits=5, seed=0):
    """Chia k-fold phân tầng: mỗi fold giữ đúng tỉ lệ các lớp.

    Với ORL (10 ảnh/người) và 5 fold: mỗi fold có 8 ảnh huấn luyện + 2 ảnh kiểm thử
    cho MỖI người. Trả về list các cặp (train_idx, test_idx).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        # Rải lần lượt các mẫu của lớp c vào fold 0, 1, ..., n_splits-1, 0, 1, ...
        fold_of[idx] = np.arange(len(idx)) % n_splits
    return [(np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)) for f in range(n_splits)]


# ------------------------------ Luồng đặc trưng ---------------------------
class PCAStream:
    """Luồng (ii): pixel -> PCA (Eigenfaces). ĐÃ CÀI, dùng làm mẫu."""

    def __init__(self, n_components=50):
        self.n_components = n_components

    def fit(self, images, y=None):
        self.pca_ = PCA(self.n_components).fit(flatten_images(images))
        return self

    def transform(self, images):
        return self.pca_.transform(flatten_images(images))


# ---------------------------------------------------------------------------
# Ba luồng còn lại: (i) LBPStream, (iii) LDAStream và (iv) LBPPCAStream đều đã cài.
# Mọi viên gạch (lbp_features, PCA, Fisherfaces) đã có sẵn và đã được đối chiếu;
# phần còn thiếu chỉ là ghép chúng theo đúng giao diện fit / transform.
# ---------------------------------------------------------------------------
class LBPStream:
    """Luồng (i): histogram LBP theo lưới ô, không giảm chiều.

    Gợi ý: LBP không có tham số học nên fit chỉ cần `return self`;
    transform trả về lbp_features(images, self.grid, self.variant).
    Với k-NN nên dùng metric="chi2".
    """

    def __init__(self, grid=(7, 7), variant="uniform"):
        self.grid = grid
        self.variant = variant

    def fit(self, images, y=None):
        # LBP không có tham số học: không cần nhìn dữ liệu huấn luyện.
        return self

    def transform(self, images):
        return lbp_features(images, self.grid, self.variant)


class LDAStream:
    """Luồng (iii): pixel -> PCA -> LDA (Fisherfaces).

    n_pca tối đa là N_train - C (trong 5-fold ORL là 320 - 40 = 280).
    Mặc định n_pca = 150 (giống app và scripts/run_basic.py). Nếu để n_pca = N_train - C,
    ma trận tán xạ trong lớp S_W gần suy biến, LDA bám vào các hướng nhiễu và 1-NN Euclid
    chỉ còn khoảng 0.48 (đo 5-fold ORL, seed 0); với n_pca từ 50 đến 150 thì đạt 0.97–0.985.
    Truyền n_pca=None để dùng đúng N_train - C như Fisherfaces gốc.
    """

    def __init__(self, n_pca=150, n_components=None):
        self.n_pca = n_pca
        self.n_components = n_components

    def fit(self, images, y):
        self.model_ = Fisherfaces(
            self.n_pca, 
            self.n_components
        ).fit(flatten_images(images), np.asarray(y))
        return self
    
    def transform(self, images):
        return self.model_.transform(flatten_images(images))


class LBPPCAStream:
    """Luồng (iv): histogram LBP -> PCA.

    Gợi ý: fit tính F = lbp_features(images, ...), rồi self.pca_ = PCA(k).fit(F);
    transform tính lbp_features rồi self.pca_.transform(...).
    """

    def __init__(self, grid=(7, 7), variant="uniform", n_components=50):
        self.grid = grid
        self.variant = variant
        self.n_components = n_components

    def fit(self, images, y=None):
        # PCA học CHỈ trên histogram LBP của tập huấn luyện (trung bình, các trục chính).
        F = lbp_features(images, self.grid, self.variant)
        self.pca_ = PCA(self.n_components).fit(F)
        return self

    def transform(self, images):
        return self.pca_.transform(lbp_features(images, self.grid, self.variant))


class EmbeddingStream:
    """Luồng (v), nâng cao 4.1: FaceNet pretrained -> embedding 512 chiều.

    Mạng đã học từ VGGFace2, không học gì từ ORL nên fit chỉ nạp mạng.
    Dùng với KNN(metric="cosine").
    QUAN TRỌNG: truyền ẢNH GỐC từ load_orl (uint8, chưa cân bằng histogram), không phải
    ảnh đã qua preprocess_dataset, nhưng dùng cùng folds với các luồng khác.
    """

    def fit(self, images, y=None):
        self.model_ = FaceNet().fit(images, y)
        return self

    def transform(self, images):
        return self.model_.transform(images)


# ------------------------------ Cross-validation --------------------------
def cross_validate(make_stream, make_classifier, images, y, folds):
    """Đánh giá một tổ hợp (luồng đặc trưng, bộ phân lớp) bằng cross-validation.

    Tham số
    -------
    make_stream     : hàm không tham số, trả về một luồng đặc trưng MỚI (chưa fit).
    make_classifier : hàm không tham số, trả về một bộ phân lớp MỚI.
    images, y       : toàn bộ ảnh đã tiền xử lý (N, H, W) và nhãn.
    folds           : kết quả của stratified_kfold (dùng CHUNG cho mọi tổ hợp).

    Trả về dict: accuracy/f1 trung bình và độ lệch chuẩn qua các fold,
    cùng confusion matrix cộng dồn trên mọi fold.
    """
    y = np.asarray(y)
    n_classes = len(np.unique(y))
    accs, f1s = [], []
    cm_total = np.zeros((n_classes, n_classes), dtype=np.int64)
    for train_idx, test_idx in folds:
        # Tạo đối tượng mới ở mỗi fold: không có thông tin nào rò từ fold trước.
        stream = make_stream().fit(images[train_idx], y[train_idx])
        F_train = stream.transform(images[train_idx])
        F_test = stream.transform(images[test_idx])

        clf = make_classifier().fit(F_train, y[train_idx])
        y_pred = clf.predict(F_test)

        accs.append(metrics.accuracy(y[test_idx], y_pred))
        f1s.append(metrics.f1_macro(y[test_idx], y_pred, n_classes))
        cm_total += metrics.confusion_matrix(y[test_idx], y_pred, n_classes)
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "fold_accuracies": [float(a) for a in accs],
        "confusion_matrix": cm_total,
    }


def survey_dimensions(make_stream_with_k, make_classifier, images, y, folds, ks):
    """Khảo sát ảnh hưởng của số chiều k lên độ chính xác cross-validation.

    make_stream_with_k : hàm nhận k, trả về một luồng đặc trưng MỚI với k chiều.
    make_classifier    : hàm không tham số, trả về một bộ phân lớp MỚI.
    folds              : dùng CHUNG cho mọi k để so sánh công bằng.
    ks                 : danh sách số chiều cần thử.

    Trả về list các bộ (k, accuracy_mean, accuracy_std).
    Sau đó vẽ bằng plt.errorbar(k, mean, yerr=std). Chạy cho PCA (k = 5..200)
    và LDA (số hướng = 5..39), đặt hai đường trên cùng một hình.
    """
    ket_qua = []
    for k in ks:
        # k=k gắn giá trị hiện tại vào lambda (tránh lỗi "late binding" của closure).
        r = cross_validate(lambda k=k: make_stream_with_k(k), make_classifier, images, y, folds)
        ket_qua.append((k, r["accuracy_mean"], r["accuracy_std"]))
    return ket_qua
