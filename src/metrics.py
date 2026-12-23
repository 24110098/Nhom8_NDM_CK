"""Độ đo đánh giá tự cài cho phân lớp và phân cụm."""
import numpy as np

from .classifiers import euclidean_distances


# ------------------------------ Phân lớp ----------------------------------
def accuracy(y_true, y_pred):
    """Tỉ lệ mẫu dự đoán đúng."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes=None):
    """Ma trận nhầm lẫn M (C x C): M[i, j] = số mẫu của lớp i bị dự đoán thành lớp j.

    Giả thiết nhãn là số nguyên 0..C-1.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    M = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(M, (y_true, y_pred), 1)
    return M


def precision_recall_f1(y_true, y_pred, n_classes=None):
    """Precision, recall, F1 lấy trung bình macro (trung bình cộng qua các lớp).

    Với lớp c:  P_c = TP / (TP + FP),  R_c = TP / (TP + FN),  F1_c = 2 P_c R_c / (P_c + R_c).
    Mẫu số bằng 0 (lớp không có dự đoán nào) thì quy ước giá trị bằng 0.
    Trả về (precision_macro, recall_macro, f1_macro).
    """
    M = confusion_matrix(y_true, y_pred, n_classes).astype(np.float64)
    tp = np.diag(M)
    predicted = M.sum(axis=0)   # TP + FP: tổng theo cột
    actual = M.sum(axis=1)      # TP + FN: tổng theo hàng
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    # Chỉ lấy trung bình trên các lớp có xuất hiện trong y_true hoặc y_pred.
    present = (predicted + actual) > 0
    return float(precision[present].mean()), float(recall[present].mean()), float(f1[present].mean())


def f1_macro(y_true, y_pred, n_classes=None):
    return precision_recall_f1(y_true, y_pred, n_classes)[2]


# ------------------------------ Phân cụm ----------------------------------
def contingency_table(labels_true, labels_pred):
    """Bảng chéo: T[k, j] = số mẫu thuộc cụm k và lớp thật j."""
    _, pred_idx = np.unique(labels_pred, return_inverse=True)
    _, true_idx = np.unique(labels_true, return_inverse=True)
    T = np.zeros((pred_idx.max() + 1, true_idx.max() + 1), dtype=np.int64)
    np.add.at(T, (pred_idx, true_idx), 1)
    return T


def purity(labels_true, labels_pred):
    """Purity = 1/N * sum_k max_j |cụm k giao lớp j|.

    Lưu ý: purity luôn tăng khi số cụm tăng, chỉ so sánh giữa các kết quả CÙNG số cụm.
    """
    T = contingency_table(labels_true, labels_pred)
    return float(T.max(axis=1).sum() / T.sum())


def _pair_counts(labels_true, labels_pred):
    """Đếm số cặp mẫu theo bảng chéo. comb2(n) = n(n-1)/2 là số cặp trong n phần tử."""
    T = contingency_table(labels_true, labels_pred).astype(np.float64)
    comb2 = lambda n: n * (n - 1) / 2.0
    same_both = comb2(T).sum()               # cặp cùng cụm VÀ cùng lớp
    same_pred = comb2(T.sum(axis=1)).sum()   # cặp cùng cụm
    same_true = comb2(T.sum(axis=0)).sum()   # cặp cùng lớp
    total = comb2(T.sum())
    return same_both, same_pred, same_true, total


def rand_index(labels_true, labels_pred):
    """Rand Index = (số cặp hai phân hoạch đồng ý) / (tổng số cặp).

    Đồng ý = cùng cụm & cùng lớp, hoặc khác cụm & khác lớp.
    Lưu ý: với nhiều cụm (40), RI gần 1 kể cả khi phân cụm kém; nên báo kèm ARI.
    """
    same_both, same_pred, same_true, total = _pair_counts(labels_true, labels_pred)
    diff_both = total - same_pred - same_true + same_both
    return float((same_both + diff_both) / total)


def adjusted_rand_index(labels_true, labels_pred):
    """Adjusted Rand Index: Rand Index đã hiệu chỉnh theo kỳ vọng ngẫu nhiên.

    ARI = (same_both - E) / (max - E), với E = same_pred * same_true / total.
    ARI ~ 0 cho phân cụm ngẫu nhiên, = 1 khi trùng khớp hoàn toàn.
    """
    same_both, same_pred, same_true, total = _pair_counts(labels_true, labels_pred)
    expected = same_pred * same_true / total
    max_index = 0.5 * (same_pred + same_true)
    if max_index == expected:
        return 1.0
    return float((same_both - expected) / (max_index - expected))


def silhouette_score(X, labels):
    """Hệ số silhouette trung bình (khoảng cách Euclid).

    Với mẫu i:
        a(i) = khoảng cách trung bình đến các mẫu KHÁC cùng cụm,
        b(i) = min qua các cụm khác của khoảng cách trung bình đến cụm đó,
        s(i) = (b - a) / max(a, b);  cụm chỉ có 1 mẫu thì s(i) = 0.
    """
    X = np.asarray(X, dtype=np.float64)
    uniq, idx = np.unique(labels, return_inverse=True)
    K = len(uniq)
    N = len(X)
    D = np.sqrt(euclidean_distances(X, X))
    np.fill_diagonal(D, 0.0)
    counts = np.bincount(idx, minlength=K)

    # sums[i, k] = tổng khoảng cách từ mẫu i đến mọi mẫu của cụm k.
    onehot = np.zeros((N, K))
    onehot[np.arange(N), idx] = 1.0
    sums = D @ onehot

    own = counts[idx]
    a = sums[np.arange(N), idx] / np.maximum(own - 1, 1)   # trừ chính nó
    mean_other = sums / counts[None, :]
    mean_other[np.arange(N), idx] = np.inf                 # loại cụm của chính nó
    b = mean_other.min(axis=1)

    s = (b - a) / np.maximum(a, b)
    s[own == 1] = 0.0
    return float(np.mean(s))


def noise_to_singletons(labels):
    """Đổi mỗi điểm nhiễu (nhãn -1 của DBSCAN) thành một cụm riêng chỉ có chính nó.

    Dùng trước khi tính RI / ARI / purity: nếu để nguyên, mọi điểm nhiễu bị coi là
    MỘT cụm chung, làm sai lệch các độ đo. Cách này phạt nhiễu một cách công bằng
    (mỗi điểm nhiễu không ghép cặp được với ai).
    """
    labels = np.asarray(labels).copy()
    noise = labels == -1
    start = labels.max() + 1 if (~noise).any() else 0
    labels[noise] = start + np.arange(noise.sum())
    return labels


def clustering_scores(X, labels_true, labels_pred):
    """Bộ độ đo phân cụm, xử lý đúng nhãn nhiễu -1 (nếu có).

    silhouette chỉ tính trên các điểm KHÔNG phải nhiễu (cần >= 2 cụm, nếu không trả nan);
    RI / ARI tính trên toàn bộ điểm, với nhiễu đổi thành cụm đơn lẻ;
    purity tính trên toàn bộ N điểm nhưng điểm nhiễu bị coi là GÁN SAI (một cụm đơn lẻ
    luôn "thuần" 100%, nên nếu đổi nhiễu thành cụm đơn lẻ thì purity bị thổi phồng).
    """
    labels_pred = np.asarray(labels_pred)
    keep = labels_pred != -1
    n_clusters = len(np.unique(labels_pred[keep]))
    sil = (silhouette_score(np.asarray(X)[keep], labels_pred[keep])
           if 2 <= n_clusters < keep.sum() else float("nan"))
    full = noise_to_singletons(labels_pred)
    return {
        "n_clusters": int(n_clusters),
        "noise_ratio": float(1 - keep.mean()),
        "silhouette": float(sil),
        "rand_index": float(rand_index(labels_true, full)),
        "adjusted_rand_index": float(adjusted_rand_index(labels_true, full)),
        "purity": float(purity(np.asarray(labels_true)[keep], labels_pred[keep]) * keep.mean())
                  if keep.any() else 0.0,
    }
