"""Bộ phân lớp: k-NN và SVM tuyến tính (đều đã cài bằng NumPy)."""
import numpy as np


def euclidean_distances(A, B):
    """Bình phương khoảng cách Euclid giữa mọi hàng của A và mọi hàng của B.

    Dùng khai triển ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b để tính bằng một phép
    nhân ma trận thay vì lặp qua từng cặp. Trả về (len(A), len(B)).
    """
    aa = np.sum(A * A, axis=1)[:, None]
    bb = np.sum(B * B, axis=1)[None, :]
    D = aa + bb - 2.0 * (A @ B.T)
    return np.maximum(D, 0.0)   # sai số làm tròn có thể cho số âm rất nhỏ


def chi2_distances(A, B, eps=1e-10):
    """Khoảng cách Chi-square, phù hợp với đặc trưng dạng histogram (LBP).

        d(a, b) = sum_j (a_j - b_j)^2 / (a_j + b_j + eps)

    Lặp theo từng hàng của A để không tạo mảng 3 chiều quá lớn.
    """
    D = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        D[i] = np.sum((a - B) ** 2 / (a + B + eps), axis=1)
    return D


def cosine_distances(A, B, eps=1e-12):
    """Khoảng cách cosine = 1 - cos(a, b)."""
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return 1.0 - An @ Bn.T


_METRICS = {
    "euclidean": euclidean_distances,
    "chi2": chi2_distances,
    "cosine": cosine_distances,
}


class KNN:
    """k láng giềng gần nhất.

    Tham số
    -------
    k      : số láng giềng. Với ORL 5-fold mỗi người chỉ có 8 ảnh huấn luyện,
             nên k = 1, 3, 5 là hợp lý.
    metric : "euclidean" | "chi2" | "cosine".
    """

    def __init__(self, k=1, metric="euclidean"):
        if metric not in _METRICS:
            raise ValueError(f"metric phải thuộc {list(_METRICS)}")
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        # k-NN "học" bằng cách ghi nhớ toàn bộ tập huấn luyện.
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y)
        return self

    def kneighbors(self, X):
        """Trả về (khoảng cách, chỉ số) của k láng giềng gần nhất, gần trước xa sau."""
        D = _METRICS[self.metric](np.asarray(X, dtype=np.float64), self.X_)
        idx = np.argsort(D, axis=1, kind="stable")[:, :self.k]
        return np.take_along_axis(D, idx, axis=1), idx

    def predict(self, X):
        _, idx = self.kneighbors(X)
        neighbor_labels = self.y_[idx]           # (số mẫu test, k), đã xếp gần -> xa
        preds = np.empty(len(neighbor_labels), dtype=self.y_.dtype)
        for i, labels in enumerate(neighbor_labels):
            values, counts = np.unique(labels, return_counts=True)
            winners = values[counts == counts.max()]
            if len(winners) == 1:
                preds[i] = winners[0]
            else:
                # Hoà phiếu: chọn lớp có láng giềng gần nhất (xuất hiện sớm nhất).
                preds[i] = next(lab for lab in labels if lab in winners)
        return preds


# ---------------------------------------------------------------------------
# Bộ phân lớp thứ hai: SVM tuyến tính (đã cài)
# ---------------------------------------------------------------------------
class LinearSVM:
    """SVM tuyến tính one-vs-rest, huấn luyện bằng gradient descent trên hinge loss.

    Hàm mất mát cho một bộ phân lớp nhị phân (nhãn t_i thuộc {-1, +1}):
        L(w, b) = lam/2 * ||w||^2 + 1/N * sum_i max(0, 1 - t_i (w.x_i + b))

    Gradient con:
        dL/dw = lam * w - 1/N * sum_{i vi phạm} t_i x_i
        dL/db =         - 1/N * sum_{i vi phạm} t_i
    với "vi phạm" là các mẫu có t_i (w.x_i + b) < 1.

    Gợi ý cài đặt:
      fit(X, y):
        1. Chuẩn hoá X: lưu mean_ và std_ của TẬP HUẤN LUYỆN, X = (X - mean_) / (std_ + eps).
        2. Tạo ma trận nhãn T kích thước (N, C): T[i, c] = +1 nếu y[i] == c, ngược lại -1.
        3. Khởi tạo W = 0 kích thước (d, C), b = 0 kích thước (C,).
        4. Lặp n_iters lần:
             margins = T * (X @ W + b)                 # (N, C)
             mask    = (margins < 1) * T               # (N, C), 0 ở mẫu không vi phạm
             W -= lr * (lam * W - X.T @ mask / N)
             b -= lr * (-mask.sum(axis=0) / N)
             ghi lại giá trị hàm mất mát vào self.loss_history_ để vẽ đường hội tụ.
      predict(X): chuẩn hoá bằng mean_, std_ đã lưu; trả về classes_[argmax(X @ W + b, axis=1)].

    Đối chiếu: sklearn.svm.LinearSVC(loss="hinge") trên cùng các fold (so accuracy, F1).
    """

    def __init__(self, lam=1e-3, lr=0.1, n_iters=500):
        self.lam = lam
        self.lr = lr
        self.n_iters = n_iters

    def _standardize(self, X):
        """Chuẩn hoá bằng trung bình / độ lệch chuẩn của TẬP HUẤN LUYỆN (không rò rỉ dữ liệu kiểm thử)."""
        return (np.asarray(X, dtype=np.float64) - self.mean_) / (self.std_ + 1e-8)

    def _loss(self, X, T):
        """Tổng hàm mất mát của C bộ phân lớp nhị phân one-vs-rest."""
        margins = T * (X @ self.W_ + self.b_)
        hinge = np.maximum(0.0, 1.0 - margins).sum(axis=0) / len(X)          # (C,)
        reg = 0.5 * self.lam * np.sum(self.W_ ** 2, axis=0)                 # (C,)
        return float(np.sum(reg + hinge))

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        # 1. Chuẩn hoá theo tập huấn luyện
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        X = self._standardize(X)
        N, d = X.shape
        # 2. Ma trận nhãn one-vs-rest: T[i, c] = +1 nếu mẫu i thuộc lớp c, ngược lại -1
        self.classes_ = np.unique(y)
        C = len(self.classes_)
        T = np.where(y[:, None] == self.classes_[None, :], 1.0, -1.0)      # (N, C)
        # 3. Khởi tạo
        self.W_ = np.zeros((d, C))
        self.b_ = np.zeros(C)
        self.loss_history_ = []
        # 4. Gradient descent trên hinge loss: huấn luyện C bộ phân lớp cùng lúc bằng phép toán ma trận
        for _ in range(self.n_iters):
            margins = T * (X @ self.W_ + self.b_)                           # (N, C)
            mask = (margins < 1.0) * T                                     # 0 ở mẫu không vi phạm
            grad_W = self.lam * self.W_ - X.T @ mask / N                   # (d, C)
            grad_b = -mask.sum(axis=0) / N                                 # (C,)
            self.W_ -= self.lr * grad_W
            self.b_ -= self.lr * grad_b
            self.loss_history_.append(self._loss(X, T))
        return self

    def decision_function(self, X):
        """Điểm của từng lớp, w_c.x + b_c (N, C); cột theo thứ tự classes_."""
        return self._standardize(X) @ self.W_ + self.b_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
