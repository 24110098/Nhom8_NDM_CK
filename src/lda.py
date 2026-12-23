"""LDA (Linear Discriminant Analysis) và Fisherfaces tự cài."""
import numpy as np

from .pca import PCA


class LDA:
    """LDA nhiều lớp: tìm W cực đại hoá |W^T S_B W| / |W^T S_W W|.

    Tham số
    -------
    n_components : số hướng giữ lại, tối đa C - 1. None = C - 1.
    reg          : hệ số điều chuẩn nhỏ cộng vào đường chéo S_W để ổn định số.

    Thuộc tính sau khi fit
    ----------------------
    mean_       : (m,) trung bình toàn cục.
    scalings_   : (m, q) mỗi CỘT là một hướng chiếu.
    eigenvalues_: (q,) trị riêng tổng quát (tỉ số Fisher theo từng hướng).
    explained_variance_ratio_ : eigenvalues_ chia tổng mọi trị riêng dương.
    """

    def __init__(self, n_components=None, reg=1e-6):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        classes = np.unique(y)
        C = len(classes)
        m = X.shape[1]
        self.classes_ = classes
        self.mean_ = X.mean(axis=0)

        # Bước 1: ma trận tán xạ trong lớp S_W và giữa các lớp S_B.
        Sw = np.zeros((m, m))
        Sb = np.zeros((m, m))
        for c in classes:
            Xc = X[y == c]
            mu_c = Xc.mean(axis=0)
            D = Xc - mu_c
            Sw += D.T @ D
            diff = (mu_c - self.mean_)[:, None]
            Sb += len(Xc) * (diff @ diff.T)

        # Bước 2: điều chuẩn S_W. Tỉ lệ theo trace để không phụ thuộc đơn vị dữ liệu.
        Sw += self.reg * (np.trace(Sw) / m) * np.eye(m)

        # Bước 3: giải S_B w = lambda S_W w bằng phép làm trắng (whitening) S_W.
        #   S_W = U diag(D) U^T,   T = U diag(D^-1/2)   =>   T^T S_W T = I.
        #   Đặt w = T v thì bài toán trở thành (T^T S_B T) v = lambda v,
        #   là bài toán trị riêng ĐỐI XỨNG nên dùng được eigh và luôn ra số thực.
        D, U = np.linalg.eigh(Sw)
        T = U / np.sqrt(D)
        lam, V = np.linalg.eigh(T.T @ Sb @ T)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]

        # S_B có hạng tối đa C - 1 nên chỉ C - 1 hướng đầu có ý nghĩa.
        q_max = min(C - 1, m)
        q = q_max if self.n_components is None else min(self.n_components, q_max)
        self.scalings_ = (T @ V)[:, :q]
        self.eigenvalues_ = lam[:q]
        self.explained_variance_ratio_ = lam[:q] / lam[:q_max].sum()
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.scalings_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class Fisherfaces:
    """PCA rồi LDA, để tránh S_W suy biến khi số chiều lớn hơn số mẫu.

    Hạng của S_W tối đa là N - C. Với ảnh ORL (d = 10304) S_W không khả nghịch,
    nên trước hết chiếu PCA xuống n_pca <= N - C chiều, sau đó mới chạy LDA.

    Tham số
    -------
    n_pca        : số chiều PCA trung gian. None = N - C (lớn nhất cho phép).
    n_components : số hướng LDA (tối đa C - 1).
    """

    def __init__(self, n_pca=None, n_components=None, reg=1e-6):
        self.n_pca = n_pca
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        N = len(X)
        C = len(np.unique(y))
        n_pca_max = N - C
        n_pca = n_pca_max if self.n_pca is None else min(self.n_pca, n_pca_max)
        self.pca_ = PCA(n_components=n_pca).fit(X)
        Z = self.pca_.transform(X)
        self.lda_ = LDA(n_components=self.n_components, reg=self.reg).fit(Z, y)
        return self

    def transform(self, X):
        return self.lda_.transform(self.pca_.transform(X))

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    @property
    def fisherfaces_(self):
        """(q, d): mỗi hàng là một fisherface trong không gian pixel, W_pca @ W_lda."""
        return (self.pca_.components_.T @ self.lda_.scalings_).T
