"""PCA (Eigenfaces) tự cài bằng phân rã trị riêng.

Tên thuộc tính đặt giống scikit-learn (mean_, components_, explained_variance_)
để dễ đối chiếu.
"""
import numpy as np


class PCA:
    """Phân tích thành phần chính.

    Tham số
    -------
    n_components : số thành phần giữ lại. None = giữ tất cả thành phần có trị riêng dương.

    Thuộc tính sau khi fit
    ----------------------
    mean_                     : (d,) vector trung bình của tập huấn luyện.
    components_               : (k, d) mỗi HÀNG là một vector riêng (một eigenface).
    explained_variance_       : (k,) trị riêng lambda_k của ma trận hiệp phương sai.
    explained_variance_ratio_ : (k,) tỉ lệ phương sai mà mỗi thành phần giữ lại.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        N, d = X.shape

        # Bước 1: trừ trung bình. Quên bước này thì thành phần đầu chỉ là mặt trung bình.
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        if d > N:
            # Bước 2a (mẹo Gram): ma trận hiệp phương sai S = Xc^T Xc / (N-1) có kích
            # thước d x d (10304 x 10304 với ảnh ORL), phân rã rất chậm. Thay vào đó
            # phân rã G = Xc Xc^T chỉ N x N. Nếu G v = gamma v thì
            #     (Xc^T Xc)(Xc^T v) = Xc^T (G v) = gamma (Xc^T v)
            # nên w = Xc^T v là vector riêng của S, với trị riêng gamma / (N-1).
            G = Xc @ Xc.T
            #tính trị riêng và vecto riêng (cột)
            gamma, V = np.linalg.eigh(G)          # eigh: dành cho ma trận đối xứng
            order = np.argsort(gamma)[::-1]       # eigh trả tăng dần -> đảo thành giảm dần
            gamma, V = gamma[order], V[:, order]  # xếp trị riêng giảm dần, xếp cột vecto riêng theo thứ tự trị riêng mới
            # Dữ liệu đã trừ trung bình có hạng tối đa N-1: bỏ các trị riêng ~ 0
            # để tránh chia cho số rất nhỏ.
            keep = gamma > gamma[0] * 1e-10     #kiểm tra trị riêng lớp hơn ngưỡng->giữ
            gamma, V = gamma[keep], V[:, keep]
            #chuyển vecto riêng từ N chiều -> d chiều
            # ||Xc^T v||^2 = v^T G v = gamma  ->  chia sqrt(gamma) để w có độ dài 1.
            W = (Xc.T @ V) / np.sqrt(gamma)
            #trị riêng ma trận hiệp phương sai
            eigvals = gamma / (N - 1)
        else:
            # Bước 2b: d nhỏ thì phân rã trực tiếp ma trận hiệp phương sai.
            S = (Xc.T @ Xc) / (N - 1)
            eigvals, W = np.linalg.eigh(S)
            order = np.argsort(eigvals)[::-1]
            eigvals, W = eigvals[order], W[:, order]
            keep = eigvals > max(eigvals[0], 0) * 1e-10
            eigvals, W = eigvals[keep], W[:, keep]

        # Tổng phương sai = tổng mọi trị riêng (tính TRƯỚC khi cắt còn k thành phần).
        # tổng trị riêng = trace
        total_var = eigvals.sum()

        # số thành phần chính cần giữ (tất cả) hoặc (được chỉ định và không quá số thành phần thực)
        k = len(eigvals) if self.n_components is None else min(self.n_components, len(eigvals))
        self.components_ = W[:, :k].T #lấy tất cả các hàng và cột K đầu tiên (dxk ->kxd: mỗi hàng 1 tp chính)
        self.explained_variance_ = eigvals[:k]  # lưu phương sai thành phần chính (lấy k trị riêng lớn nhất)
        self.explained_variance_ratio_ = eigvals[:k] / total_var #tính tỷ lệ phương sai đc giải thích = ps phần giữ lại/ tổng psai
        self.n_components_ = k #số lượng thành phần thực tế được giữ lại
        return self

    def transform(self, X):
        """Chiếu: z = W^T (x - mu). Trả về (N, k)."""
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Tái tạo: x_hat = mu + W z. Trả về (N, d)."""
        return np.asarray(Z) @ self.components_ + self.mean_
