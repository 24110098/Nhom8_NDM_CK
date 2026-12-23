"""Kernel PCA (mục 4.2, nâng cao): PCA trong không gian đặc trưng phi tuyến, kernel RBF.

Hai hàm hỗ trợ (rbf_kernel, median_gamma) và lớp KernelPCA đều ĐÃ CÀI bằng NumPy,
theo đúng các bước trong docstring, giống mẹo ma trận Gram của PCA ở mục 1.3 trong PDF hướng dẫn.

Đối chiếu: sklearn.decomposition.KernelPCA(kernel="rbf", gamma=...) trong scripts/verify_sklearn.py.
"""
import numpy as np

from .classifiers import euclidean_distances


def rbf_kernel(X, Y=None, gamma=1.0):
    """K[i, j] = exp(−gamma · ||x_i − y_j||²). euclidean_distances của src trả về khoảng cách BÌNH PHƯƠNG."""
    X = np.asarray(X, dtype=np.float64)
    Y = X if Y is None else np.asarray(Y, dtype=np.float64)
    D2 = np.maximum(euclidean_distances(X, Y), 0.0)
    return np.exp(-gamma * D2)


def median_gamma(X):
    """Chọn gamma theo trung vị: gamma = 1 / trung vị của ||x_i − x_j||² trên mọi cặp i < j.

    Khi đó exp(−gamma · d²) ≈ e^−1 với cặp có khoảng cách "điển hình": kernel không quá nhọn
    (mọi điểm thành cô lập) cũng không quá phẳng (gần như tuyến tính). Nên thử thêm ×10 và ÷10.
    """
    X = np.asarray(X, dtype=np.float64)
    D2 = euclidean_distances(X, X)
    iu = np.triu_indices(len(X), 1)
    return 1.0 / float(np.median(D2[iu]))


class KernelPCA:
    """Kernel PCA với kernel RBF.

    Tham số
    -------
    n_components : số thành phần giữ lại.
    gamma        : tham số kernel RBF; None = dùng median_gamma(X) lúc fit.

    Thuộc tính sau khi fit (đặt tên giống scikit-learn)
    ------------------------------------------------------
    X_fit_        : (N, d) dữ liệu huấn luyện (cần để tính kernel với điểm mới).
    gamma_        : gamma thực sự đã dùng.
    eigenvalues_  : (k,) trị riêng lớn nhất của ma trận kernel đã canh giữa, giảm dần.
    eigenvectors_ : (N, k) vector riêng tương ứng (cột), độ dài 1.
    K_fit_rows_   : (N,) trung bình từng cột của K huấn luyện (dùng khi canh giữa kernel điểm mới).
    K_fit_all_    : trung bình toàn bộ K huấn luyện.

    Gợi ý cài đặt
    -------------
    fit(X):
      1. gamma_ = gamma hoặc median_gamma(X);  K = rbf_kernel(X, gamma=gamma_)        (N x N)
      2. Canh giữa trong không gian đặc trưng, với 1_N là ma trận N x N toàn 1/N:
             K~ = K − 1_N K − K 1_N + 1_N K 1_N
         Viết bằng trung bình cho nhanh:
             r = K.mean(axis=0);  a = K.mean()
             K~ = K − r[None, :] − r[:, None] + a
         Lưu K_fit_rows_ = r, K_fit_all_ = a.
      3. lam, V = np.linalg.eigh(K~)   (eigh trả về TĂNG dần: đảo ngược để giảm dần)
      4. Giữ n_components cặp đầu; bỏ trị riêng <= 1e-12 (đặt lam = 1e-12 nếu cần để tránh chia 0).
      5. eigenvalues_ = lam[:k], eigenvectors_ = V[:, :k]; return self

    fit_transform(X):  z_ik = sqrt(lambda_k) · v_ik   ->   fit(X) rồi trả về eigenvectors_ * sqrt(eigenvalues_)

    transform(Xnew)  (điểm mới, ví dụ ảnh kiểm thử):
      1. Kn = rbf_kernel(Xnew, X_fit_, gamma_)                                    (M x N)
      2. Canh giữa theo thống kê của tập huấn luyện:
             Kn~ = Kn − K_fit_rows_[None, :] − Kn.mean(axis=1, keepdims=True) + K_fit_all_
      3. Z = Kn~ @ eigenvectors_ / sqrt(eigenvalues_)
      (Kiểm tra: transform(X_fit_) phải bằng fit_transform(X_fit_).)

    Lưu ý: vector riêng chỉ xác định đến DẤU, nên khi so với scikit-learn hãy so |toạ độ|
    hoặc đổi dấu từng cột cho khớp.
    """

    def __init__(self, n_components=2, gamma=None):
        self.n_components = n_components
        self.gamma = gamma

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.X_fit_ = X
        # Bước 1: ma trận kernel RBF trên tập huấn luyện (N x N).
        self.gamma_ = float(self.gamma) if self.gamma is not None else median_gamma(X)
        K = rbf_kernel(X, gamma=self.gamma_)

        # Bước 2: canh giữa trong không gian đặc trưng (K~ = K − 1_N K − K 1_N + 1_N K 1_N).
        r = K.mean(axis=0)
        a = float(K.mean())
        Kc = K - r[None, :] - r[:, None] + a
        Kc = (Kc + Kc.T) / 2.0  # khử sai số làm tròn để eigh nhận ma trận đối xứng tuyệt đối
        self.K_fit_rows_ = r
        self.K_fit_all_ = a

        # Bước 3: phân rã trị riêng; eigh trả về tăng dần nên đảo lại thành giảm dần.
        lam, V = np.linalg.eigh(Kc)
        lam, V = lam[::-1], V[:, ::-1]

        # Bước 4: giữ k cặp đầu, chặn trị riêng quá nhỏ để tránh chia cho 0.
        k = min(self.n_components, len(lam))
        self.eigenvalues_ = np.maximum(lam[:k], 1e-12)
        self.eigenvectors_ = V[:, :k]
        return self

    def fit_transform(self, X):
        # Toạ độ của điểm huấn luyện: z_ik = sqrt(lambda_k) · v_ik.
        self.fit(X)
        return self.eigenvectors_ * np.sqrt(self.eigenvalues_)

    def transform(self, X):
        # Bước 1: kernel giữa điểm mới và tập huấn luyện (M x N).
        Kn = rbf_kernel(X, self.X_fit_, gamma=self.gamma_)
        # Bước 2: canh giữa theo thống kê của tập HUẤN LUYỆN (không học gì từ điểm mới).
        Kn = Kn - self.K_fit_rows_[None, :] - Kn.mean(axis=1, keepdims=True) + self.K_fit_all_
        # Bước 3: chiếu lên các trục chính.
        return Kn @ self.eigenvectors_ / np.sqrt(self.eigenvalues_)
