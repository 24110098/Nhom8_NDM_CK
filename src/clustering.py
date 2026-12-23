"""Phân cụm: K-Means (k-means++) và DBSCAN (phương pháp thứ hai nhóm chọn)."""
import numpy as np

from .classifiers import cosine_distances, euclidean_distances


class KMeans:
    """K-Means với khởi tạo k-means++ và nhiều lần khởi tạo.

    Tham số
    -------
    n_clusters : số cụm K.
    n_init     : số lần chạy với khởi tạo khác nhau; giữ lần có J nhỏ nhất.
    max_iter   : số vòng lặp tối đa mỗi lần chạy.
    seed       : hạt giống ngẫu nhiên để kết quả tái lặp được.

    Thuộc tính sau khi fit
    ----------------------
    labels_          : (N,) nhãn cụm của từng mẫu.
    cluster_centers_ : (K, d) tâm cụm.
    inertia_         : J = tổng bình phương khoảng cách từ mẫu đến tâm cụm của nó.
    """

    def __init__(self, n_clusters=8, n_init=10, max_iter=300, seed=0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

    def _init_centers(self, X, rng):
        """k-means++: chọn tâm kế tiếp với xác suất tỉ lệ D(x)^2,
        D(x) là khoảng cách từ x đến tâm gần nhất đã chọn. Giúp các tâm ban đầu rải xa nhau."""
        N = len(X)
        centers = [X[rng.integers(N)]]
        d2 = euclidean_distances(X, centers[0][None, :]).ravel()
        for _ in range(1, self.n_clusters):
            total = d2.sum()
            probs = d2 / total if total > 0 else np.full(N, 1.0 / N)
            centers.append(X[rng.choice(N, p=probs)])
            d2 = np.minimum(d2, euclidean_distances(X, centers[-1][None, :]).ravel())
        return np.stack(centers)

    def _run_once(self, X, rng):
        centers = self._init_centers(X, rng)
        labels = None
        for _ in range(self.max_iter):
            # Bước gán: mỗi mẫu về tâm gần nhất.
            D = euclidean_distances(X, centers)
            new_labels = D.argmin(axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break   # nhãn không đổi -> đã hội tụ
            labels = new_labels
            # Bước cập nhật: mỗi tâm dời về trung bình các mẫu của nó.
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    centers[k] = members.mean(axis=0)
                else:
                    # Cụm rỗng: đặt lại tâm tại mẫu đang xa tâm của nó nhất.
                    far = D[np.arange(len(X)), labels].argmax()
                    centers[k] = X[far]
        D = euclidean_distances(X, centers)
        labels = D.argmin(axis=1)
        inertia = D[np.arange(len(X)), labels].sum()
        return labels, centers, inertia

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            labels, centers, inertia = self._run_once(X, rng)
            if best is None or inertia < best[2]:
                best = (labels, centers, inertia)
        self.labels_, self.cluster_centers_, self.inertia_ = best
        return self

    def predict(self, X):
        return euclidean_distances(np.asarray(X, dtype=np.float64), self.cluster_centers_).argmin(axis=1)

# ---------------------------------------------------------------------------
# Phân cụm phân cấp gộp: phương pháp phân cụm 
# ---------------------------------------------------------------------------
class Agglomerative:
    """Phân cụm phân cấp gộp (agglomerative)."""

    def __init__(self, n_clusters=40):
        self.n_clusters = n_clusters

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        N = len(X)
        if not 1 <= self.n_clusters <= N:
            raise ValueError(f"n_clusters phải nằm trong [1, {N}]")

        sq = (X**2).sum(axis=1)
        D = np.maximum(sq[:, None] + sq[None,:] - 2.0 * (X @ X.T), 0.0)
        np.fill_diagonal(D, np.inf) 

        active = np.ones(N, dtype=bool) 
        size = np.ones(N) 
        labels = np.arange(N) 
        node_id =np.arange(N)
        merges =np.empty((N - 1, 4)) 
        snapshot = labels.copy() if self.n_clusters == N else None

        for step in range (N - 1):
            a, b = np.unravel_index(np.argmin(D), D.shape)
            a, b = min(a, b), max(a, b)
            d_ab = D[a, b]

            k = active.copy()
            k[[a, b]] = False
            Dak, Dbk = D[a, k], D[b, k]
            na, nb, nk = size[a], size[b], size[k]
            new = ((na + nk) * Dak + (nb + nk) * Dbk - nk * d_ab) / (na + nb + nk)
            D[a, k] = new
            D[k, a] = new

            D[b, :] = np.inf
            D[:, b] = np.inf
            active[b] = False

            labels[labels == b] = a
            size[a] = na + nb

            merges[step] = (node_id[a], node_id[b], np.sqrt(d_ab), size[a])
            node_id[a] = N + step

            if N - (step + 1) == self.n_clusters:
                snapshot = labels.copy()

        _, self.labels_ = np.unique(snapshot, return_inverse=True)
        self.merges_ = merges
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
    
# ---------------------------------------------------------------------------
# DBSCAN: phương pháp phân cụm 
# ---------------------------------------------------------------------------
def pairwise_distances(X, metric="euclidean"):
    """Ma trận khoảng cách N x N (Euclid KHÔNG bình phương, hoặc cosine = 1 - cos)."""
    X = np.asarray(X, dtype=np.float64)
    if metric == "euclidean":
        return np.sqrt(np.maximum(euclidean_distances(X, X), 0.0))
    if metric == "cosine":
        return cosine_distances(X, X)
    raise ValueError(f"metric không hợp lệ: {metric}")


def k_distance(X, k, metric="euclidean"):
    """Khoảng cách từ mỗi điểm tới láng giềng thứ k (TÍNH CẢ chính nó, giống quy ước
    min_samples của DBSCAN), đã sắp xếp tăng dần. Vẽ đường này để chọn eps tại
    "khuỷu tay" (knee) của đồ thị k-distance.
    """
    D = pairwise_distances(X, metric)
    # Cột 0 sau khi sort là khoảng cách tới chính nó (= 0), nên láng giềng thứ k ở cột k - 1.
    return np.sort(np.sort(D, axis=1)[:, k - 1])


class DBSCAN:
    """Density-Based Spatial Clustering of Applications with Noise.

    Khái niệm (với eps và min_samples):
      - Láng giềng eps của p: N(p) = {q : d(p, q) <= eps}, TÍNH CẢ p.
      - p là điểm lõi (core) nếu |N(p)| >= min_samples.
      - q nằm trong N(p) của một điểm lõi p nhưng bản thân không là lõi: điểm biên (border).
      - Không lõi, không biên: nhiễu (noise), nhãn = -1.
    Một cụm = tập lớn nhất các điểm lõi "nối mật độ" với nhau, cộng các điểm biên của chúng.

    Gợi ý cài đặt cho fit(X):
      1. D = pairwise_distances(X, self.metric) (đã có sẵn ở trên).
      2. neighbors = [np.flatnonzero(D[i] <= self.eps) for i in range(N)]
         core = np.array([len(nb) >= self.min_samples for nb in neighbors])
      3. labels = np.full(N, -1); cluster_id = 0
         Duyệt i = 0..N-1: nếu core[i] và labels[i] == -1:
           a. labels[i] = cluster_id; stack = [i]
           b. Trong khi stack còn phần tử: p = stack.pop()
                với mỗi q trong neighbors[p]:
                  nếu labels[q] == -1: labels[q] = cluster_id
                                       nếu core[q]: stack.append(q)   # chỉ điểm LÕI mới lan tiếp
           c. cluster_id += 1
         (Đây là BFS/DFS trên đồ thị nối các điểm lõi; điểm biên được gán nhưng không lan.)
      4. self.labels_ = labels; self.core_sample_mask_ = core;
         self.n_clusters_ = cluster_id; return self

    Lưu ý:
      - Không cần chọn số cụm K: số cụm do eps và min_samples quyết định.
      - Điểm biên nằm trong eps của lõi thuộc HAI cụm sẽ thuộc cụm duyệt trước; sklearn
        cũng vậy, nên vài điểm biên có thể khác nhãn khi đối chiếu (ARI vẫn ~1).
      - Chọn eps bằng đồ thị k_distance(X, k=min_samples), KHÔNG dùng nhãn thật để chọn.

    Đối chiếu: sklearn.cluster.DBSCAN(eps, min_samples=..., metric=...):
      mặt nạ điểm lõi phải trùng khớp hoàn toàn, ARI giữa hai kết quả ~ 1.
    """

    def __init__(self, eps=0.5, min_samples=4, metric="euclidean"):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

    def fit(self, X):
        # 1. Ma trận khoảng cách N x N (Euclid không bình phương, hoặc cosine).
        D = pairwise_distances(X, self.metric)
        N = len(D)
        # 2. Láng giềng trong bán kính eps (TÍNH CẢ chính nó) và điểm lõi.
        neighbors = [np.flatnonzero(D[i] <= self.eps) for i in range(N)]
        core = np.array([len(nb) >= self.min_samples for nb in neighbors], dtype=bool)
        # 3. Lan cụm từ từng điểm lõi chưa có nhãn (duyệt theo chiều sâu bằng ngăn xếp).
        labels = np.full(N, -1, dtype=int)
        cluster_id = 0
        for i in range(N):
            if not core[i] or labels[i] != -1:
                continue
            labels[i] = cluster_id
            stack = [i]
            while stack:
                p = stack.pop()
                for q in neighbors[p]:
                    if labels[q] == -1:
                        labels[q] = cluster_id          # điểm lõi hoặc điểm biên vào cụm
                        if core[q]:
                            stack.append(q)             # chỉ điểm LÕI mới lan tiếp
            cluster_id += 1
        # 4. Điểm còn nhãn -1 là nhiễu.
        self.labels_ = labels
        self.core_sample_mask_ = core
        self.n_clusters_ = cluster_id
        return self
