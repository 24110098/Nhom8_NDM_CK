"""Hàm vẽ hình dùng chung cho script, notebook và báo cáo.

Vẽ hình không phải phần tính toán lõi nên dùng Matplotlib. Mỗi hàm trả về Figure;
người gọi tự quyết định hiển thị (notebook) hay lưu file (script).
"""
import matplotlib.pyplot as plt
import numpy as np

from .lbp import N_BINS_UNIFORM, lbp_basic, lbp_uniform
from .preprocess import equalize_hist


def _hide_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([])
        ax.set_yticks([])


def show_samples(images, y, people=(0, 1, 2, 3), per_person=8):
    """Lưới ảnh mẫu: mỗi hàng là một người."""
    fig, axes = plt.subplots(len(people), per_person, figsize=(per_person * 1.1, len(people) * 1.35))
    for r, person in enumerate(people):
        idx = np.flatnonzero(y == person)[:per_person]
        for c, i in enumerate(idx):
            axes[r, c].imshow(images[i], cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_ylabel(f"Người {person + 1}", rotation=0, ha="right", va="center")
    _hide_axes(axes)
    fig.suptitle("Ảnh mẫu trong tập ORL (mỗi hàng một người)")
    fig.tight_layout()
    return fig


def show_preprocessing(img_raw):
    """Một ảnh trước và sau cân bằng histogram, kèm histogram mức xám."""
    img_eq = equalize_hist(img_raw)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(img_raw, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Ảnh gốc")
    axes[1].hist(img_raw.ravel(), bins=64, range=(0, 255), color="0.35")
    axes[1].set_title("Histogram gốc")
    axes[2].imshow(img_eq, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Sau cân bằng")
    axes[3].hist(img_eq.ravel(), bins=64, range=(0, 255), color="0.35")
    axes[3].set_title("Histogram sau cân bằng")
    _hide_axes([axes[0], axes[2]])
    for ax in (axes[1], axes[3]):
        ax.set_xlabel("Mức xám")
        ax.set_ylabel("Số pixel")
    fig.tight_layout()
    return fig


def show_lbp(img, grid=(7, 7), cell=(2, 2)):
    """Ảnh gốc, ảnh mã LBP cơ bản, ảnh nhãn uniform kèm lưới ô, histogram của một ô."""
    basic = lbp_basic(img)
    uni = lbp_uniform(img)
    h, w = uni.shape
    ys = np.linspace(0, h, grid[0] + 1).astype(int)
    xs = np.linspace(0, w, grid[1] + 1).astype(int)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.8]})
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Ảnh đã tiền xử lý")
    axes[1].imshow(basic, cmap="gray")
    axes[1].set_title("Mã LBP cơ bản (0-255)")
    axes[2].imshow(uni, cmap="gray")
    axes[2].set_title(f"Nhãn LBP uniform, lưới {grid[0]}x{grid[1]}")
    for yy in ys[1:-1]:
        axes[2].axhline(yy - 0.5, color="tab:orange", lw=0.6)
    for xx in xs[1:-1]:
        axes[2].axvline(xx - 0.5, color="tab:orange", lw=0.6)
    i, j = cell
    axes[2].add_patch(plt.Rectangle((xs[j] - 0.5, ys[i] - 0.5), xs[j + 1] - xs[j], ys[i + 1] - ys[i],
                                    fill=False, ec="tab:red", lw=2))
    _hide_axes(axes[:3])

    patch = uni[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
    hist = np.bincount(patch.ravel(), minlength=N_BINS_UNIFORM) / patch.size
    axes[3].bar(np.arange(N_BINS_UNIFORM), hist, color="0.35")
    axes[3].set_title(f"Histogram 59 bin của ô ({i}, {j}) (khung đỏ)")
    axes[3].set_xlabel("Nhãn uniform (bin 58 = mọi mẫu không uniform)")
    axes[3].set_ylabel("Tần suất")
    fig.tight_layout()
    return fig


def show_faces_grid(vectors, shape, titles=None, ncols=8, suptitle=None, symmetric=True):
    """Vẽ các vector (mỗi hàng một vector d chiều) dưới dạng ảnh kích thước `shape`.

    symmetric=True: thang màu đối xứng quanh 0 (đỏ dương, xanh âm), hợp với
    eigenfaces/fisherfaces vì dấu của chúng mang ý nghĩa.
    """
    n = len(vectors)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.25, nrows * 1.95))
    axes = np.atleast_2d(axes)
    for k, ax in enumerate(axes.ravel()):
        if k < n:
            v = vectors[k].reshape(shape)
            if symmetric:
                m = np.abs(v).max()
                ax.imshow(v, cmap="RdBu_r", vmin=-m, vmax=m)
            else:
                ax.imshow(v, cmap="gray")
            if titles is not None:
                ax.set_title(titles[k], fontsize=8)
        else:
            ax.axis("off")
    _hide_axes(axes)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def plot_cumulative_variance(ratio, marks=(0.90, 0.95)):
    """Phương sai tích luỹ theo số thành phần PCA; đánh dấu k đạt các ngưỡng."""
    cum = np.cumsum(ratio)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(1, len(cum) + 1), cum, color="tab:blue")
    for m in marks:
        k = int(np.searchsorted(cum, m) + 1)
        ax.axhline(m, color="0.7", lw=0.8, ls="--")
        ax.plot([k], [cum[k - 1]], "o", color="tab:red")
        ax.annotate(f"{int(m * 100)}% tại k = {k}", (k, cum[k - 1]), textcoords="offset points",
                    xytext=(8, -12))
    ax.set_xlabel("Số thành phần k")
    ax.set_ylabel("Tỉ lệ phương sai tích luỹ")
    ax.set_title("PCA: phương sai giữ lại theo số chiều")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    return fig


def show_reconstructions(pca, x, shape, ks=(5, 20, 50, 100, 200)):
    """Ảnh gốc và ảnh tái tạo từ k thành phần đầu tiên."""
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=((len(ks) + 1) * 1.6, 2.3))
    axes[0].imshow(x.reshape(shape), cmap="gray")
    axes[0].set_title("Gốc", fontsize=9)
    z = (x - pca.mean_) @ pca.components_.T
    for ax, k in zip(axes[1:], ks):
        k = min(k, pca.n_components_)
        x_hat = pca.mean_ + z[:k] @ pca.components_[:k]
        ax.imshow(x_hat.reshape(shape), cmap="gray")
        ax.set_title(f"k = {k}", fontsize=9)
    _hide_axes(axes)
    fig.suptitle("Tái tạo khuôn mặt từ k eigenface")
    fig.tight_layout()
    return fig


def plot_confusion(cm, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Số ảnh")
    fig.tight_layout()
    return fig


def plot_clusters_2d(Z2, cluster_labels, true_labels, method="K-Means"):
    """Hai biểu đồ 2D cạnh nhau: tô theo cụm tìm được và tô theo danh tính thật.

    Điểm nhiễu (nhãn -1 của DBSCAN) được vẽ bằng dấu x màu xám.
    """
    cluster_labels = np.asarray(cluster_labels)
    noise = cluster_labels == -1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, lab, title in ((axes[0], cluster_labels, f"Tô màu theo cụm {method}"),
                           (axes[1], true_labels, "Tô màu theo danh tính thật")):
        lab = np.asarray(lab)
        if ax is axes[0] and noise.any():
            ax.scatter(Z2[noise, 0], Z2[noise, 1], c="lightgray", marker="x", s=14, label="nhiễu")
            ax.scatter(Z2[~noise, 0], Z2[~noise, 1], c=lab[~noise], cmap="nipy_spectral", s=14)
            ax.legend(loc="best", fontsize=8)
        else:
            ax.scatter(Z2[:, 0], Z2[:, 1], c=lab, cmap="nipy_spectral", s=14)
        ax.set_title(title)
        ax.set_xlabel("Thành phần chính 1")
    axes[0].set_ylabel("Thành phần chính 2")
    fig.tight_layout()
    return fig


def show_cluster_members(images, cluster_labels, true_labels, clusters, max_per=10):
    """Ảnh thành viên của vài cụm; tiêu đề mỗi ảnh là danh tính thật để thấy cụm thuần hay lẫn."""
    fig, axes = plt.subplots(len(clusters), max_per, figsize=(max_per * 1.05, len(clusters) * 1.45))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(clusters):
        idx = np.flatnonzero(cluster_labels == c)[:max_per]
        for k in range(max_per):
            ax = axes[r, k]
            if k < len(idx):
                ax.imshow(images[idx[k]], cmap="gray")
                ax.set_title(f"người {true_labels[idx[k]] + 1}", fontsize=7)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel("Nhiễu" if c == -1 else f"Cụm {c}", rotation=0, ha="right", va="center")
    _hide_axes(axes)
    fig.tight_layout()
    return fig


def plot_k_distance(kd, k, eps=None):
    """Đồ thị k-distance (đã sắp tăng dần) để chọn eps cho DBSCAN tại khuỷu tay."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(len(kd)), kd)
    if eps is not None:
        ax.axhline(eps, color="tab:red", ls="--", label=f"eps = {eps:.3g}")
        ax.legend()
    ax.set_xlabel("Điểm (sắp theo khoảng cách tăng dần)")
    ax.set_ylabel(f"Khoảng cách tới láng giềng thứ {k}")
    ax.set_title("Đồ thị k-distance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
