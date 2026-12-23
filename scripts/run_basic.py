"""Chạy toàn bộ các bước cơ bản và lưu hình + kết quả vào outputs/.

Chạy từ thư mục gốc dự án:
    python scripts/run_basic.py

Nội dung:
  1. Đọc dữ liệu, tiền xử lý, hình EDA.
  2. Minh hoạ LBP.
  3. PCA: eigenfaces, phương sai tích luỹ, tái tạo.
  4. LDA: fisherfaces.
  5. Pipeline mẫu: PCA + k-NN với 5-fold cross-validation.
  6. K-Means trên đặc trưng PCA, đánh giá bằng silhouette, Rand Index, purity.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics, viz                                  # noqa: E402
from src.classifiers import KNN                               # noqa: E402
from src.clustering import KMeans                             # noqa: E402
from src.data import load_orl                                 # noqa: E402
from src.evaluation import PCAStream, cross_validate, stratified_kfold  # noqa: E402
from src.lbp import lbp_features                              # noqa: E402
from src.lda import Fisherfaces                               # noqa: E402
from src.pca import PCA                                       # noqa: E402
from src.preprocess import flatten_images, preprocess_dataset  # noqa: E402

FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = 0


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  đã lưu outputs/figures/{name}")


def main():
    # ------------------------------------------------------------------ 1
    print("1. Đọc và tiền xử lý dữ liệu")
    images_raw, y, _ = load_orl(ROOT / "data" / "orl")
    images = preprocess_dataset(images_raw)          # xám -> 112x92 -> cân bằng histogram
    shape = images.shape[1:]
    X = flatten_images(images)                       # (400, 10304), giá trị trong [0, 1]
    print(f"  {len(images)} ảnh, {len(np.unique(y))} người, kích thước {shape}, "
          f"{np.bincount(y).min()}-{np.bincount(y).max()} ảnh/người")
    save(viz.show_samples(images_raw, y), "01_anh_mau.png")
    save(viz.show_preprocessing(images_raw[0]), "02_can_bang_histogram.png")
    save(viz.show_faces_grid(X.mean(axis=0)[None, :], shape, ncols=1, symmetric=False,
                             suptitle="Mặt trung bình"), "03_mat_trung_binh.png")

    # ------------------------------------------------------------------ 2
    print("2. LBP")
    F_lbp = lbp_features(images, grid=(7, 7), variant="uniform")
    print(f"  đặc trưng LBP uniform lưới 7x7: {F_lbp.shape[1]} chiều")
    save(viz.show_lbp(images[0]), "04_lbp.png")

    # ------------------------------------------------------------------ 3
    print("3. PCA (Eigenfaces)")
    # Hình minh hoạ được fit trên TOÀN BỘ ảnh. Việc này chỉ để trực quan hoá;
    # mọi con số đánh giá ở bước 5 đều fit lại riêng trên từng fold.
    pca_full = PCA().fit(X)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    k90, k95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    print(f"  {pca_full.n_components_} thành phần có trị riêng dương; "
          f"90% phương sai tại k = {k90}, 95% tại k = {k95}")
    save(viz.show_faces_grid(pca_full.components_[:16], shape,
                             titles=[f"PC {i + 1}" for i in range(16)],
                             suptitle="16 eigenface đầu tiên"), "05_eigenfaces.png")
    save(viz.plot_cumulative_variance(pca_full.explained_variance_ratio_), "06_phuong_sai_tich_luy.png")
    save(viz.show_reconstructions(pca_full, X[0], shape), "07_tai_tao.png")

    # ------------------------------------------------------------------ 4
    print("4. LDA (Fisherfaces)")
    fisher = Fisherfaces(n_pca=150).fit(X, y)
    print(f"  PCA {fisher.pca_.n_components_} chiều -> LDA {fisher.lda_.scalings_.shape[1]} hướng")
    save(viz.show_faces_grid(fisher.fisherfaces_[:16], shape,
                             titles=[f"LD {i + 1}" for i in range(16)],
                             suptitle="16 fisherface đầu tiên"), "08_fisherfaces.png")

    # ------------------------------------------------------------------ 5
    print("5. Pipeline mẫu: PCA + k-NN, 5-fold cross-validation")
    folds = stratified_kfold(y, n_splits=5, seed=SEED)
    results = {"classification": [], "clustering": {}}
    best = None
    for k_nn in (1, 3):
        r = cross_validate(lambda: PCAStream(n_components=50), lambda: KNN(k=k_nn), images, y, folds)
        print(f"  PCA(50) + {k_nn}-NN: accuracy = {r['accuracy_mean']:.4f} +/- {r['accuracy_std']:.4f}, "
              f"F1 macro = {r['f1_macro_mean']:.4f} +/- {r['f1_macro_std']:.4f}")
        results["classification"].append({
            "stream": "PCA(50)", "classifier": f"{k_nn}-NN",
            **{key: r[key] for key in ("accuracy_mean", "accuracy_std", "f1_macro_mean",
                                       "f1_macro_std", "fold_accuracies")},
        })
        if best is None or r["accuracy_mean"] > best[1]["accuracy_mean"]:
            best = (k_nn, r)
    cm = best[1]["confusion_matrix"]
    save(viz.plot_confusion(cm, f"Confusion matrix: PCA(50) + {best[0]}-NN (cộng dồn 5 fold)"),
         "09_confusion_matrix.png")
    # Liệt kê các cặp bị nhầm nhiều nhất để đưa vào phần thảo luận.
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.argwhere(off > 0)
    pairs = sorted(pairs, key=lambda p: -off[p[0], p[1]])[:5]
    for i, j in pairs:
        print(f"    người {i + 1} bị nhận thành người {j + 1}: {off[i, j]} ảnh")

    # ------------------------------------------------------------------ 6
    print("6. K-Means trên đặc trưng PCA(50)")
    # Phân cụm là bài toán không giám sát: PCA không dùng nhãn nên fit trên toàn bộ ảnh là hợp lệ.
    Z = PCA(50).fit_transform(X)
    km = KMeans(n_clusters=40, n_init=10, seed=SEED).fit(Z)
    scores = {
        "silhouette": metrics.silhouette_score(Z, km.labels_),
        "rand_index": metrics.rand_index(y, km.labels_),
        "adjusted_rand_index": metrics.adjusted_rand_index(y, km.labels_),
        "purity": metrics.purity(y, km.labels_),
        "inertia": float(km.inertia_),
    }
    results["clustering"] = {"features": "PCA(50)", "method": "K-Means", "n_clusters": 40, **scores}
    for name, value in scores.items():
        print(f"  {name} = {value:.4f}")
    save(viz.plot_clusters_2d(Z[:, :2], km.labels_, y), "10_kmeans_2d.png")
    # Chọn 1 cụm thuần nhất và 2 cụm lẫn nhất (trong các cụm có >= 5 ảnh) để minh hoạ.
    T = metrics.contingency_table(y, km.labels_)
    sizes = T.sum(axis=1)
    pur = T.max(axis=1) / np.maximum(sizes, 1)
    big = np.flatnonzero(sizes >= 5)
    order = big[np.argsort(pur[big])]
    chosen = [int(order[-1]), int(order[0]), int(order[1])]
    cluster_ids = np.unique(km.labels_)
    save(viz.show_cluster_members(images, km.labels_, y, [cluster_ids[c] for c in chosen]),
         "11_thanh_vien_cum.png")

    out = ROOT / "outputs" / "results_basic.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu kết quả số vào outputs/{out.name}")


if __name__ == "__main__":
    main()
