"""Sinh khung notebooks 02-07 cho nhóm. CẢNH BÁO: ghi đè notebook đã có.

    python scripts/make_notebook_skeletons.py          # sinh cả 6
    python scripts/make_notebook_skeletons.py 05       # chỉ sinh lại notebook 05
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.strip("\n")}

def header(num, title, owner_tasks, checklist):
    return md(f"""
# Notebook {num}: {title}

**Người phụ trách:** _(điền tên)_  ·  **Ngày cập nhật:** _(điền)_

**Việc cần làm:**
{owner_tasks}

**Checklist trước khi gửi nhóm:**
{checklist}
- [ ] Kernel → Restart & Run All chạy hết không lỗi
- [ ] Đã chạy `python scripts/verify_sklearn.py` và `python app/test_services.py` nếu có sửa `src/`
- [ ] Hình lưu vào `outputs/figures/{num}_*.png`, bảng lưu vào `outputs/tables/{num}_*.csv`

> Quy ước: notebook chỉ **gọi** hàm trong `src/`, không định nghĩa lại thuật toán.
> Các ô có `# TODO` là phần nhóm cần làm; ô sẽ báo `NotImplementedError` cho tới khi khung trong `src/` được cài.
""")

def setup(num, extra_imports):
    return code(f"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src import metrics, viz
from src.data import load_orl
from src.preprocess import preprocess_dataset, flatten_images
from src.evaluation import stratified_kfold, cross_validate
{extra_imports}

SEED = 0
FIG_DIR = ROOT / "outputs" / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = ROOT / "outputs" / "tables";  TAB_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    plt.savefig(FIG_DIR / f"{num}_{{name}}.png", dpi=150, bbox_inches="tight")

def save_table(df, name):
    df.to_csv(TAB_DIR / f"{num}_{{name}}.csv", index=False)
    return df
""")

LOAD = code("""
images_raw, y, paths = load_orl(ROOT / "data" / "orl")
images = preprocess_dataset(images_raw)          # (400, 112, 92), đã cân bằng histogram
folds = stratified_kfold(y, n_splits=5, seed=0)  # DÙNG CHUNG cho mọi notebook, đừng đổi seed
print(images.shape, len(folds), "folds")
""")

ONLY = sys.argv[1:]


def write(name, cells):
    if ONLY and name[:2] not in ONLY:
        return
    import copy; cells = copy.deepcopy(cells)
    nb = {"cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
        c["source"] = [l + "\n" for l in c["source"].split("\n")]
        c["source"][-1] = c["source"][-1].rstrip("\n")
    (NB / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", name)

# ---------------------------------------------------------------- 02 LBP
write("02_lbp.ipynb", [
    header("02", "Đặc trưng LBP",
           "- Cài `lbp_riu2` trong `src/lbp.py` (10 bin, bất biến xoay)\n"
           "- Cài `LBPStream` trong `src/evaluation.py`\n"
           "- So sánh 3 biến thể 256 / 59 / 10 bin và khảo sát kích thước lưới",
           "- [ ] `lbp_riu2` khớp `skimage.feature.local_binary_pattern(method='uniform')` (thêm vào verify_sklearn.py)"),
    setup("02", "from src.lbp import lbp_basic, lbp_uniform, lbp_riu2, lbp_features\n"
                "from src.evaluation import LBPStream\nfrom src.classifiers import KNN"),
    LOAD,
    md("## 1. Lý thuyết tóm tắt\n\n_(Viết 3–5 câu: LBP cơ bản, mẫu uniform, riu2 bất biến xoay là gì; vì sao chia lưới.)_"),
    md("## 2. Minh hoạ ảnh mã LBP của 3 biến thể"),
    code("""
img = images[0]
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
axes[0].imshow(img, cmap="gray"); axes[0].set_title("Ảnh gốc")
axes[1].imshow(lbp_basic(img), cmap="gray"); axes[1].set_title("LBP cơ bản (256)")
axes[2].imshow(lbp_uniform(img), cmap="gray"); axes[2].set_title("Uniform (59)")
# TODO: bỏ comment sau khi cài lbp_riu2
# axes[3].imshow(lbp_riu2(img), cmap="gray"); axes[3].set_title("riu2 (10)")
for a in axes: a.axis("off")
save_fig("ma_lbp"); plt.show()
"""),
    md("## 3. So sánh biến thể (lưới 7×7, 1-NN chi-square)"),
    code("""
# TODO: cần LBPStream. Mỗi biến thể chạy cross_validate với cùng folds.
rows = []
for variant in ["basic", "uniform", "riu2"]:
    r = cross_validate(lambda: LBPStream(grid=(7, 7), variant=variant),
                       lambda: KNN(k=1, metric="chi2"), images, y, folds)
    rows.append({"bien_the": variant, "acc": r["accuracy_mean"], "acc_std": r["accuracy_std"],
                 "f1": r["f1_macro_mean"]})
save_table(pd.DataFrame(rows), "so_sanh_bien_the")
"""),
    md("## 4. Khảo sát kích thước lưới"),
    code("""
# TODO: thử các lưới, vẽ accuracy theo số ô
grids = [(3, 3), (5, 5), (7, 7), (9, 9)]
rows = []
for g in grids:
    r = cross_validate(lambda: LBPStream(grid=g, variant="uniform"),
                       lambda: KNN(k=1, metric="chi2"), images, y, folds)
    rows.append({"luoi": f"{g[0]}x{g[1]}", "acc": r["accuracy_mean"], "acc_std": r["accuracy_std"]})
df = save_table(pd.DataFrame(rows), "khao_sat_luoi")
plt.errorbar(df["luoi"], df["acc"], yerr=df["acc_std"], marker="o"); plt.ylabel("Accuracy")
save_fig("khao_sat_luoi"); plt.show()
"""),
    md("## 5. Nhận xét\n\n_(Biến thể nào tốt nhất, đánh đổi số chiều/độ chính xác, lưới nào hợp lý.)_"),
])

# ---------------------------------------------------------------- 03 Giảm chiều
write("03_giam_chieu.ipynb", [
    header("03", "Giảm chiều PCA và LDA",
           "- Cài `LDAStream` và `survey_dimensions` trong `src/evaluation.py`\n"
           "- Khảo sát accuracy theo số chiều: PCA k = 5..200, LDA 5..39\n"
           "- Vẽ hai đường trên cùng một hình, có thanh sai số",
           "- [ ] Ghi rõ k tối ưu của PCA và LDA vào bảng"),
    setup("03", "from src.pca import PCA\nfrom src.lda import Fisherfaces\n"
                "from src.evaluation import PCAStream, LDAStream, survey_dimensions\nfrom src.classifiers import KNN"),
    LOAD,
    md("## 1. Lý thuyết tóm tắt\n\n_(PCA tối đa phương sai, LDA tối đa tỉ số S_B/S_W; vì sao LDA cần PCA trước và tối đa C−1 = 39 chiều.)_"),
    md("## 2. Phương sai tích luỹ của PCA"),
    code("""
pca = PCA().fit(flatten_images(images))
viz.plot_cumulative_variance(pca.explained_variance_ratio_)
save_fig("phuong_sai_tich_luy"); plt.show()
"""),
    md("## 3. Khảo sát số chiều"),
    code("""
# TODO: cần survey_dimensions và LDAStream
knn = lambda: KNN(k=1, metric="euclidean")
ks_pca = [5, 10, 20, 30, 50, 75, 100, 150, 200]
ks_lda = [5, 10, 15, 20, 25, 30, 35, 39]
res_pca = survey_dimensions(lambda k: PCAStream(n_components=k), knn, images, y, folds, ks_pca)
res_lda = survey_dimensions(lambda k: LDAStream(n_components=k), knn, images, y, folds, ks_lda)

df = pd.DataFrame([("PCA", *r) for r in res_pca] + [("LDA", *r) for r in res_lda],
                  columns=["phuong_phap", "k", "acc", "acc_std"])
save_table(df, "khao_sat_so_chieu")
"""),
    code("""
for name, g in df.groupby("phuong_phap"):
    plt.errorbar(g["k"], g["acc"], yerr=g["acc_std"], marker="o", capsize=3, label=name)
plt.xlabel("Số chiều"); plt.ylabel("Accuracy (5-fold)"); plt.legend(); plt.grid(alpha=.3)
save_fig("khao_sat_so_chieu"); plt.show()
"""),
    md("## 4. Fisherfaces đầu tiên"),
    code("""
# TODO (tuỳ chọn): fit Fisherfaces trên toàn bộ dữ liệu chỉ để minh hoạ, rồi
# viz.show_faces_grid(ff.fisherfaces_[:16], (112, 92), suptitle="16 Fisherfaces đầu")
"""),
    md("## 5. Nhận xét\n\n_(k tối ưu, so sánh PCA vs LDA, hiện tượng bão hoà.)_"),
])

# ---------------------------------------------------------------- 04 Phân lớp
write("04_phan_lop.ipynb", [
    header("04", "Phân lớp: 4 luồng đặc trưng × 2 bộ phân lớp",
           "- Cài `LBPPCAStream` (`src/evaluation.py`) và `LinearSVM` (`src/classifiers.py`)\n"
           "- Lập bảng tổng hợp accuracy / F1 (mean ± std) cho 8 tổ hợp\n"
           "- Vẽ confusion matrix của tổ hợp tốt nhất, phân tích các ca nhầm",
           "- [ ] `LinearSVM` đối chiếu với `sklearn.svm.LinearSVC` (verify_sklearn.py)"),
    setup("04", "from src.evaluation import PCAStream, LBPStream, LDAStream, LBPPCAStream\n"
                "from src.classifiers import KNN, LinearSVM"),
    LOAD,
    md("## 1. Định nghĩa các tổ hợp\n\nDùng số chiều tốt nhất tìm được ở notebook 03 và lưới tốt nhất ở notebook 02."),
    code("""
K_PCA = 50          # TODO: thay bằng kết quả notebook 03
K_LDA = 39          # TODO
GRID = (7, 7)       # TODO: thay bằng kết quả notebook 02

streams = {
    "(i) LBP":        (lambda: LBPStream(grid=GRID), "chi2"),
    "(ii) PCA":       (lambda: PCAStream(n_components=K_PCA), "euclidean"),
    "(iii) LDA":      (lambda: LDAStream(n_components=K_LDA), "euclidean"),
    "(iv) LBP+PCA":   (lambda: LBPPCAStream(grid=GRID, n_components=K_PCA), "euclidean"),
}
"""),
    md("## 2. Bảng kết quả"),
    code("""
rows, results = [], {}
for s_name, (make_stream, metric) in streams.items():
    for c_name, make_clf in {"1-NN": lambda: KNN(k=1, metric=metric),
                             "SVM": lambda: LinearSVM()}.items():
        try:
            r = cross_validate(make_stream, make_clf, images, y, folds)
        except NotImplementedError as e:
            print(f"Bỏ qua {s_name} + {c_name}: {e}"); continue
        results[(s_name, c_name)] = r
        rows.append({"luong": s_name, "bo_phan_lop": c_name,
                     "acc": round(r["accuracy_mean"], 4), "acc_std": round(r["accuracy_std"], 4),
                     "f1": round(r["f1_macro_mean"], 4)})
table = save_table(pd.DataFrame(rows), "bang_ket_qua")
table
"""),
    md("## 3. Confusion matrix của tổ hợp tốt nhất"),
    code("""
best = max(results, key=lambda k: results[k]["accuracy_mean"])
print("Tốt nhất:", best)
viz.plot_confusion(results[best]["confusion_matrix"], title=f"{best[0]} + {best[1]}")
save_fig("confusion_tot_nhat"); plt.show()
"""),
    md("## 4. Phân tích ca nhầm\n\n_(Liệt kê các cặp người hay bị nhầm, hiển thị ảnh, giải thích nguyên nhân: kính, góc mặt, ánh sáng…)_"),
    code("""
# TODO: tìm các ô ngoài đường chéo lớn nhất trong confusion matrix và hiển thị ảnh của 2 người đó
"""),
    md("## 5. Nhận xét\n\n_(Luồng nào tốt nhất, SVM vs k-NN, chi phí tính toán.)_"),
])

# ---------------------------------------------------------------- 05 Phân cụm
write("05_phan_cum.ipynb", [
    header("05", "Phân cụm: K-Means và DBSCAN",
           "- Cài `DBSCAN.fit` trong `src/clustering.py` (theo docstring)\n"
           "- Chọn eps bằng đồ thị k-distance, khảo sát eps × min_samples (chọn bằng silhouette, KHÔNG dùng nhãn)\n"
           "- So sánh K-Means vs DBSCAN trên PCA và LBP; khảo sát ảnh hưởng số chiều PCA\n"
           "- Phân tích điểm nhiễu: ảnh nào bị coi là nhiễu và vì sao",
           "- [ ] `python scripts/verify_sklearn.py` in [PASS] cho 2 dòng DBSCAN (điểm lõi trùng khớp sklearn)"),
    setup("05", "from src.pca import PCA\nfrom src.lbp import lbp_features\n"
                "from src.clustering import KMeans, DBSCAN, k_distance"),
    LOAD,
    md("""
## 1. Lý thuyết tóm tắt

_(Viết lại bằng lời của nhóm, kèm hình minh hoạ lõi / biên / nhiễu.)_

- **Láng giềng eps:** $N_\\varepsilon(p) = \\{q : d(p,q) \\le \\varepsilon\\}$, tính cả $p$.
- **Điểm lõi:** $|N_\\varepsilon(p)| \\ge$ `min_samples`. **Điểm biên:** không lõi nhưng nằm trong $N_\\varepsilon$ của một điểm lõi. **Nhiễu:** còn lại (nhãn −1).
- Cụm = các điểm lõi nối mật độ với nhau + điểm biên của chúng. Không cần biết trước số cụm K, phát hiện được nhiễu, cụm có hình dạng bất kỳ.
- Khó khăn trên ORL: mỗi người chỉ có 10 ảnh trong không gian nhiều chiều, mật độ các người không đều → một eps chung khó vừa cho mọi người.
- Độ phức tạp: O(N²) với ma trận khoảng cách (N = 400 nên không vấn đề).
"""),
    md("## 2. Chuẩn bị đặc trưng\n\nPhân cụm là học không giám sát nên fit trên toàn bộ 400 ảnh (không cần folds). "
       "**Không dùng LDA** ở đây vì LDA học từ nhãn thật."),
    code("""
Xp = flatten_images(images)
X_pca = PCA(n_components=50).fit(Xp).transform(Xp)
X_lbp = lbp_features(images, grid=(7, 7), variant="uniform")
# (đặc trưng, khoảng cách cho DBSCAN). Thử nghiệm sơ bộ: cosine tốt hơn Euclid trên PCA.
features = {"PCA-50": (X_pca, "cosine"), "LBP-uniform": (X_lbp, "euclidean")}
"""),
    md("## 3. Chọn eps bằng đồ thị k-distance\n\n"
       "Với k = `min_samples`, vẽ khoảng cách tới láng giềng thứ k của mọi điểm (sắp tăng dần). "
       "eps hợp lý nằm ở **khuỷu tay**, nơi đường bắt đầu dốc lên."),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (name, (X, metric)) in zip(axes, features.items()):
    for k in [3, 4, 5]:
        ax.plot(k_distance(X, k, metric), label=f"k = {k}")
    ax.set_title(f"{name} ({metric})"); ax.set_xlabel("Điểm (sắp tăng dần)"); ax.set_ylabel("k-distance")
    ax.legend(); ax.grid(alpha=.3)
save_fig("k_distance"); plt.show()
"""),
    md("## 4. Khảo sát eps × min_samples\n\n"
       "Thử eps theo các phân vị của đường k-distance. **Chọn bộ tham số bằng silhouette** (không nhìn nhãn); "
       "RI / ARI / purity chỉ dùng để báo cáo. Lưu ý silhouette có thể cao giả tạo khi gần hết điểm là nhiễu, "
       "nên chỉ xét các cấu hình có tỉ lệ nhiễu ≤ 40%."),
    code("""
# TODO: cần DBSCAN.fit
rows = []
for name, (X, metric) in features.items():
    for ms in [3, 4, 5]:
        kd = k_distance(X, ms, metric)
        for q in range(20, 95, 5):
            eps = float(np.percentile(kd, q))
            labels = DBSCAN(eps=eps, min_samples=ms, metric=metric).fit(X).labels_
            rows.append({"dac_trung": name, "min_samples": ms, "phan_vi": q, "eps": round(eps, 4),
                         **metrics.clustering_scores(X, y, labels)})
grid = save_table(pd.DataFrame(rows).round(4), "dbscan_khao_sat")
grid.head()
"""),
    code("""
# Bộ tham số tốt nhất cho mỗi đặc trưng: silhouette lớn nhất trong các cấu hình nhiễu <= 40%
ok = grid[(grid.noise_ratio <= 0.40) & grid.silhouette.notna()]
best = ok.loc[ok.groupby("dac_trung").silhouette.idxmax()]
best
"""),
    code("""
# Ảnh hưởng của eps: số cụm, tỉ lệ nhiễu và ARI theo phân vị (min_samples = 4)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for name, g in grid[grid.min_samples == 4].groupby("dac_trung"):
    for ax, col in zip(axes, ["n_clusters", "noise_ratio", "adjusted_rand_index"]):
        ax.plot(g.eps.rank(pct=True) * 100, g[col], marker="o", label=name); ax.set_title(col)
for ax in axes: ax.set_xlabel("eps (phân vị k-distance)"); ax.grid(alpha=.3)
axes[0].legend(); save_fig("dbscan_theo_eps"); plt.show()
"""),
    md("## 5. So sánh K-Means vs DBSCAN"),
    code("""
rows, best_labels = [], {}
for name, (X, metric) in features.items():
    km = KMeans(n_clusters=40, n_init=10, seed=SEED).fit(X).labels_
    rows.append({"dac_trung": name, "thuat_toan": "K-Means (K=40)", **metrics.clustering_scores(X, y, km)})
    b = best[best.dac_trung == name].iloc[0]
    db = DBSCAN(eps=b.eps, min_samples=int(b.min_samples), metric=metric).fit(X).labels_
    best_labels[name] = db
    rows.append({"dac_trung": name, "thuat_toan": f"DBSCAN (eps={b.eps:.3g}, ms={int(b.min_samples)})",
                 **metrics.clustering_scores(X, y, db)})
save_table(pd.DataFrame(rows).round(4), "so_sanh_kmeans_dbscan")
"""),
    md("## 6. Ảnh hưởng số chiều PCA đến phân cụm (yêu cầu bắt buộc của đề)"),
    code("""
# TODO: với mỗi k, giữ min_samples = 4, chọn eps bằng cách tốt nhất ở mục 4 (silhouette), ghi ARI / purity.
rows = []
for k in [10, 20, 30, 50, 75, 100]:
    Xk = X_pca[:, :k]      # PCA đã sắp theo phương sai giảm dần nên cắt k cột đầu là đủ
    km = KMeans(n_clusters=40, n_init=5, seed=SEED).fit(Xk).labels_
    rows.append({"k": k, "thuat_toan": "K-Means", **metrics.clustering_scores(Xk, y, km)})
    # TODO: thêm DBSCAN cho từng k
# LƯU Ý: X_pca ở trên chỉ có 50 chiều; cần PCA(n_components=100) để chạy tới k = 100.
"""),
    md("## 7. Trực quan cụm và điểm nhiễu"),
    code("""
Z2 = X_pca[:, :2]
labels = best_labels["PCA-50"]
viz.plot_clusters_2d(Z2, labels, y, method="DBSCAN"); save_fig("cum_2d"); plt.show()
viz.show_cluster_members(images_raw, labels, y, clusters=[-1, 0, 1, 2]); save_fig("thanh_vien_cum"); plt.show()
"""),
    md("## 8. Nhận xét\n\n_(Ưu/nhược DBSCAN so với K-Means trên ORL; vì sao có nhiều nhiễu; ảnh bị coi là nhiễu có gì đặc biệt "
       "(góc nghiêng, kính, biểu cảm); số cụm DBSCAN tìm được so với 40 người thật; ảnh hưởng của eps và min_samples.)_"),
])

# ---------------------------------------------------------------- 06 Nâng cao
write("06_nang_cao_che_khuat.ipynb", [
    header("06", "Nâng cao: độ bền với che khuất (4.4)",
           "- Tạo `src/occlusion.py`: hàm che khuất (khối đen ngẫu nhiên, che mắt, che miệng)\n"
           "- Train trên ảnh sạch, test trên ảnh bị che với tỉ lệ che 0–50%\n"
           "- So sánh độ suy giảm của LBP, PCA, LDA",
           "- [ ] Dùng seed cố định cho vị trí khối che để kết quả lặp lại được"),
    setup("06", "from src.evaluation import PCAStream, LBPStream, LDAStream\nfrom src.classifiers import KNN\n"
                "# from src.occlusion import occlude_block   # TODO: tạo module này"),
    LOAD,
    md("## 1. Hàm che khuất\n\nGợi ý chữ ký cho `src/occlusion.py`:\n\n"
       "```python\ndef occlude_block(img, ratio, rng):\n"
       "    \"\"\"Đặt một khối vuông màu đen chiếm `ratio` diện tích ảnh tại vị trí ngẫu nhiên.\"\"\"\n```"),
    code("""
# TODO: minh hoạ ảnh bị che ở các tỉ lệ 0.1, 0.2, 0.3, 0.4, 0.5
"""),
    md("## 2. Thí nghiệm: accuracy theo tỉ lệ che"),
    code("""
# TODO: với mỗi fold: fit luồng trên ảnh train SẠCH, che ảnh test, đo accuracy.
# Lưu ý: cross_validate hiện fit/test trên cùng loại ảnh, nên ở đây cần tự viết vòng lặp fold.
ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
rows = []
# for name, make_stream, metric in [...]:
#     for r in ratios:
#         accs = []
#         for train_idx, test_idx in folds:
#             ...
#         rows.append({"luong": name, "ti_le_che": r, "acc": np.mean(accs), "acc_std": np.std(accs)})
# df = save_table(pd.DataFrame(rows), "che_khuat")
"""),
    code("""
# TODO: vẽ accuracy theo tỉ lệ che, mỗi luồng một đường
# for name, g in df.groupby("luong"): plt.errorbar(g["ti_le_che"], g["acc"], yerr=g["acc_std"], marker="o", label=name)
# plt.legend(); save_fig("che_khuat"); plt.show()
"""),
    md("## 3. Nhận xét\n\n_(Vì sao LBP theo lưới bền hơn với che khuất cục bộ so với PCA/LDA toàn cục.)_"),
])

# ---------------------------------------------------------------- 07 Nâng cao: không gian đặc trưng
write("07_nang_cao_khong_gian.ipynb", [
    header("07", "Nâng cao: trực quan hoá không gian đặc trưng (4.2)",
           "- Cài `KernelPCA` trong `src/kernel_pca.py` theo docstring (khoảng 40 dòng)\n"
           "- Chiếu 3 loại đặc trưng (pixel → PCA, LBP → PCA, LDA) xuống 2 chiều bằng PCA, kernel PCA, t-SNE, UMAP\n"
           "- Vẽ hình lưới (hàng = đặc trưng, cột = phương pháp) và bảng số liệu (1-NN trong 2D, trustworthiness)\n"
           "- Viết nhận xét kèm 3 lưu ý khi đọc t-SNE / UMAP",
           "- [ ] `python scripts/verify_sklearn.py` in [PASS] cho 2 dòng Kernel PCA\n"
           "- [ ] Cố định `SEED`; ghi rõ perplexity / n_neighbors đã dùng"),
    setup("07", "from src.pca import PCA\nfrom src.lda import Fisherfaces\nfrom src.lbp import lbp_features\n"
                "from src.classifiers import euclidean_distances\n"
                "from src.kernel_pca import KernelPCA, median_gamma\n"
                "from sklearn.manifold import TSNE, trustworthiness   # t-SNE: dùng thư viện (PDF mục 4.2)\n"
                "try:\n    import umap                                    # pip install umap-learn\nexcept ImportError:\n"
                "    umap = None\n    print(\"Chưa có umap-learn: bỏ qua cột UMAP (pip install umap-learn)\")"),
    LOAD,
    md("""
## 1. Lý thuyết tóm tắt

_(Viết lại bằng lời của nhóm.)_

- **Kernel PCA**: PCA trong không gian phi tuyến của kernel RBF $K_{ij} = \\exp(-\\gamma\\|x_i - x_j\\|^2)$; canh giữa $K$ rồi lấy vector riêng, toạ độ $z_{ik} = \\sqrt{\\lambda_k}\\, v_{ik}$. Chọn $\\gamma$ theo trung vị bình phương khoảng cách, thử thêm ×10 và ÷10.
- **t-SNE**: giữ xác suất "là láng giềng" giữa các điểm; `perplexity` ≈ số láng giềng hiệu dụng (với 10 ảnh/người nên dùng 5–15).
- **UMAP**: dựng đồ thị k láng giềng rồi tìm bố cục 2D giữ cấu trúc đồ thị; `n_neighbors` tương tự perplexity.

**Ba lưu ý khi đọc t-SNE / UMAP (phải ghi trong báo cáo):** khoảng cách giữa các cụm và kích thước cụm không có ý nghĩa tuyệt đối; kết quả đổi theo seed và tham số; chỉ để nhìn, không dùng làm đặc trưng phân lớp.
"""),
    md("""
## 2. Chuẩn bị đặc trưng

Mọi không gian (PCA, LDA, kernel PCA) được **học trên 28 người** và **vẽ 12 người còn lại** (đủ 10 ảnh mỗi người).
Như vậy LDA không thấy nhãn của các điểm được vẽ (đúng yêu cầu "học trên huấn luyện, vẽ trên kiểm thử" của PDF),
và hình cho thấy không gian có tổng quát sang người mới hay không.
"""),
    code("""
N_SHOW = 12
show = y < N_SHOW                     # 12 người đem vẽ
fit = ~show                           # 28 người còn lại để học không gian
y_show = y[show]

X_pix = flatten_images(images)
X_lbp = lbp_features(images, grid=(7, 7), variant="uniform")

pca_pix = PCA(n_components=50).fit(X_pix[fit])
pca_lbp = PCA(n_components=50).fit(X_lbp[fit])
ff = Fisherfaces(n_pca=150, n_components=27).fit(X_pix[fit], y[fit])     # tối đa C − 1 = 27 với 28 người

features = {
    "Pixel → PCA 50": pca_pix.transform(X_pix[show]),
    "LBP → PCA 50": pca_lbp.transform(X_lbp[show]),
    "LDA (Fisherfaces, 27)": ff.transform(X_pix[show]),
}
{k: v.shape for k, v in features.items()}
"""),
    code("""
def scatter(ax, Z, labels, title):
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=18, color=plt.cm.tab20(int(c) % 20), label=f"N{c + 1}")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])

def nn_accuracy_2d(Z, labels):
    \"\"\"1-NN bỏ-một-ra trong 2D: điểm gần nhất (không tính chính nó) có cùng người không.\"\"\"
    D = euclidean_distances(Z, Z); np.fill_diagonal(D, np.inf)
    return float(np.mean(labels[D.argmin(axis=1)] == labels))

embeddings = {}                        # (đặc trưng, phương pháp) -> toạ độ 2D
for name, F in features.items():
    embeddings[(name, "PCA 2D")] = F[:, :2] - F[:, :2].mean(axis=0)     # mốc tuyến tính để so sánh
"""),
    md("## 3. Kernel PCA: ảnh hưởng của γ"),
    code("""
# TODO: cần KernelPCA trong src/kernel_pca.py
F = features["Pixel → PCA 50"]
g = median_gamma(F)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
try:
    for ax, mult in zip(axes, [0.1, 1, 10]):
        Z = KernelPCA(n_components=2, gamma=g * mult).fit_transform(F)
        scatter(ax, Z, y_show, f"γ = {mult} × trung vị = {g * mult:.2g}\\n1-NN 2D = {nn_accuracy_2d(Z, y_show):.2f}")
    save_fig("kernel_pca_gamma"); plt.show()
    for name, F in features.items():
        embeddings[(name, "Kernel PCA")] = KernelPCA(n_components=2, gamma=median_gamma(F)).fit_transform(F)
except NotImplementedError as e:
    plt.close(fig); print("Bỏ qua kernel PCA:", e)
"""),
    md("## 4. t-SNE: ảnh hưởng của perplexity"),
    code("""
F = features["Pixel → PCA 50"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, p in zip(axes, [5, 10, 15]):
    Z = TSNE(n_components=2, perplexity=p, init="pca", random_state=SEED).fit_transform(F)
    scatter(ax, Z, y_show, f"perplexity = {p}\\n1-NN 2D = {nn_accuracy_2d(Z, y_show):.2f}")
save_fig("tsne_perplexity"); plt.show()
for name, F in features.items():
    embeddings[(name, "t-SNE")] = TSNE(n_components=2, perplexity=10, init="pca", random_state=SEED).fit_transform(F)
"""),
    md("## 5. UMAP (cần `pip install umap-learn`)"),
    code("""
if umap is not None:
    for name, F in features.items():
        embeddings[(name, "UMAP")] = umap.UMAP(n_neighbors=10, min_dist=0.1, random_state=SEED).fit_transform(F)
    # TODO (tuỳ chọn): thử n_neighbors = 5, 10, 15 như t-SNE ở trên
else:
    print("Không có umap-learn: bỏ qua UMAP")
"""),
    md("## 6. Hình lưới: hàng = đặc trưng, cột = phương pháp"),
    code("""
methods = [m for m in ["PCA 2D", "Kernel PCA", "t-SNE", "UMAP"] if any(k[1] == m for k in embeddings)]
fig, axes = plt.subplots(len(features), len(methods), figsize=(3.6 * len(methods), 3.4 * len(features)), squeeze=False)
for i, name in enumerate(features):
    for j, m in enumerate(methods):
        Z = embeddings[(name, m)]
        scatter(axes[i, j], Z, y_show, f"{m}: 1-NN 2D = {nn_accuracy_2d(Z, y_show):.2f}")
        if j == 0:
            axes[i, j].set_ylabel(name, fontsize=10)
axes[0, -1].legend(fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.tight_layout(); save_fig("luoi_khong_gian"); plt.show()
"""),
    md("## 7. Bảng số liệu\n\n**1-NN trong 2D**: điểm gần nhất có cùng người không (cao = các người tách nhau). "
       "**Trustworthiness** (k = 5): láng giềng trong 2D có đúng là láng giềng trong không gian gốc không (1 = giữ hoàn toàn)."),
    code("""
rows = []
for (name, m), Z in embeddings.items():
    rows.append({"dac_trung": name, "phuong_phap": m, "nn1_2d": round(nn_accuracy_2d(Z, y_show), 3),
                 "trustworthiness": round(float(trustworthiness(features[name], Z, n_neighbors=5)), 3)})
save_table(pd.DataFrame(rows), "khong_gian_2d")
"""),
    md("## 8. Nhận xét\n\n_(Đặc trưng nào tách người tốt nhất trong 2D; phương pháp chiếu nào giữ cấu trúc tốt nhất; "
       "γ và perplexity ảnh hưởng ra sao; nhắc lại 3 lưu ý ở mục 1; nối với kết quả phân lớp ở notebook 04.)_"),
])

