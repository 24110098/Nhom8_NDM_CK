"""Đối chiếu mã tự cài với thư viện (scikit-learn, scikit-image, OpenCV, facenet-pytorch).

Chạy từ thư mục gốc dự án:
    python scripts/verify_sklearn.py

Đây là NƠI DUY NHẤT trong dự án dùng thư viện cho phần tính toán lõi, và chỉ để so sánh.
Mỗi dòng in ra có dạng [PASS]/[FAIL] kèm con số cụ thể để đưa vào báo cáo.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics                                      # noqa: E402
from src.classifiers import KNN, LinearSVM                   # noqa: E402
from src.clustering import DBSCAN, KMeans, k_distance        # noqa: E402
from src.data import load_orl                                # noqa: E402
from src.evaluation import stratified_kfold                  # noqa: E402
from src.kernel_pca import KernelPCA, median_gamma, rbf_kernel  # noqa: E402
from src.lbp import NEIGHBOR_OFFSETS, lbp_basic, uniform_table  # noqa: E402
from src.lda import LDA                                      # noqa: E402
from src.pca import PCA                                      # noqa: E402
from src.preprocess import equalize_hist, flatten_images, preprocess_dataset  # noqa: E402

results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------------------------------------------------------------------------
# Đối chiếu luồng (i) LBP theo lưới và luồng (v) FaceNet (nâng cao 4.1)
# ---------------------------------------------------------------------------
def verify_lbp_features(images, y, folds):
    """Luồng (i): histogram LBP theo lưới ô, LBPStream, khoảng cách chi² và 1-NN chi²."""
    from sklearn.metrics.pairwise import additive_chi2_kernel
    from sklearn.neighbors import KNeighborsClassifier

    from src.classifiers import chi2_distances
    from src.evaluation import LBPStream
    from src.lbp import lbp_features, lbp_uniform

    # Tính lại bằng np.histogram, biên ô lấy theo đúng quy tắc trong docstring
    # (chia đều, ô cuối nhận phần dư), rồi so với lbp_features.
    def tham_chieu(img, grid=(7, 7), n_bins=59):
        codes = lbp_uniform(img)
        h, w = codes.shape
        out = []
        for i in range(grid[0]):
            for j in range(grid[1]):
                cell = codes[i * h // grid[0]:(i + 1) * h // grid[0], j * w // grid[1]:(j + 1) * w // grid[1]]
                hist, _ = np.histogram(cell, bins=np.arange(n_bins + 1))
                out.append(hist / hist.sum())
        return np.concatenate(out)

    F = lbp_features(images)
    F_ref = np.stack([tham_chieu(im) for im in images[:50]])
    err = float(np.abs(F[:50] - F_ref).max())
    tong_o = F.reshape(len(F), 49, 59).sum(axis=2)
    check("LBP theo lưới 7x7: histogram từng ô vs np.histogram", err < 1e-12 and F.shape[1] == 2891
          and np.allclose(tong_o, 1.0),
          f"{F.shape[1]} chiều, sai lệch lớn nhất {err:.1e} (50 ảnh), tổng mỗi ô = 1")

    tr0 = folds[0][0]
    a = LBPStream().fit(images[tr0], y[tr0]).transform(images)
    b = LBPStream().fit(images, y).transform(images)
    check("LBPStream: không học gì từ dữ liệu (TH1 = TH2)", np.array_equal(a, b) and np.array_equal(a, F),
          "fit trên train của fold 0 hay trên cả tập cho cùng đặc trưng, trùng lbp_features")

    D = chi2_distances(F[:100], F[100:300])
    D_sk = -additive_chi2_kernel(F[:100], F[100:300])
    err = float(np.abs(D - D_sk).max())
    check("Khoảng cách chi² vs sklearn additive_chi2_kernel", err < 1e-6, f"sai lệch lớn nhất {err:.1e}")

    same, accs_m, accs_s = [], [], []
    for tr, te in folds:
        pm = KNN(k=1, metric="chi2").fit(F[tr], y[tr]).predict(F[te])
        ps = KNeighborsClassifier(1, metric="precomputed").fit(
            -additive_chi2_kernel(F[tr], F[tr]), y[tr]).predict(-additive_chi2_kernel(F[te], F[tr]))
        same.append(np.mean(pm == ps))
        accs_m.append(metrics.accuracy(y[te], pm))
        accs_s.append(metrics.accuracy(y[te], ps))
    check("LBP + 1-NN chi² (5 fold) vs sklearn", min(same) == 1.0,
          f"dự đoán trùng {np.mean(same) * 100:.1f}%; acc nhóm = {np.mean(accs_m):.4f}, sklearn = {np.mean(accs_s):.4f}")


def verify_facenet(images_raw, y, folds):
    """Luồng (v): FaceNet pretrained. Kiểm tra phần nhóm tự viết quanh mạng (chuẩn bị ảnh, chuẩn hoá,
    chạy theo lô, bộ đệm, khoảng cách cosine), không kiểm tra bản thân mạng đã huấn luyện sẵn."""
    try:
        import torch
        import facenet_pytorch  # noqa: F401
        from facenet_pytorch.models.mtcnn import fixed_image_standardization
    except ImportError:
        print("[BỎ QUA] FaceNet: chưa cài torch / facenet-pytorch (xem README, mục Cài đặt)")
        return
    import cv2
    from sklearn.metrics.pairwise import cosine_distances as sk_cosine
    from sklearn.neighbors import KNeighborsClassifier

    from src.classifiers import cosine_distances
    from src.evaluation import EmbeddingStream
    from src.facenet import FaceNet

    fn = FaceNet().fit()

    # 1. Đệm vuông + resize 160x160 vs OpenCV.
    mine = fn.prepare(images_raw[:50]).astype(int)
    ref = np.stack([cv2.resize(cv2.copyMakeBorder(im, 0, 0, 10, 10, cv2.BORDER_REPLICATE), (160, 160),
                               interpolation=cv2.INTER_LINEAR) for im in images_raw[:50]]).astype(int)
    diff = np.abs(mine - ref)
    check("FaceNet: đệm vuông + resize 160x160 vs OpenCV", mine.shape == (50, 160, 160) and diff.max() <= 2,
          f"chênh lệch lớn nhất {diff.max()} mức xám, trung bình {diff.mean():.3f} (Pillow và OpenCV làm tròn khác nhau)")

    # 2. Chuẩn hoá đầu vào đúng hàm của thư viện.
    x = torch.from_numpy(fn.prepare(images_raw[:4])).float()[:, None].repeat(1, 3, 1, 1)
    check("FaceNet: chuẩn hoá (x - 127.5) / 128 vs fixed_image_standardization",
          torch.equal((x - 127.5) / 128.0, fixed_image_standardization(x)), "trùng khớp")

    # 3. Embedding theo lô của FaceNet.transform vs gọi thẳng mạng từng ảnh một.
    E = FaceNet(use_cache=False).fit().transform(images_raw)
    from src.facenet import _load_net               # cùng cách nạp trọng số (có kiểm SHA-256 khi torch mới)
    net = _load_net()
    with torch.no_grad():
        E_ref = np.concatenate([net(fixed_image_standardization(
            torch.from_numpy(fn.prepare(im[None])).float()[:, None].repeat(1, 3, 1, 1))).numpy()
            for im in images_raw[:20]])
    err = float(np.abs(E[:20] - E_ref).max())
    check("FaceNet: embedding theo lô vs gọi thẳng InceptionResnetV1", err < 1e-4,
          f"sai lệch lớn nhất {err:.1e} (20 ảnh)")
    norms = np.linalg.norm(E, axis=1)
    check("FaceNet: embedding 512 chiều, chuẩn L2 = 1", E.shape == (400, 512) and np.allclose(norms, 1, atol=1e-5),
          f"chuẩn nằm trong [{norms.min():.6f}, {norms.max():.6f}]")

    # 4. Không học gì từ ORL; bộ đệm không làm đổi kết quả.
    tr0 = folds[0][0]
    a = EmbeddingStream().fit(images_raw[tr0], y[tr0]).transform(images_raw)
    b = EmbeddingStream().fit(images_raw, y).transform(images_raw)
    check("EmbeddingStream: không học gì từ ORL (TH1 = TH2), bộ đệm đúng", np.array_equal(a, b) and np.allclose(a, E, atol=1e-6),
          "fit trên train của fold 0 hay trên cả tập cho cùng embedding, trùng bản không dùng bộ đệm")

    # 5. Khoảng cách cosine và 1-NN cosine vs sklearn.
    err = float(np.abs(cosine_distances(E[:100], E[100:]) - sk_cosine(E[:100], E[100:])).max())
    check("Khoảng cách cosine vs sklearn cosine_distances", err < 1e-6, f"sai lệch lớn nhất {err:.1e}")
    same, accs = [], []
    for tr, te in folds:
        pm = KNN(k=1, metric="cosine").fit(E[tr], y[tr]).predict(E[te])
        ps = KNeighborsClassifier(1, metric="cosine", algorithm="brute").fit(E[tr], y[tr]).predict(E[te])
        same.append(np.mean(pm == ps))
        accs.append(metrics.accuracy(y[te], pm))
    check("FaceNet + 1-NN cosine (5 fold) vs sklearn", min(same) == 1.0,
          f"dự đoán trùng {np.mean(same) * 100:.1f}%; acc = {np.mean(accs):.4f}")


def verify_model_selection(images, y, folds):
    """Chọn siêu tham số bằng validation vs GridSearchCV, và vs bảng notebook 04 đã lưu."""
    from sklearn.decomposition import PCA as SkPCA
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline

    from src.evaluation import PCAStream
    from src.model_selection import choose_params, cross_validate_chosen, inner_folds, load_params

    ok = True
    for tr, te in folds:
        for a, b in inner_folds(y, tr):
            ok &= not (set(a) & set(b)) and not (set(te) & (set(a) | set(b))) and set(a) | set(b) == set(tr)
            ok &= set(np.bincount(y[a])) == {6} and set(np.bincount(y[b])) == {2}
    check("Validation: train / validation / test không giao nhau", ok, "mỗi người 6 / 2 / 2 ảnh, mọi fold ngoài và fold trong")

    ks = [5, 10, 20, 50]
    tr, te = folds[0]
    mine = choose_params(PCAStream, {"n_components": ks}, KNN, {"k": [1]}, images, y, tr)
    test, best = cross_validate_chosen(PCAStream, KNN, [mine], images, y, [(tr, te)])["accuracy_mean"], mine["stream"]["n_components"]
    vi_tri = {g: i for i, g in enumerate(tr)}                     # GridSearchCV cần chỉ số trong tập train
    cv = [([vi_tri[g] for g in a], [vi_tri[g] for g in b]) for a, b in inner_folds(y, tr)]
    X = flatten_images(images)
    gs = GridSearchCV(make_pipeline(SkPCA(svd_solver="full"), KNeighborsClassifier(1)),
                      {"pca__n_components": ks}, cv=cv).fit(X[tr], y[tr])
    sk_val, sk_test = gs.cv_results_["mean_test_score"], gs.score(X[te], y[te])
    check("Validation: chọn số chiều PCA vs GridSearchCV",
          np.allclose(mine["val_scores"][:, 0], sk_val) and best == gs.best_params_["pca__n_components"] and np.isclose(test, sk_test),
          f"accuracy validation trùng ở cả {len(ks)} giá trị; cùng chọn {best} chiều; test {test:.4f} vs {sk_test:.4f}")

    path = ROOT / "outputs" / "tables" / "04_sieu_tham_so.csv"
    if not path.exists():
        print("[BỎ QUA] chưa có 04_sieu_tham_so.csv: chạy notebook 04 trước")
        return
    saved = load_params(path)["(ii) PCA", "k-NN"][0]
    again = choose_params(PCAStream, {"n_components": [20, 30, 50, 75, 100, 150]}, KNN, {"k": [1, 3, 5], "metric": ["euclidean"]}, images, y, tr)
    check("04_sieu_tham_so.csv vs chọn lại (PCA + k-NN, fold 0)",
          all(saved[k] == again[k] for k in ("stream", "clf")) and abs(saved["val_accuracy"] - again["val_accuracy"]) < 1e-6,
          f"cùng chọn {saved['stream']['n_components']} chiều, k = {saved['clf']['k']}, accuracy validation {saved['val_accuracy']:.4f}")


def verify_learning_rate(images, y, folds):
    """Chọn learning rate của SVM bằng validation, tính lại độc lập với PCA của scikit-learn và vòng lặp tường minh."""
    from sklearn.decomposition import PCA as SkPCA

    from src.evaluation import PCAStream, cross_validate
    from src.model_selection import choose_params, cross_validate_chosen, inner_folds

    lrs, tr = [0.1, 0.3, 0.003], folds[0][0]
    mine = choose_params(PCAStream, {"n_components": [50]}, LinearSVM, {"lr": lrs}, images, y, tr)
    X, acc = flatten_images(images), {lr: [] for lr in lrs}
    for a, b in inner_folds(y, tr):
        pca = SkPCA(50, svd_solver="full").fit(X[a])
        A, B = pca.transform(X[a]), pca.transform(X[b])
        for lr in lrs:
            acc[lr].append(np.mean(LinearSVM(lr=lr).fit(A, y[a]).predict(B) == y[b]))
    ref = np.array([np.mean(acc[lr]) for lr in lrs])
    check("Learning rate: accuracy validation vs tính lại độc lập",
          np.allclose(ref, mine["val_scores"][0], atol=1e-12) and mine["clf"]["lr"] == lrs[int(ref.argmax())],
          ", ".join(f"lr {lr:g}: {v:.4f}" for lr, v in zip(lrs, ref)) + f"; chọn {mine['clf']['lr']:g}")

    a = cross_validate_chosen(PCAStream, LinearSVM, [{"stream": {"n_components": 50}, "clf": {"lr": 0.1}}] * 5, images, y, folds)
    b = cross_validate(lambda: PCAStream(50), LinearSVM, images, y, folds)
    check("cross_validate_chosen (cùng tham số mọi fold) vs cross_validate",
          all(np.isclose(a[k], b[k]) for k in ("accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std"))
          and np.array_equal(a["confusion_matrix"], b["confusion_matrix"]),
          f"accuracy {a['accuracy_mean']:.4f} vs {b['accuracy_mean']:.4f}, confusion matrix trùng khớp")


def main():
    images_raw, y, _ = load_orl(ROOT / "data" / "orl")
    images = preprocess_dataset(images_raw)
    X = flatten_images(images)
    folds = stratified_kfold(y, n_splits=5, seed=0)
    train_idx, test_idx = folds[0]

    # ---------------- 1. Cân bằng histogram vs OpenCV ----------------
    import cv2
    max_diff = max(
        int(np.abs(equalize_hist(im).astype(int) - cv2.equalizeHist(im).astype(int)).max())
        for im in images_raw[:50]
    )
    check("Cân bằng histogram vs cv2.equalizeHist", max_diff <= 1,
          f"chênh lệch lớn nhất = {max_diff} mức xám (50 ảnh)")

    # ---------------- 2. LBP cơ bản ----------------
    # 2a. So với bản cài ngây thơ dùng vòng lặp qua từng pixel.
    img = images[0]
    H, W = img.shape
    naive = np.zeros((H - 2, W - 2), dtype=np.uint8)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            code = 0
            for p, (dy, dx) in enumerate(NEIGHBOR_OFFSETS):
                if img[r + dy, c + dx] >= img[r, c]:
                    code |= 1 << p
            naive[r - 1, c - 1] = code
    check("LBP cơ bản (vector hoá) vs vòng lặp từng pixel",
          np.array_equal(naive, lbp_basic(img)), "trùng khớp từng pixel")

    # 2b. So với scikit-image. skimage lấy 8 điểm trên đường tròn R = 1 và NỘI SUY ở
    #     4 điểm chéo, nên chỉ 4 láng giềng ngang/dọc là so sánh trực tiếp được.
    #     Điểm p của skimage nằm ở (dy, dx) = (-sin(2*pi*p/8), cos(2*pi*p/8)):
    #       p=0 -> phải, p=2 -> trên, p=4 -> trái, p=6 -> dưới.
    from skimage.feature import local_binary_pattern
    sk = local_binary_pattern(img, 8, 1, method="default").astype(np.uint8)[1:-1, 1:-1]
    mine = lbp_basic(img)
    sk_bit_of = {(0, 1): 0, (-1, 0): 2, (0, -1): 4, (1, 0): 6}
    agree = []
    for p, off in enumerate(NEIGHBOR_OFFSETS):
        if off in sk_bit_of:
            agree.append(np.mean(((mine >> p) & 1) == ((sk >> sk_bit_of[off]) & 1)))
    check("LBP cơ bản vs skimage (4 láng giềng ngang/dọc)", min(agree) == 1.0,
          f"tỉ lệ bit trùng khớp = {min(agree):.4f}")

    # 2c. Bảng uniform: đúng 58 mẫu uniform, 198 mẫu còn lại vào bin 58.
    table = uniform_table()
    n_uniform = len(np.unique(table[table < 58]))
    check("Bảng LBP uniform", n_uniform == 58 and int(np.sum(table == 58)) == 198,
          f"{n_uniform} mẫu uniform, {int(np.sum(table == 58))} mẫu không uniform")

    # ---------------- 3. PCA vs scikit-learn ----------------
    from sklearn.decomposition import PCA as SkPCA
    k = 50
    mine_pca = PCA(k).fit(X[train_idx])
    sk_pca = SkPCA(n_components=k, svd_solver="full").fit(X[train_idx])
    ev_err = np.max(np.abs(mine_pca.explained_variance_ - sk_pca.explained_variance_)
                    / sk_pca.explained_variance_)
    check("PCA: explained_variance_", ev_err < 1e-8, f"sai số tương đối lớn nhất = {ev_err:.2e}")
    # Vector riêng chỉ xác định đến dấu -> so |cos| giữa từng cặp thành phần.
    cos = np.abs(np.sum(mine_pca.components_ * sk_pca.components_, axis=1))
    check("PCA: components_ (đến dấu)", cos.min() > 1 - 1e-8, f"|cos| nhỏ nhất = {cos.min():.10f}")
    Zm, Zs = mine_pca.transform(X[test_idx]), sk_pca.transform(X[test_idx])
    proj_err = np.max(np.abs(np.abs(Zm) - np.abs(Zs)))
    check("PCA: transform trên tập test (đến dấu)", proj_err < 1e-8, f"sai số lớn nhất = {proj_err:.2e}")
    rec_m = np.mean((mine_pca.inverse_transform(Zm) - X[test_idx]) ** 2)
    rec_s = np.mean((sk_pca.inverse_transform(Zs) - X[test_idx]) ** 2)
    check("PCA: sai số tái tạo", abs(rec_m - rec_s) < 1e-10, f"nhóm = {rec_m:.6f}, sklearn = {rec_s:.6f}")

    # ---------------- 4. LDA vs scikit-learn ----------------
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA
    from sklearn.neighbors import KNeighborsClassifier
    pca100 = PCA(100).fit(X[train_idx])
    Ztr, Zte = pca100.transform(X[train_idx]), pca100.transform(X[test_idx])
    mine_lda = LDA(reg=1e-10).fit(Ztr, y[train_idx])
    sk_lda = SkLDA(solver="eigen").fit(Ztr, y[train_idx])
    ratio_err = np.max(np.abs(mine_lda.explained_variance_ratio_ - sk_lda.explained_variance_ratio_))
    check("LDA: tỉ lệ trị riêng (explained_variance_ratio_)", ratio_err < 1e-6,
          f"sai số lớn nhất = {ratio_err:.2e}")
    acc_m = metrics.accuracy(y[test_idx], KNN(1).fit(mine_lda.transform(Ztr), y[train_idx])
                             .predict(mine_lda.transform(Zte)))
    acc_s = metrics.accuracy(y[test_idx], KNeighborsClassifier(1).fit(sk_lda.transform(Ztr), y[train_idx])
                             .predict(sk_lda.transform(Zte)))
    check("LDA: accuracy 1-NN sau khi chiếu", abs(acc_m - acc_s) <= 0.025,
          f"nhóm = {acc_m:.4f}, sklearn = {acc_s:.4f}")

    # ---------------- 5. k-NN vs scikit-learn ----------------
    Ptr, Pte = mine_pca.transform(X[train_idx]), mine_pca.transform(X[test_idx])
    for kk in (1, 3, 5):
        pm = KNN(kk).fit(Ptr, y[train_idx]).predict(Pte)
        ps = KNeighborsClassifier(kk).fit(Ptr, y[train_idx]).predict(Pte)
        same = np.mean(pm == ps)
        # k > 1 có thể khác nhau ở vài mẫu hoà phiếu (quy tắc phá hoà khác nhau).
        check(f"k-NN (k={kk}): dự đoán", same == 1.0 if kk == 1 else same >= 0.9,
              f"trùng {same * 100:.1f}% số mẫu test; acc nhóm = {metrics.accuracy(y[test_idx], pm):.4f}, "
              f"sklearn = {metrics.accuracy(y[test_idx], ps):.4f}")

    # ---------------- 6. Độ đo phân lớp vs scikit-learn ----------------
    from sklearn import metrics as skm
    yp = KNN(3).fit(Ptr, y[train_idx]).predict(Pte)
    yt = y[test_idx]
    check("accuracy", np.isclose(metrics.accuracy(yt, yp), skm.accuracy_score(yt, yp)),
          f"{metrics.accuracy(yt, yp):.6f}")
    p, r, f = metrics.precision_recall_f1(yt, yp, 40)
    ok = (np.isclose(p, skm.precision_score(yt, yp, average="macro", zero_division=0))
          and np.isclose(r, skm.recall_score(yt, yp, average="macro", zero_division=0))
          and np.isclose(f, skm.f1_score(yt, yp, average="macro", zero_division=0)))
    check("precision / recall / F1 macro", ok, f"P = {p:.6f}, R = {r:.6f}, F1 = {f:.6f}")
    check("confusion matrix", np.array_equal(metrics.confusion_matrix(yt, yp, 40),
                                             skm.confusion_matrix(yt, yp, labels=np.arange(40))),
          "trùng khớp")

    # ---------------- 7. K-Means và độ đo phân cụm vs scikit-learn ----------------
    from sklearn.cluster import KMeans as SkKMeans
    Z = PCA(50).fit_transform(X)
    km = KMeans(40, n_init=10, seed=0).fit(Z)
    sk_km = SkKMeans(40, n_init=10, random_state=0).fit(Z)
    rel = abs(km.inertia_ - sk_km.inertia_) / sk_km.inertia_
    # Khởi tạo ngẫu nhiên khác nhau nên J không trùng từng số; chỉ cần cùng mức.
    check("K-Means: inertia (J)", rel < 0.05,
          f"nhóm = {km.inertia_:.2f}, sklearn = {sk_km.inertia_:.2f}, lệch {rel * 100:.2f}%")
    lab = km.labels_
    check("silhouette", np.isclose(metrics.silhouette_score(Z, lab), skm.silhouette_score(Z, lab)),
          f"{metrics.silhouette_score(Z, lab):.6f}")
    check("Rand Index", np.isclose(metrics.rand_index(y, lab), skm.rand_score(y, lab)),
          f"{metrics.rand_index(y, lab):.6f}")
    check("Adjusted Rand Index", np.isclose(metrics.adjusted_rand_index(y, lab),
                                            skm.adjusted_rand_score(y, lab)),
          f"{metrics.adjusted_rand_index(y, lab):.6f}")
    from sklearn.metrics.cluster import contingency_matrix
    sk_purity = contingency_matrix(y, lab).max(axis=0).sum() / len(y)
    check("purity", np.isclose(metrics.purity(y, lab), sk_purity), f"{metrics.purity(y, lab):.6f}")

    # ---------------- 8. DBSCAN vs scikit-learn ----------------
    from sklearn.cluster import DBSCAN as SkDBSCAN
    from sklearn.neighbors import NearestNeighbors
    sk_kd = np.sort(NearestNeighbors(n_neighbors=4).fit(Z).kneighbors(Z)[0][:, -1])
    check("k-distance (k = 4)", np.allclose(k_distance(Z, 4), sk_kd), "trùng khớp")
    try:
        for metric, eps in (("euclidean", 13.0), ("cosine", 0.24)):
            db = DBSCAN(eps=eps, min_samples=4, metric=metric).fit(Z)
            sk_db = SkDBSCAN(eps=eps, min_samples=4, metric=metric).fit(Z)
            sk_core = np.zeros(len(Z), dtype=bool)
            sk_core[sk_db.core_sample_indices_] = True
            ari = skm.adjusted_rand_score(db.labels_, sk_db.labels_)
            check(f"DBSCAN ({metric}, eps = {eps})",
                  np.array_equal(db.core_sample_mask_, sk_core) and ari > 0.99,
                  f"điểm lõi trùng khớp, ARI với sklearn = {ari:.4f}, "
                  f"{db.labels_.max() + 1} cụm, nhiễu {np.mean(db.labels_ == -1) * 100:.1f}%")
    except NotImplementedError:
        print("[BỎ QUA] DBSCAN: chưa cài (src/clustering.py)")

    # ---------------- 8a. SVM tuyến tính vs sklearn LinearSVC (cùng fold, cùng hàm mục tiêu) ----------------
    import warnings
    from sklearn.svm import LinearSVC
    try:
        pca_f = PCA(50).fit(X[train_idx])
        A, B = pca_f.transform(X[train_idx]), pca_f.transform(X[test_idx])
        svm = LinearSVM(lam=1e-3, lr=0.1, n_iters=500).fit(A, y[train_idx])
        p_me = svm.predict(B)
        mu, sd = A.mean(axis=0), A.std(axis=0) + 1e-8
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # ½||w||² + C·Σhinge  tương đương  λ/2·||w||² + (1/N)·Σhinge  khi C = 1 / (λ·N)
            sk = LinearSVC(loss="hinge", C=1.0 / (1e-3 * len(A)), max_iter=200000).fit((A - mu) / sd, y[train_idx])
        p_sk = sk.predict((B - mu) / sd)
        a_me, a_sk = metrics.accuracy(y[test_idx], p_me), metrics.accuracy(y[test_idx], p_sk)
        f_me, f_sk = metrics.f1_macro(y[test_idx], p_me, 40), metrics.f1_macro(y[test_idx], p_sk, 40)
        agree = float(np.mean(p_me == p_sk))
        check("LinearSVM vs sklearn LinearSVC (PCA 50, fold 0)", abs(a_me - a_sk) <= 0.03 and agree >= 0.9,
              f"accuracy {a_me:.3f} vs {a_sk:.3f}, F1 {f_me:.3f} vs {f_sk:.3f}, dự đoán trùng {agree * 100:.0f}%")
        L = svm.loss_history_
        check("LinearSVM: hàm mất mát giảm", L[-1] < 0.05 * L[0] and len(L) == 500,
              f"{L[0]:.2f} -> {L[-1]:.4f} sau {len(L)} vòng (gradient con nên có thể dao động nhẹ)")
    except NotImplementedError:
        print("[BỎ QUA] LinearSVM: chưa cài (src/classifiers.py)")

    # ---------------- 8b. LBP riu2 (bất biến xoay, 10 bin) ----------------
    from collections import Counter
    from src.lbp import count_transitions, lbp_riu2, riu2_table
    from skimage.feature import local_binary_pattern
    T = riu2_table()
    cnt = Counter(T.tolist())
    check("bảng tra riu2", cnt == Counter({0: 1, 8: 1, **{k: 8 for k in range(1, 8)}, 9: 198}),
          "58 mẫu uniform -> nhãn 0..8 (số bit 1), 198 mẫu còn lại -> nhãn 9")
    sample = images[:6]

    def riu2_loop(img):                      # tính tay từng pixel, độc lập với bảng tra
        img = np.asarray(img, int)
        out = np.zeros((img.shape[0] - 2, img.shape[1] - 2), int)
        offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        for r in range(1, img.shape[0] - 1):
            for c in range(1, img.shape[1] - 1):
                bits = [int(img[r + dy, c + dx] >= img[r, c]) for dy, dx in offs]
                trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
                out[r - 1, c - 1] = sum(bits) if trans <= 2 else 9
        return out
    check("lbp_riu2 khớp tính tay từng pixel", all(np.array_equal(lbp_riu2(x), riu2_loop(x)) for x in sample[:2]),
          "2 ảnh, mọi pixel")
    check("lbp_riu2 bất biến khi xoay 90/180/270°",
          all(np.array_equal(lbp_riu2(np.rot90(x, k)), np.rot90(lbp_riu2(x), k)) for x in sample for k in (1, 2, 3)),
          "ảnh nhãn xoay theo đúng ảnh gốc")
    agree = np.mean([np.mean(local_binary_pattern(x, 8, 1, method="uniform")[1:-1, 1:-1] == lbp_riu2(x)) for x in sample])
    print(f"[THAM KHẢO] trùng nhãn với skimage method='uniform': {agree * 100:.1f}% "
          "(skimage nội suy 4 láng giềng chéo trên vòng tròn bán kính 1; đồ án dùng đúng ô 3x3 nên không khớp 100%)")

    # ---------------- 9. Kernel PCA vs scikit-learn (mục 4.2, nâng cao) ----------------
    from sklearn.decomposition import KernelPCA as SkKPCA
    from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
    g = median_gamma(Z)
    check("kernel RBF", np.allclose(rbf_kernel(Z[:50], Z[50:90], g), sk_rbf(Z[:50], Z[50:90], gamma=g)),
          f"gamma theo trung vị = {g:.3g}")
    try:
        A = KernelPCA(n_components=5, gamma=g).fit_transform(Z)
        B = SkKPCA(n_components=5, kernel="rbf", gamma=g).fit_transform(Z)
        err = float(np.abs(np.abs(A) - np.abs(B)).max())
        check("Kernel PCA fit_transform (so đến dấu)", err < 1e-6, f"sai lệch lớn nhất {err:.2e}")
        m = KernelPCA(n_components=5, gamma=g).fit(Z[:300])
        sk_m = SkKPCA(n_components=5, kernel="rbf", gamma=g).fit(Z[:300])
        err = float(np.abs(np.abs(m.transform(Z[300:])) - np.abs(sk_m.transform(Z[300:]))).max())
        check("Kernel PCA transform điểm mới", err < 1e-6, f"sai lệch lớn nhất {err:.2e}")
    except NotImplementedError:
        print("[BỎ QUA] Kernel PCA: chưa cài (src/kernel_pca.py)")

    # ---------------- 10. Luồng (i) LBP theo lưới và luồng (v) FaceNet (nâng cao 4.1) ----------------
    verify_lbp_features(images, y, folds)
    verify_model_selection(images, y, folds)
    verify_learning_rate(images, y, folds)
    verify_facenet(images_raw, y, folds)

    print(f"\nTổng kết: {sum(results)}/{len(results)} phép đối chiếu đạt.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())