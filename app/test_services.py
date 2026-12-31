"""Kiểm thử nhanh phần logic của web app, không cần Streamlit.

Chạy từ thư mục gốc dự án:
    python app/test_services.py
"""
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import services as sv  # noqa: E402


def check_tuned(bank):
    """Phần nhận dạng dùng siêu tham số validation chọn: phải cho đúng kết quả của src trên fold 0, cả 8 tổ hợp."""
    from src.classifiers import KNN, LinearSVM
    from src.evaluation import LBPPCAStream, LBPStream, LDAStream, PCAStream
    from src.model_selection import cross_validate_chosen, load_params

    chosen = load_params(sv.PARAMS_PATH)
    images, y = np.concatenate([bank.images_train, bank.images_test]), np.concatenate([bank.y_train, bank.y_test])
    fold = [(np.arange(320), np.arange(320, 400))]
    streams = {"LBP": LBPStream, "PCA": PCAStream, "LDA": LDAStream, "LBP + PCA": LBPPCAStream}
    for clf, clf_cls in (("k-NN", KNN), ("SVM tuyến tính", LinearSVM)):
        t = sv.tuned(bank, clf)
        for s, stream_cls in streams.items():
            c, p = chosen[sv.PARAM_STREAMS[s], sv.PARAM_CLASSIFIERS[clf]][0], sv.default_params(t, s)
            acc, f1 = sv.holdout_scores(t, s, p["k_dim"], p["k"], clf)
            ref = cross_validate_chosen(stream_cls, clf_cls, [c], images, y, fold)
            assert np.isclose(acc, ref["accuracy_mean"]) and np.isclose(f1, ref["f1_macro_mean"]), (s, clf, acc, ref)
            if clf != "k-NN":
                assert list(sv._SVM_CACHE.values())[-1].lr == c["clf"]["lr"]
            print(f"[PASS] {s:<10} + {clf:<14} khớp src: {p['text']}, accuracy = {acc:.4f}")

    # Bank gốc (phân cụm, trực quan hoá) giữ cấu hình cố định; FaceNet không có gì để chọn.
    assert bank.grid == (7, 7) and sv.lbp_grid(bank, "LBP + PCA") == (7, 7) and bank.fisher.n_pca == 150
    p = sv.default_params(sv.tuned(bank, "k-NN"), "FaceNet")
    assert (p["k_dim"], p["k"], p["lr"]) == (None, 1, 0.1)

    # bank.pkl do bản app cũ tạo (chưa có `tuned`) phải được huấn luyện lại thay vì làm app lỗi.
    build = sv.build_bank
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bank.pkl"
        old = replace(bank)
        del old.tuned, old.params
        sv.save_bank(old, path)
        try:
            sv.build_bank = lambda: bank
            assert sv.load_or_build(path) is bank and set(sv.load_bank(path).tuned) == set(sv.CLASSIFIERS)
        finally:
            sv.build_bank = build
    print("[PASS] bank.pkl của bản app cũ được huấn luyện lại")


def main():
    bank = sv.build_bank()
    assert len(bank.y_train) == 320 and len(bank.y_test) == 80

    # Lưu rồi nạp lại phải cho cùng đặc trưng.
    with tempfile.TemporaryDirectory() as tmp:
        again = sv.load_bank(sv.save_bank(bank, Path(tmp) / "bank.pkl"))
    for s in sv.STREAMS:
        assert np.allclose(again.gallery[s], bank.gallery[s])
    print("[PASS] lưu / nạp Bank")

    # Nhận dạng một ảnh giữ lại theo mọi luồng (4 luồng, thêm FaceNet nếu đã cài).
    for s in sv.STREAMS:
        r = sv.identify(bank, sv.stream_images(bank, s)[0], s, "k-NN", k_dim=30, k_nn=1)
        acc, f1 = sv.holdout_scores(bank, s, k_dim=30)
        assert len(r["neighbors"]) == 5 and 0 <= r["pred"] < 40
        print(f"[PASS] nhận dạng, luồng {s:<10} dự đoán người {r['pred'] + 1} "
              f"(thật: {bank.y_test[0] + 1}); accuracy ảnh giữ lại (30 chiều) = {acc:.3f}")

    # FaceNet (luồng v): ảnh gốc chưa cân bằng, embedding 512 chiều chuẩn L2, khoảng cách cosine.
    if sv.FACENET in sv.STREAMS:
        assert sv.stream_images(bank, sv.FACENET) is bank.images_raw_test
        G = sv.gallery_features(bank, sv.FACENET, k=30)
        assert G.shape == (320, 512) and np.allclose(np.linalg.norm(G, axis=1), 1, atol=1e-4)
        assert sv.max_dim(bank, sv.FACENET) is None and sv.default_metric(sv.FACENET) == "cosine"
        acc, _ = sv.holdout_scores(bank, sv.FACENET)
        assert acc >= 0.95, acc
        print(f"[PASS] FaceNet: gallery 320 x 512, chuẩn L2 = 1, accuracy ảnh giữ lại = {acc:.3f}")
    else:
        print("[BỎ QUA] FaceNet: chưa cài torch / facenet-pytorch, app chạy với 4 luồng")

    # Ảnh tải lên có kích thước và số kênh bất kỳ vẫn phải xử lý được.
    fake_upload = np.random.default_rng(0).integers(0, 255, size=(300, 240, 3), dtype=np.uint8)
    q = sv.prepare_query(fake_upload)
    assert q.shape == bank.shape and q.dtype == np.uint8
    sv.identify(bank, q, "PCA")
    print("[PASS] tiền xử lý ảnh tải lên (300x240 màu ->", q.shape, ")")

    # Tái tạo: càng nhiều thành phần thì sai số càng nhỏ.
    x = bank.images_test[0] / 255.0
    errs = [float(np.mean((sv.reconstruct(bank, bank.images_test[0], k) - x) ** 2)) for k in (5, 50, 200)]
    assert errs[0] > errs[1] > errs[2]
    print("[PASS] tái tạo PCA, MSE theo k = 5, 50, 200:", [round(e, 5) for e in errs])

    ks, accs = sv.accuracy_vs_dim(bank, "LDA", (2, 10, 39, 100))
    assert ks == [2, 10, 39]
    print("[PASS] accuracy theo số chiều LDA:", dict(zip(ks, [round(a, 3) for a in accs])))

    out = sv.cluster(bank, "PCA", "K-Means", n_clusters=40, k_dim=50)
    assert len(out["labels"]) == 320 and out["Z2"].shape == (320, 2)
    kd = sv.kdistance_curve(bank, "PCA", 50, 4)
    assert kd.shape == (320,) and np.all(np.diff(kd) >= 0)
    print("[PASS] đường k-distance cho DBSCAN")
    print("[PASS] phân cụm K-Means:", {k: round(v, 3) for k, v in out["scores"].items()})
    out = sv.cluster(bank, "PCA", sv.WARD, n_clusters=40, k_dim=50)
    assert len(np.unique(out["labels"])) == 40 and out["merges"].shape == (319, 4)
    assert np.all(np.diff(out["merges"][:, 2]) >= -1e-9), "độ cao gộp Ward phải không giảm"
    print("[PASS] phân cụm phân cấp Ward:", {k: round(v, 3) for k, v in out["scores"].items()})

    check_tuned(bank)

    # Các phần nhóm chưa cài phải báo NotImplementedError để app hiện cảnh báo thay vì sập.
    for call in (lambda: sv.identify(bank, q, "PCA", "SVM tuyến tính"),
                 lambda: sv.cluster(bank, "PCA", "DBSCAN")):
        try:
            call()
        except NotImplementedError:
            continue
        print("[GHI CHÚ] một phần trước đây là khung nay đã được cài.")
    print("[PASS] các phần chưa cài được báo đúng cách")


if __name__ == "__main__":
    main()