"""Kiểm thử nhanh phần logic của web app, không cần Streamlit.

Chạy từ thư mục gốc dự án:
    python app/test_services.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import services as sv  # noqa: E402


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