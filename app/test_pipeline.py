"""Kiểm thử pipeline.py và figures3d.py bằng Python thường (không cần Streamlit/Plotly).

    python app/test_pipeline.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis as A              # noqa: E402
import animations as an          # noqa: E402
import embedding as EM            # noqa: E402
import facefind as FF             # noqa: E402
import figures3d as f3           # noqa: E402
import flow as FL                # noqa: E402
import parts as PT               # noqa: E402
import pipeline as pl            # noqa: E402
import services as sv            # noqa: E402
from src.lbp import lbp_features  # noqa: E402
from src.preprocess import preprocess_image  # noqa: E402


def check_anim(fig, name, max_mb=4.0):
    """Hoạt ảnh: mỗi khung cập nhật đúng số trace và đúng loại trace của hình gốc; không quá nặng."""
    an.add_orbit(fig)
    size = len(json.dumps(fig)) / 1e6
    n0 = len(fig["data"])
    for f in fig["frames"]:
        if "data" not in f:
            assert f["name"].startswith("__orbit"), name
            continue
        idx = f.get("traces", list(range(n0)))
        assert len(idx) == len(f["data"]) and max(idx) < n0, (name, f["name"])
        for i, tr in zip(idx, f["data"]):
            assert tr["type"] == fig["data"][i]["type"], (name, f["name"], i)
    assert size < max_mb, f"{name} nặng {size:.1f} MB"
    print(f"[PASS] hoạt ảnh {name}: {len(fig['frames'])} khung, {size:.2f} MB")


def synthetic_scene(face, rng, fh, rot, W=640, H=480):
    """Dán một mặt ORL giữ lại lên nền ảnh của scikit-image (không dùng khi huấn luyện bộ tìm mặt).
    Trả về ảnh, khung thật và phép biến đổi khung ORL -> ảnh (để so vị trí)."""
    from PIL import Image
    from skimage import data
    names = ["coffee", "chelsea", "rocket", "coins", "brick", "grass", "gravel"]
    a = getattr(data, names[rng.integers(len(names))])()
    a = np.stack([a] * 3, -1) if a.ndim == 2 else a[..., :3]
    canvas = Image.fromarray(a).resize((W, H))
    fw = int(round(fh * 92 / 112))
    f = Image.fromarray(face).resize((fw, fh), Image.BILINEAR).rotate(rot, resample=Image.BILINEAR, expand=True)
    m = Image.new("L", (fw, fh), 255).rotate(rot, expand=True)
    x, y = int(rng.uniform(0, W - f.width)), int(rng.uniform(0, H - f.height))
    canvas.paste(Image.merge("RGB", [f] * 3), (x, y), m)
    cx, cy = x + f.width / 2, y + f.height / 2
    return np.asarray(canvas), (cx - fw / 2, cy - fh / 2, fw, fh)


def check_facefind(bank, pb, n=24):
    try:
        import skimage  # noqa: F401
    except ImportError:
        print("[BỎ QUA] facefind: không có scikit-image")
        return
    import tempfile
    finder = FF.load_or_train(bank, Path(tempfile.gettempdir()) / "facefind_test.pkl")
    info = finder.lda_info
    assert info["train_acc"] > 0.95, info["train_acc"]
    print(f"[PASS] LDA mặt / không phải mặt: {info['n_pos']} mẫu mặt, {info['n_neg']} mẫu nền, {info['dims']} chiều")
    # 1) ảnh ORL đã cắt sẵn: phải giữ gần nguyên khung
    img = bank.images_raw_test[0]
    fr = FF.find(finder, bank, pb, np.stack([img] * 3, -1))
    assert fr is not None and FF.iou(fr.box, (0, 0, 92, 112)) > 0.5, fr and fr.box
    # 2) ảnh tổng hợp: mặt nhỏ / to, lệch, nghiêng
    rng = np.random.default_rng(5)
    hit = ok = 0
    for k in range(n):
        i = int(rng.integers(len(bank.y_test)))
        fh = int(rng.choice([50, 90, 160, 260]))
        scene, tbox = synthetic_scene(bank.images_raw_test[i], rng, fh, rng.uniform(-10, 10))
        fr = FF.find(finder, bank, pb, scene)
        if fr is None:
            continue
        hit += FF.iou(fr.box, tbox) >= 0.5
        x = pl.trace_preprocess(fr.face)["equalized"]
        ok += pl.classify(bank, x, "LBP", "k-NN", None, 1)["pred"] == f"Người {bank.y_test[i] + 1}"
    assert hit >= 0.8 * n, (hit, n)
    print(f"[PASS] tìm khuôn mặt trên ảnh tổng hợp (cao 50–260 px, nghiêng ±10°): đúng {hit}/{n}, "
          f"nhận đúng người {ok}/{n}")
    # 3) phép biến đổi khứ hồi và chọn ứng viên khác
    A = fr.affine
    pts = np.array([[10.0, 20.0], [80.0, 100.0]])
    assert np.allclose(A.to_face(A.to_orig(pts)), pts)
    if len(fr.candidates) > 1:
        fr2 = FF.find(finder, bank, pb, scene, pick=1)
        assert fr2.info["picked"] == 1
    m = FF.manual(scene, (10, 20, 92, 112))
    assert m.face.shape[:2] == (112, 92) and np.allclose(m.quad[0], [10, 20])
    assert np.array_equal(FF.manual(img, (0, 0, 92, 112)).face, img)     # ảnh ORL phải giữ nguyên từng pixel
    print("[PASS] biến đổi khung ↔ ảnh gốc, chọn ứng viên khác, chỉnh tay")
    # 4) căn theo hai mắt bằng src.preprocess.align_face
    for fixed in (False, True):
        fe = FF.align_by_eyes(bank, pb, scene, fr, fixed_iod=fixed)
        al = fe.info["align"]
        assert al["method"] == "align_face" and fe.face.shape[:2] == (112, 92)
        if al["accepted"]:
            L, R = fe.affine.to_face(np.array(al["eyes_orig"]))
            assert abs(L[1] - R[1]) < 1e-6 and abs((L[0] + R[0]) / 2 - 46) < 1e-6   # hai mắt nằm ngang, ở giữa
            if fixed:
                assert abs(np.linalg.norm(R - L) - 31.5) < 1e-6
    print(f"[PASS] căn theo hai mắt (align_face): góc sửa {al['roll']:+.1f}°, hai mắt nằm ngang")
    # 5) phép affine app tự tính (FF.eye_affine) phải khớp ảnh do align_face của nhóm sinh ra
    from src.preprocess import align_face
    Lo, Ro = np.array([40.0, 70.0]), np.array([95.0, 52.0])
    canvas = np.zeros((160, 140), np.uint8)
    for p_ in (Lo, Ro):
        canvas[int(p_[1]) - 1:int(p_[1]) + 2, int(p_[0]) - 1:int(p_[0]) + 2] = 255
    for eye_y, eye_dist in ((FF.ORL_EYE_Y, FF.ORL_EYE_DIST), (45.0, 38.0)):
        des = FF.desired_left_eye_for(eye_y, eye_dist)
        A_, b_ = FF.eye_affine(Lo + 0.5, Ro + 0.5, des)          # +0.5: tâm của khối 3x3 điểm sáng
        out = align_face(canvas, Lo + 0.5, Ro + 0.5, size=(FF.FACE_H, FF.FACE_W), desired_left_eye=des)
        for p_ in (Lo + 0.5, Ro + 0.5):
            q = A_ @ p_ + b_
            yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]]
            near = (abs(xx - q[0]) < 6) & (abs(yy - q[1]) < 6)
            wgt = out * near
            cx, cy = (wgt * xx).sum() / wgt.sum(), (wgt * yy).sum() / wgt.sum()
            assert np.hypot(cx - q[0], cy - q[1]) < 1.0, (cx, cy, q)
        L2, R2 = A_ @ (Lo + 0.5) + b_, A_ @ (Ro + 0.5) + b_
        assert abs(L2[1] - eye_y) < 1e-6 and abs(R2[1] - eye_y) < 1e-6 and abs(np.linalg.norm(R2 - L2) - eye_dist) < 1e-6
    print("[PASS] FF.eye_affine khớp ảnh ra của align_face (bản nhóm, desired_left_eye)")
    # 6) sơ đồ pipeline theo nguồn và theo luồng (app/pipeline_flow.py)
    import pipeline_flow as PF
    orl = bank.images_raw_test[0]
    cases = [("upload", scene, fr, fr.how, "Ứng viên"),
             ("webcam", scene, FF.align_by_eyes(bank, pb, scene, fr), fr.how, "Ứng viên"),
             ("upload", scene, FF.manual(scene, (10, 20, 92, 112)), "chỉnh tay", "Khung chỉnh tay"),
             ("orl", orl, FF.manual(orl, (0, 0, orl.shape[1], orl.shape[0])), "ảnh ORL đã cắt sẵn", "Bỏ qua dò mặt")]
    for source, im, region, how, must in cases:
        stg = PF.source_stages(im, region, how, source)
        assert any(t["title"].startswith(must) for t in stg), (source, [t["title"] for t in stg])
        assert "data:image/png" in FL.section_html("A", stg)
        # ô nét đứt: ORL bỏ qua dò mặt; ảnh dò tự động mà không căn chỉnh. Chỉnh tay không có bước căn chỉnh.
        assert any(t.get("skip") for t in stg) == (source == "orl" or (how != "chỉnh tay" and not region.aligned))
    tr_fr = pl.trace_preprocess(fr.face)
    x_fr = tr_fr["equalized"]
    pre_st, x2 = PF.preprocess_stages(fr.face)
    assert np.array_equal(x2, x_fr) and len(pre_st) == 3
    # Bank có siêu tham số validation chọn: LBP và LBP + PCA có thể dùng hai lưới khác nhau
    for t in bank.tuned.values():
        for s in ("LBP", "PCA", "LDA", "LBP + PCA"):
            p = sv.default_params(t, s)
            stg, vec = PF.stream_stages(t, x_fr, s, p["k_dim"])
            assert np.allclose(vec, sv.extract(t, s, x_fr[None], p["k_dim"])[0]), s
            if "LBP" in s:
                assert "Lưới {}×{} ô".format(*sv.lbp_grid(t, s)) in [g["title"] for g in stg]
    for s in sv.STREAMS:
        k = None if sv.max_dim(bank, s) is None else 30
        x_s = pl.stream_input(tr_fr, s)                                       # FaceNet: ảnh chưa cân bằng
        stg, vec = PF.stream_stages(bank, x_s, s, k)
        assert np.allclose(vec, sv.extract(bank, s, x_s[None], k)[0], atol=1e-5), s   # cùng kết quả với services.extract
        stg += PF.classify_stages(pl.classify(bank, x_s, s, "k-NN", k, 1), "k-NN", 1, 1.0)
        assert stg[-1].get("result") and "data:image/png" in FL.flow_html(stg)
    ov = PF.overview_html("orl", "x", False, ["PCA"], "k-NN")
    assert ov.count('class="n on') == 7, ov.count('class="n on')   # ORL, bỏ qua, không căn, tiền xử lý, PCA, k-NN, kết quả
    print(f"[PASS] sơ đồ pipeline theo nguồn (webcam / tải lên / chỉnh tay / ORL) và chi tiết {len(sv.STREAMS)} luồng")


def check_facenet(bank):
    """Luồng (v) FaceNet trong app: đầu vào chưa cân bằng, đăng ký 3 phần tử, ngưỡng, hình 3D, thời gian, phân tích."""
    raw, eq = bank.images_raw_test[3], bank.images_test[3]
    tr = pl.trace_preprocess(raw)
    assert np.array_equal(pl.stream_input(tr, sv.FACENET), raw) and np.array_equal(pl.stream_input(tr, "PCA"), eq)
    enr = [("Lan", eq, raw)]                                  # app lưu (tên, ảnh đã cân bằng, ảnh chưa cân bằng)
    r = pl.classify(bank, raw, sv.FACENET, "k-NN", None, 1, enrolled=enr)
    assert r["pred"] == "Lan" and r["distances"][0] < 1e-5 and r["metric"] == "cosine"
    r = pl.classify(bank, eq, "PCA", "k-NN", 50, 1, enrolled=enr)
    assert r["pred"] == "Lan"
    thr = pl.calibrate_threshold(bank, sv.FACENET)
    assert thr["balanced_accuracy"] > 0.8, thr["balanced_accuracy"]
    G3, q3, E3 = pl.embed3d(bank, sv.FACENET, raw, pl.enrolled_images(enr, sv.FACENET))
    assert G3.shape == (320, 3) and q3.shape == (3,) and E3.shape == (1, 3)
    t = A.timed_steps(bank, raw, sv.FACENET, None)
    assert "FaceNet (mạng)" in t and t["FaceNet (mạng)"] > 0
    rep = A.holdout_report(bank, sv.FACENET)
    gi = A.genuine_impostor(bank, sv.FACENET)
    assert rep["dims"] == 512 and rep["accuracy"] >= 0.95 and gi["d_prime"] > 3, (rep["accuracy"], gi["d_prime"])
    out = pl.query_cluster(bank, raw, sv.FACENET, None, "K-Means", n_clusters=40)
    assert 0 <= out["cluster"] < 40
    F, labels, _ = EM.features(bank, n_show=10)
    assert F[EM.FACENET_FEATURE].shape == (100, 512)
    print(f"[PASS] FaceNet trong app: accuracy {rep['accuracy']:.3f}, d' = {gi['d_prime']:.2f}, "
          f"ngưỡng người lạ đúng {thr['balanced_accuracy'] * 100:.0f}%, mạng {t['FaceNet (mạng)']:.0f} ms/ảnh")


def check_embedding(bank):
    F, labels, info = EM.features(bank, n_show=10)
    assert info["n_points"] == 100 and info["n_fit_people"] == 30 and set(labels) == set(range(10))
    assert F["LDA (Fisherfaces)"].shape == (100, 29) and F["Pixel → PCA 50"].shape == (100, 50)
    for dims in (2, 3):
        Z, inf = EM.embed(F["Pixel → PCA 50"], "PCA", dims)
        assert Z.shape == (100, dims) and np.allclose(Z.mean(axis=0), 0)
        check_fig(f3.embedding_fig(Z, labels, "PCA"), f"không gian PCA {dims}D")
    try:
        import sklearn  # noqa: F401
        Zt, _ = EM.embed(F["LDA (Fisherfaces)"], "t-SNE", 3, 10)
        assert EM.nn_accuracy(Zt, labels) > 0.8, EM.nn_accuracy(Zt, labels)
        check_anim(an.embedding_morph(EM.embed(F["LDA (Fisherfaces)"], "PCA", 3)[0], Zt, labels, "PCA", "t-SNE"),
                   "PCA → t-SNE")
        print(f"[PASS] t-SNE trên LDA: 1-NN 3D = {EM.nn_accuracy(Zt, labels):.2f}, "
              f"trustworthiness = {EM.trust(F['LDA (Fisherfaces)'], Zt):.2f}")
    except ImportError:
        print("[BỎ QUA] t-SNE: không có scikit-learn")
    # Procrustes: xoay ngược phải khớp lại
    A = np.random.default_rng(0).normal(size=(30, 3))
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    assert np.allclose(an.procrustes_align(A, A @ R), A)
    try:
        EM.embed(F["Pixel → PCA 50"], "Kernel PCA", 2)
        print("[GHI CHÚ] KernelPCA đã được cài")
    except NotImplementedError:
        print("[PASS] Kernel PCA chưa cài -> NotImplementedError (app hiện cảnh báo)")
    rows = EM.compare({"Pixel → PCA 50": F["Pixel → PCA 50"]}, labels, dims=2)
    assert len(rows) == 4 and rows[0]["1-NN"] is not None
    check_fig(f3.embedding_bars(rows, "1-NN"), "so sánh phép chiếu")
    print("[PASS] không gian đặc trưng: " + ", ".join(f"{r['Phương pháp']} {r['1-NN'] if r['1-NN'] is not None else r['Ghi chú']}"
                                                     for r in rows))


def check_fig(fig, name):
    """Hình phải chuyển được sang JSON và mỗi trace có x/y/z cùng độ dài."""
    json.dumps(fig)
    for tr in fig["data"] + [d for fr in fig.get("frames", []) for d in fr["data"]]:
        if tr["type"] in ("scatter3d", "mesh3d", "cone"):
            assert len(tr["x"]) == len(tr["y"]) == len(tr["z"]), (name, tr.get("name"))
        if tr["type"] == "mesh3d" and "i" in tr:
            n = len(tr["x"])
            assert max(tr["i"] + tr["j"] + tr["k"]) < n, name
        if tr["type"] == "scatter3d" and isinstance(tr.get("marker", {}).get("color"), list):
            assert len(tr["marker"]["color"]) == len(tr["x"]), name
    print(f"[PASS] hình {name}: {len(fig['data'])} trace")


def main():
    bank = sv.load_or_build()
    raw = bank.images_raw_test[0]

    # B1: ảnh màu lớn giả lập webcam, mặt ORL đặt giữa
    canvas = np.full((480, 640, 3), 128, np.uint8)
    canvas[150:262, 270:362] = raw[..., None]
    box, how = pl.detect_face(canvas)
    x0, y0, w, h = box
    assert 0 <= x0 and 0 <= y0 and x0 + w <= 640 and y0 + h <= 480
    assert abs(w / h - pl.ASPECT) < 0.02
    print(f"[PASS] B1 phát hiện mặt ({how}), khung {box}")

    # B2: khớp đúng src.preprocess
    pre = pl.trace_preprocess(raw)
    assert np.array_equal(pre["equalized"], preprocess_image(raw))
    assert np.isclose(pre["cdf_after"][-1], 1.0)
    x = pre["equalized"]
    print("[PASS] B2 tiền xử lý khớp src.preprocess.preprocess_image")
    check_fig(f3.intensity_surfaces(pre["resized"], x), "bề mặt cường độ")
    check_fig(f3.histogram_cdf(pre["hist_before"], pre["hist_after"], pre["cdf_before"], pre["cdf_after"]), "histogram")

    # B3: LBP khớp src.lbp
    info = pl.lbp_pixel(x, 40, 30)
    lb = pl.trace_lbp(x, bank.grid)
    assert np.allclose(lb["feature"], lbp_features(x[None], bank.grid)[0])
    assert lb["hists"].shape == (bank.grid[0] * bank.grid[1], 59)
    print(f"[PASS] B3 LBP: mã {info['code']} tại (40, 30), nhãn uniform {info['uniform_label']}; vector khớp src.lbp")
    check_fig(f3.lbp_neighborhood(info), "lân cận 3x3")
    check_fig(f3.lbp_histogram_surface(lb["hists"], bank.grid, 24), "histogram lưới 3D")

    # B4–B5
    tp = pl.trace_pca(bank, x)
    assert np.allclose(tp["coeffs"], sv.extract(bank, "PCA", x[None])[0])
    errs = list(tp["errors"].values())
    assert all(a >= b - 1e-9 for a, b in zip(errs, errs[1:])), "MSE tái tạo phải giảm theo k"
    print("[PASS] B4 PCA: hệ số khớp services.extract, MSE giảm theo k:", [round(e, 4) for e in errs])
    for s in ("PCA", "LDA", "LBP"):
        G3, q3, _ = pl.embed3d(bank, s, x)
        check_fig(f3.space_3d(G3, bank.y_train, "PC", q3, neighbors=[0, 1, 2]), f"không gian {s}")
    check_fig(f3.eigen_surface(bank.pca.components_[0], bank.shape), "eigenface 3D")

    # B6: phân lớp + người lạ + đăng ký
    thr = pl.calibrate_threshold(bank, "PCA", 50)
    assert np.median(thr["known"]) < np.median(thr["unknown"])
    print(f"[PASS] B6 ngưỡng người lạ = {thr['threshold']:.3f}, độ chính xác cân bằng {thr['balanced_accuracy']:.3f}")
    correct = 0
    for i in range(len(bank.y_test)):
        r = pl.classify(bank, bank.images_test[i], "PCA", "k-NN", 50, 1)
        correct += r["pred"] == f"Người {bank.y_test[i] + 1}"
    acc = correct / len(bank.y_test)
    ref = sv.holdout_scores(bank, "PCA", 50, 1)[0]
    assert np.isclose(acc, ref), (acc, ref)
    print(f"[PASS] B6 classify khớp services.holdout_scores: accuracy {acc:.3f}")
    r = pl.classify(bank, bank.images_test[1], "PCA", "k-NN", 50, 1, enrolled=[("Lan", bank.images_test[1])])
    assert r["pred"] == "Lan" and r["distances"][0] < 1e-9
    print("[PASS] B6 khuôn mặt đăng ký được nhận ra")
    if sv.FACENET in sv.STREAMS:
        check_facenet(bank)
    try:
        pl.classify(bank, x, "PCA", "SVM tuyến tính", 50)
        print("[GHI CHÚ] LinearSVM đã được cài")
    except NotImplementedError:
        print("[PASS] SVM chưa cài -> NotImplementedError (app hiện cảnh báo)")

    # B7
    out = pl.query_cluster(bank, x, "PCA", 50, "K-Means", n_clusters=40)
    assert 0 <= out["cluster"] < 40
    check_fig(f3.clusters_3d(bank.gallery["PCA"][:, :3], out["labels"], bank.y_train, "K-Means"), "cụm 3D")
    try:
        out = pl.query_cluster(bank, x, "PCA", 50, "DBSCAN")
        print(f"[GHI CHÚ] DBSCAN đã cài: {out['status']}, cụm {out['cluster']}")
    except NotImplementedError:
        print("[PASS] DBSCAN chưa cài -> NotImplementedError")
    print(f"[PASS] B7 K-Means: khuôn mặt thuộc cụm {out['cluster'] if 'cluster' in out else '?'}")
    ow = pl.query_cluster(bank, x, "PCA", 50, sv.WARD, n_clusters=40)
    assert 0 <= ow["cluster"] < 40 and len(ow["members"]) > 0
    full = sv.cluster(bank, "PCA", sv.WARD, n_clusters=40, k_dim=50)
    check_fig(f3.dendrogram(full["merges"], full["labels"], 40, leaf_names=bank.y_train), "dendrogram")
    h = full["merges"][:, 2]
    cut = f3.cut_height(full["merges"], 40)
    assert int((h > cut).sum()) + 1 == 40, "đường cắt phải để lại đúng 40 cụm"
    print(f"[PASS] B7 Ward: cụm {ow['cluster']} (Δ = {ow['ward_cost']:.3g}); dendrogram cắt đúng 40 cụm")

    # Trang mô hình 3D
    toy = pl.pca_toy(bank)
    assert np.allclose(toy["Xc"].mean(axis=0), 0)
    for step in range(5):
        check_fig(f3.pca_toy(toy, step), f"PCA bước {step + 1}")
    res = pl.pca_vs_lda(bank, 8)
    assert res["LDA_ratio"] > res["PCA_ratio"], "LDA phải tách lớp tốt hơn PCA"
    print(f"[PASS] tỉ số tán xạ PCA = {res['PCA_ratio']:.2f} < LDA = {res['LDA_ratio']:.2f}")
    check_fig(f3.pca_vs_lda(res), "PCA vs LDA")
    kn = pl.knn_3d(bank, 6, 0, 5)
    check_fig(f3.knn_sphere(kn), "k-NN quả cầu")
    keep, _ = pl.people_subset(bank, 6)
    X = bank.gallery["PCA"][keep, :3]
    hist = pl.kmeans_history(X, 6)
    J = [h["inertia"] for h in hist]
    assert all(a >= b - 1e-9 for a, b in zip(J[1:], J[2:])), "J phải không tăng qua các vòng"
    print(f"[PASS] K-Means {len(hist) - 1} vòng, J: {[round(j, 3) for j in J]}")
    check_fig(f3.kmeans_animation(X, hist), "hoạt ảnh K-Means")
    wd = pl.ward_3d(X, 6)
    assert len(wd["steps"]) == len(X) and all(len(np.unique(s)) == len(X) - i for i, s in enumerate(wd["steps"]))
    assert len(np.unique(wd["steps"][len(X) - 6])) == 6
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(wd["labels"], wd["steps"][len(X) - 6]) == 1.0, "merge_steps phải khớp labels_"
    check_fig(f3.ward_3d(X, wd["labels"], wd["merges"], 6), "Ward 3D")
    print(f"[PASS] Ward 3D: {len(X)} điểm, nhãn từng bước khớp labels_ của src")
    try:
        d = pl.dbscan_3d(X, 3.0, 4)
        check_fig(f3.dbscan_3d(X, d, 0, 3.0)[0], "DBSCAN 3D")
    except NotImplementedError:
        print("[PASS] DBSCAN 3D chưa cài -> NotImplementedError")
    # Hoạt ảnh
    lbk = pl.trace_lbp(x, bank.grid)
    check_anim(an.equalize_morph(pre["resized"], x), "cân bằng histogram")
    check_anim(an.lbp_scan(x, lbk["codes_uniform"]), "quét LBP")
    check_anim(an.lbp_hist_build(lbk["hists"], bank.grid), "dựng vector LBP")
    tpk = pl.trace_pca(bank, x, ks=(1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200))
    check_anim(an.pca_reconstruct(bank.pca.mean_, tpk["recons"], tpk["x"], bank.shape), "tái tạo PCA")
    G3, q3, _ = pl.embed3d(bank, "PCA", x)
    rr = pl.classify(bank, x, "PCA", "k-NN", 50, 1)
    check_anim(an.face_journey(G3, bank.y_train, q3, ["z1", "z2", "z3"], rr["neighbors"]), "hành trình khuôn mặt")
    check_anim(an.pca_steps(toy), "PCA 5 bước")
    check_anim(an.pca_to_lda(res), "PCA → LDA")
    check_anim(an.knn_grow(kn), "k-NN quả cầu lớn dần")
    check_anim(an.kmeans_smooth(X, hist), "K-Means mượt")
    check_anim(an.ward_merge(X, wd["merges"], 6), "Ward gộp cụm")
    order = an.dbscan_order(X, np.ones(len(X), bool), 3.0)
    assert sorted(i for e in order for i in e[2]) == list(range(len(X))), "mọi điểm lõi phải được thăm đúng 1 lần"
    try:
        d = pl.dbscan_3d(X, 3.0, 4)
        check_anim(an.dbscan_expand(X, d["labels"], d["core"], 3.0), "DBSCAN lan cụm")
    except NotImplementedError:
        print("[PASS] hoạt ảnh DBSCAN chờ nhóm cài DBSCAN")
    # Thông số phân tích
    rep = A.holdout_report(bank, "PCA", 50, 1)
    assert np.isclose(rep["accuracy"], sv.holdout_scores(bank, "PCA", 50, 1)[0])
    assert rep["confusion"].sum() == len(bank.y_test) and len(rep["wrong"]) == int(round((1 - rep["accuracy"]) * 80))
    print(f"[PASS] báo cáo phân lớp: accuracy {rep['accuracy']:.3f}, F1 {rep['f1']:.3f}, {len(rep['wrong'])} ảnh sai")
    gi = A.genuine_impostor(bank, "PCA", 50)
    assert len(gi["genuine"]) == 80 * 8 and gi["genuine"].mean() < gi["impostor"].mean()
    assert np.all(np.diff(gi["far"]) >= 0) and np.all(np.diff(gi["frr"]) <= 0)
    print(f"[PASS] người quen / lạ: d' = {gi['d_prime']:.2f}, EER = {gi['eer'] * 100:.1f}%")
    c = A.confidence(rr)
    assert 0 <= c["confidence"] <= 1 and c["d1"] <= c["d2"]
    st_ = A.image_stats(x)
    assert 0 < st_["entropy"] <= 8
    ls = A.lbp_stats(lbk)
    assert 0 < ls["uniform_ratio"] <= 1 and ls["dims"] == 2891
    ps = A.pca_stats(bank, tpk, 50)
    assert np.isclose(ps["variance"], bank.pca.explained_variance_ratio_[:50].sum())
    t = A.timed_steps(bank, raw, "PCA", 50)
    assert all(v >= 0 for v in t.values())
    surf = A.accuracy_surface(bank, "PCA", (5, 20, 50))
    assert surf["acc"].shape == (4, 3)
    for name, fig in [("đồng hồ", f3.gauge(c["confidence"], "tin cậy")), ("thời gian", f3.timing_bars(t)),
                      ("ma trận nhầm lẫn", f3.confusion_heatmap(rep["confusion"])),
                      ("từng lớp", f3.per_class_bars(rep["per_class"])), ("FAR/FRR", f3.far_frr(gi)),
                      ("ROC", f3.det_curve(gi)), ("genuine/impostor", f3.genuine_impostor_hist(gi)),
                      ("bề mặt accuracy", f3.accuracy_surface_3d(surf, "PCA")),
                      ("scree", f3.scree(bank.pca.explained_variance_ratio_, "PCA")),
                      ("K-Means theo K", f3.metrics_vs_k(A.kmeans_vs_k(bank, "PCA", 50, (20, 40)))),
                      ("Ward theo K", f3.metrics_vs_k(A.kmeans_vs_k(bank, "PCA", 50, (20, 40), sv.WARD), sv.WARD))]:
        check_fig(fig, name)
    # Mắt · mũi · miệng
    pb = PT.train(bank)
    found = PT.detect(x, pb)
    for n, sp in PT.PARTS.items():
        cx, cy = found[n]["center"]
        assert abs(cx - sp["cx"]) <= sp["rx"] and abs(cy - sp["cy"]) <= sp["ry"], (n, found[n]["center"])
    le, ri = found["mắt trái"]["center"], found["mắt phải"]["center"]
    assert le[0] < ri[0] and found["mũi"]["center"][1] < found["miệng"]["center"][1]
    # trên toàn bộ 80 ảnh giữ lại: bố cục phải hợp lý (mắt trái < mắt phải, mắt trên mũi trên miệng)
    ok = 0
    for im in bank.images_test:
        f = PT.detect(im, pb)
        e1, e2, no, mo = (f[k]["center"] for k in ("mắt trái", "mắt phải", "mũi", "miệng"))
        ok += e1[0] < e2[0] and max(e1[1], e2[1]) < no[1] < mo[1] and abs(e1[1] - e2[1]) <= 8
    assert ok >= 76, ok
    print(f"[PASS] mắt·mũi·miệng: bố cục hợp lý trên {ok}/80 ảnh giữ lại; học trong {pb.train_seconds:.1f} s")
    feats = PT.part_features(x, found, pb)
    for n in PT.PARTS:
        assert np.isclose(feats[n]["hist"].sum(), 1.0) and 0 <= feats[n]["pred"] < 40
    print("[PASS] đặc trưng từng bộ phận: " + ", ".join(f"{n} → N{feats[n]['pred'] + 1}" for n in PT.PARTS))
    print("[PASS] nhận dạng chỉ bằng bộ phận (giữ lại): " +
          ", ".join(f"{k} {v * 100:.0f}%" for k, v in pb.holdout_acc.items()))
    geo = PT.geometry(found)
    assert abs(geo["roll"]) < 30 and 0.6 < geo["ratio"] < 2.0
    box = (100, 50, 184, 224)
    ob = PT.to_original(found["mũi"]["box"], box)
    assert box[0] <= ob[0] <= box[0] + box[2] and box[1] <= ob[1] <= box[1] + box[3]
    for n in PT.PARTS:
        check_fig(f3.part_score_surface(found[n], n, found[n]["alone"]), f"bản đồ điểm {n}")
    check_fig(f3.part_hists(feats), "histogram bộ phận")
    check_fig(f3.part_accuracy_bars(pb.holdout_acc), "accuracy bộ phận")
    check_fig(f3.part_geometry_3d(found, x), "hình học 3D")
    html = FL.flow_html([{"title": "a", "img": x, "ms": 1.0}, {"title": "b", "img": FL.colorize(lbk["codes_uniform"])},
                         {"title": "c", "img": FL.barcode(np.arange(50.0)), "result": True}])
    assert html.count("data:image/png;base64,") == 3
    print("[PASS] sơ đồ pipeline HTML")
    # Tìm và căn chỉnh khuôn mặt trên ảnh bất kỳ
    check_facefind(bank, pb)

    # Không gian đặc trưng (4.2)
    check_embedding(bank)
    print("\nTất cả kiểm thử pipeline / figures3d / animations / analysis / parts / facefind đạt.")


if __name__ == "__main__":
    main()