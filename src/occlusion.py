"""Thí nghiệm 4.4: độ bền với che khuất.
File dùng các luồng đặc trưng trong evaluation.py, 
đặt file cùng thư mục với evalution.py

Giả thuyết: LBP theo lưới ô là đặc trưng cục bộ, vùng bị che khuất sẽ làm hỏng histogram của vài ô;
PCA và LDA là đặc trưng toàn cục, vùng bị che khuất sẽ làm ảnh hưởng mọi hệ số chiếu.

Giao thức:
    * Luồng và bộ phân lớp fit trên ảnh huấn luyện sạch, chỉ ảnh kiểm thử bị che.
    * Che trên ảnh gốc rồi mới tiền xử lý -> stream.transform.
    * Mọi tổ hợp dùng chung fold, ô che ngẫu nhiên lấy seed theo chỉ số ảnh, 
    nên mọi tổ hợp nào cùng gặp đúng những ảnh bị che giống hệt nhau. 
    (với mỗi luồng, khi xử lý ảnh che khuất sẽ có thứ tự giống nhau, ảnh: 0_seed: 0_che: mắt với cả 4 luồng)
"""

import csv
from collections import defaultdict

import numpy as np

from . import metrics
from .evaluation import stratified_kfold  # noqa: F401  (dùng trong ví dụ cuối file)
from .preprocess import DEFAULT_SIZE, preprocess_image

# Vị trí vật che theo tỷ lệ chiều cao ảnh ORL 112x92 (mắt quanh hàng 40-55) dưới đây tính từ trên xuống
EYE_BAND = (0.32, 0.52)     # kính râm: dải ngang từ 32% đến 52% chiều cao ảnh
LOWER_START = 0.6           # khẩu trang: từ 60% chiều cao (mũi miệng cằm)

RANDOM_RATIOS = (0.10, 0.20, 0.30)      # tỉ lệ diện tích ảnh bị che ngẫu nhiên
CONDITION_LABELS = {
    "clean": "Sạch",
    "random_10": "Ngẫu nhiên 10%",
    "random_20": "Ngẫu nhiên 20%",
    "random_30": "Ngẫu nhiên 30%",
    "eyes": "Kính râm",
    "lower": "Khẩu trang",
}

#---------------HÀM CHE: nhận ảnh gốc, trả về bản sao đã che, gốc giữ 
def _fill_value(img, fill):
    """ Xác định giá trị pixel được dùng để tô vào vùng ảnh bị che khuất
    'black' = tô 0; 'mean' = tô mức xám trung bình của chính ảnh đó.
    """
    if fill == "black":
        return 0
    if fill == "mean":
        return np.round(np.asarray(img, dtype=np.float64).mean(axis=(0, 1))).astype(np.uint8)
    raise ValueError("fill phải là 'black' hoặc 'mean'")

def occlude_eyes(img, band=EYE_BAND, fill="black"):
    """Che khuất vùng mắt bằng một dải ngang kéo dài đến hết chiều rộng ảnh, mô phỏng đeo kính râm."""
    out = np.array(img, copy=True)
    h = out.shape[0]
    out[int(round(band[0] * h)):int(round(band[1] * h)), :] = _fill_value(img, fill)        #:lấy tất cả cột
    return out

def occlude_lower(img, start=LOWER_START, fill="black"):
    """Che nửa dưới mặt, từ dưới mũi đến cằm (giả khẩu trang)."""
    out = np.array(img, copy=True)
    out[int(round(start * out.shape[0])):, :] = _fill_value(img, fill)
    return out

def occlude_random(img, ratio, rng, fill="black"):  # chỉ dùng để xác định kích thước ô, việc cố định đc truyền qua rng
    """Một ô vuông đặt ngẫu nhiên, nằm trọn trong ảnh, chiếm `ratio` diện tích ảnh."""
    out = np.array(img, copy=True)
    if ratio <= 0:
        return out
    h, w = out.shape[:2]
    side = min(int(round(np.sqrt(ratio * h * w))), h, w)  #S_ô vuông: ratioxhxw -> cạnh = căn S,cạnh ô: lấy min của cạnh, dài rộng
    y0 = int(rng.integers(0, h - side + 1))
    x0 = int(rng.integers(0, w - side + 1))
    out[y0:y0 + side, x0:x0 + side] = _fill_value(img, fill)
    return out

def make_conditions(ratios=RANDOM_RATIOS, fill="black", seed=0):
    """Tạo danh sách điều kiện che khuất ảnh, bao gồm ảnh sạch, che ngẫu nhiên ở nhiều mức độ, che mắt và che phần dưới khuôn mặt.
    Từ điển tên điều kiện -> corrupt(img, idx). Seed của ô ngẫu nhiên phụ thuộc
    (seed, idx, tỉ lệ): một ảnh luôn bị che ở đúng một chỗ, dù là tổ hợp nào hay fold nào."""
    conds = {"clean": lambda img, idx: np.array(img, copy=True)} #tạo từ điển conds {điều kiện ảnh sạch: nhận ảnh và chỉ số ảnh(thứ tự vào): tạo bản sao ảnh 
    for r in ratios:
        pct = int(round(r * 100))

        def corrupt(img, idx, r=r, pct=pct):  #hàm che khuất ngẫu nhiên: tạo bộ sinh số ngẫu nhiên seed với 3 thành phần 
            return occlude_random(img, r, np.random.default_rng([seed, idx, pct]), fill)

        conds[f"random_{pct}"] = corrupt        #lưu vào từ điển
    conds["eyes"] = lambda img, idx: occlude_eyes(img, fill=fill)       #điều kiện kính râm
    conds["lower"] = lambda img, idx: occlude_lower(img, fill=fill)     #điều kiện khẩu trang
    return conds

def prepare_sets(raw_images, conditions, size=DEFAULT_SIZE, equalize=True):  #equalize: có cân bằng his hay kh
    """Tạo các bộ ảnh tương ứng với từng điều kiện che khuất, sau đó tiền xử lý toàn bộ ảnh và lưu thành các mảng NumPy.
    Che rồi tiền xử lý TẤT CẢ ảnh cho từng điều kiện: tên -> mảng (N, H, W).
    Làm một lần, mọi tổ hợp dùng chung.
    """
    return {name: np.stack([preprocess_image(corrupt(raw_images[i], i), size, equalize)
                            for i in range(len(raw_images))]) #np.stack: ghép thành 1 mảng numpy có 3 chiều (N,H,W) N: sl ảnh
            for name, corrupt in conditions.items()} #duyệt qua từng điều kiện(name: tên điều kiện_corrupt: đk tương ứng)
    #trả về từ điển với mỗi khóa là một điều kiện che khuất và giá trị là tập ảnh đc tiền xử lý

#--------------------BIẾN THỂ CROSS_VALIDATE khi có corrupt
def cross_validate_corrupt(make_stream, make_classifier, sets, y, folds):
    """Giống evaluation.cross_validate, nhưng ảnh kiểm thử lấy từ từng điều kiện che.

    sets : tên điều kiện -> ảnh đã che + tiền xử lý (N, H, W); bắt buộc có "clean".
    Mỗi fold: fit luồng + bộ phân lớp MỘT lần trên ảnh huấn luyện sạch, rồi
    transform + predict ảnh kiểm thử của mọi điều kiện.

    Trả về dict tên điều kiện -> dict cùng khoá với cross_validate, thêm "fold_f1s".
    """
    y = np.asarray(y)
    n_classes = len(np.unique(y))
    accs, f1s = defaultdict(list), defaultdict(list)
    cms = {name: np.zeros((n_classes, n_classes), dtype=np.int64) for name in sets}
    for train_idx, test_idx in folds:
        clean_train = sets["clean"][train_idx]  #train trên ảnh sạch
        stream = make_stream().fit(clean_train, y[train_idx])           # chỉ thấy ảnh sạch: tạo đối tượng trích xuất đặc trưng
        clf = make_classifier().fit(stream.transform(clean_train), y[train_idx])        #huấn luyện bộ phân lớp
        for name, X in sets.items():    #kiểm thử trên che
            y_pred = clf.predict(stream.transform(X[test_idx]))         # dự đoán: che có trước transform
            accs[name].append(metrics.accuracy(y[test_idx], y_pred))
            f1s[name].append(metrics.f1_macro(y[test_idx], y_pred, n_classes))
            cms[name] += metrics.confusion_matrix(y[test_idx], y_pred, n_classes)
    return {name: {
        "accuracy_mean": float(np.mean(accs[name])),
        "accuracy_std": float(np.std(accs[name])),
        "f1_macro_mean": float(np.mean(f1s[name])),
        "f1_macro_std": float(np.std(f1s[name])),
        "fold_accuracies": [float(a) for a in accs[name]],
        "fold_f1s": [float(f) for f in f1s[name]],
        "confusion_matrix": cms[name],
    } for name in sets}

def run_experiment(combos, raw_images, y, folds, fill="black", equalize_options=(True, False),
                   seed=0, size=DEFAULT_SIZE, out_csv=None):
    """Chạy toàn bộ thí nghiệm đánh giá độ bền của các phương pháp nhận diện khuôn mặt trước hiện tượng che khuất.
    Thay vì chạy từng tổ hợp thủ công, hàm tự động thử:
        * Nhiều luồng phân tích đặc trưng và bộ phân lớp
        * Nhiều điều kiện che khuất
        * Hai chế độ: có và không cân bằng hist
    Tổng hợp kết quả rồi trả về file csv

    combos : dict (tên luồng, tên bộ phân lớp) -> (make_stream, make_classifier),
             đúng các hàm truyền cho cross_validate trong phần đánh giá chính.
            vd: combos = {
                    ("PCA", "KNN"): (make_pca_stream, make_knn),
                    ("LBP", "KNN"): (make_lbp_stream, make_knn),
                }
    raw_images : ảnh GỐC chưa tiền xử lý, cùng thứ tự với y và folds.

    Tổ hợp nào có luồng chưa cài xong (NotImplementedError) thì bỏ qua và báo,
    để chạy được ngay khi mới có PCAStream.
    Trả về danh sách dict, mỗi dict là một (tổ hợp, chế độ cân bằng, điều kiện, fold).
    """
    conditions = make_conditions(fill=fill, seed=seed)
    rows = [] #tạo cột lưu kết quả các lần thử nghiệm
    for eq in equalize_options: #true/false
        sets = prepare_sets(raw_images, conditions, size, eq)
        for (stream_name, clf_name), (make_stream, make_classifier) in combos.items():
            try:
                res = cross_validate_corrupt(make_stream, make_classifier, sets, y, folds)
            except NotImplementedError:
                print(f"  BỎ QUA {stream_name} + {clf_name}: luồng chưa cài xong")
                continue
            for cond, r in res.items():
                for k, (a, f) in enumerate(zip(r["fold_accuracies"], r["fold_f1s"])):
                    rows.append(dict(stream=stream_name, classifier=clf_name, equalize=eq,
                                     fill=fill, condition=cond, fold=k, acc=a, f1=f))
            print(f"  xong {stream_name:<10} + {clf_name:<15} cân bằng histogram={eq}")
    if out_csv and rows:
        _write_csv(rows, out_csv)
    return rows

def summarize(rows, out_csv=None):
    """Tổng hợp kết quả thí nghiệm qua các fold, 
    tính giá trị Trung bình ± độ lệch chuẩn (np.std, giống cross_validate) của accuracy, F1 macro
    và ĐỘ SỤT so với ảnh sạch. Độ sụt tính theo cặp (cùng fold, cùng tổ hợp).
    Tham số: 
        rows: danh sách kết quả do run_experiment trả về, mỗi phần tử chứa thông tin về phương pháp, điều kiện che, fold, Accuracy và Macro F1.
        out_csv: đường dẫn file CSV để lưu bảng tổng hợp, nếu được cung cấp.
    Trả về:
        Tạo hai từ điển để lưu Accuracy và Macro F1 theo từng nhóm thí nghiệm.
        Mỗi nhóm được xác định bởi 4 thông tin:
        - Tên luồng trích xuất đặc trưng.
        - Tên bộ phân lớp.
        - Chế độ cân bằng histogram.
        - Điều kiện che khuất.    
        Mỗi nhóm tiếp tục lưu kết quả theo chỉ số fold
    """
    acc, f1 = defaultdict(dict), defaultdict(dict) #tạo 2 từ điển lưu theo từng nhóm thí nghiệm.
    for r in rows: #lưu vào từ điển
        key = (r["stream"], r["classifier"], r["equalize"], r["condition"])
        acc[key][r["fold"]] = r["acc"]
        f1[key][r["fold"]] = r["f1"]
    out = [] #danh sách chứa kết quả tổng hợp
    for (s, c, eq, cond), d in acc.items():
        ks = sorted(d)
        a = np.array([d[k] for k in ks])    #mảng chứa acc các fold
        f = np.array([f1[(s, c, eq, cond)][k] for k in ks]) #mảng chứa f1 các fold
        drop = np.array([acc[(s, c, eq, "clean")][k] for k in ks]) - a #tính độ sụp acc bằng cách lấy sạch - che
        out.append(dict(stream=s, classifier=c, equalize=eq, condition=cond, n_folds=len(a),
                        acc_mean=a.mean(), acc_std=a.std(), f1_mean=f.mean(), f1_std=f.std(),
                        drop_mean=drop.mean(), drop_std=drop.std()))
    if out_csv and out:
        _write_csv(out, out_csv)
    return out


def _write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _pick(summary, equalize):
    """Lọc kết quả theo chế độ cân bằng hist rồi chuyển thành dict để truy xuất, (droptable và panel trong vẽ hình)"""
    return {(s["stream"], s["classifier"], s["condition"]): s
            for s in summary if s["equalize"] == equalize}


def _names(table, idx):
    """Lấy danh sách tên không trùng lặp từ khóa các dict table"""
    return list(dict.fromkeys(k[idx] for k in table))


def drop_table(summary, equalize=True):
    """Bảng accuracy sạch và độ sụt (điểm %) của từng tổ hợp, dạng Markdown để dán vào báo cáo."""
    table = _pick(summary, equalize)
    conds = [c for c in CONDITION_LABELS if c != "clean"]
    lines = ["| Luồng | Bộ phân lớp | Sạch | "
             + " | ".join(f"Sụt: {CONDITION_LABELS[c]}" for c in conds) + " |",
             "|---" * (len(conds) + 3) + "|"]
    for clf in _names(table, 1):
        for s in _names(table, 0):
            if (s, clf, "clean") not in table:
                continue
            clean = table[(s, clf, "clean")]
            cells = [f"{clean['acc_mean']:.1%} ± {clean['acc_std']:.1%}"]
            cells += [f"{100 * table[(s, clf, c)]['drop_mean']:.1f} ± "
                      f"{100 * table[(s, clf, c)]['drop_std']:.1f}" for c in conds]
            lines.append(f"| {s} | {clf} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ===========================================================================
# 3. Hình cho báo cáo (mỗi bộ phân lớp một ô, màu cố định theo luồng)
# ===========================================================================

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # luồng theo thứ tự xuất hiện
MARKERS = ["o", "s", "^", "D"]                                  # mã hoá phụ, không chỉ dựa vào màu


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _clipped_err(means, stds):
    """Thanh sai số ±1 std nhưng không vượt khỏi [0, 1]."""
    m, sd = np.asarray(means), np.asarray(stds)
    return np.vstack([np.minimum(sd, m), np.minimum(sd, 1 - m)])


def _style(ax, chance):
    ax.axhline(chance, color="#9c9c9c", linestyle="--", linewidth=1)
    ax.text(1.01, chance, "đoán\nbừa", transform=ax.get_yaxis_transform(),
            va="center", fontsize=8, color="#555555")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _panels(summary, equalize):
    plt = _plt()
    table = _pick(summary, equalize)
    clfs, streams = _names(table, 1), _names(table, 0)
    fig, axes = plt.subplots(1, len(clfs), figsize=(5.2 * len(clfs), 4.2), sharey=True, squeeze=False)
    return plt, table, clfs, streams, fig, axes[0]


def _finish(plt, fig, axes, path):
    axes[0].set_ylabel("Accuracy trên ảnh kiểm thử")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(labels),
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_accuracy_vs_ratio(summary, path, equalize=True, chance=1 / 40):
    """Accuracy theo tỉ lệ che ngẫu nhiên 0-30%; mỗi luồng một đường, thanh sai số = 1 std qua các fold."""
    plt, table, clfs, streams, fig, axes = _panels(summary, equalize)
    conds = ["clean"] + [f"random_{int(round(r * 100))}" for r in RANDOM_RATIOS]
    xs = np.array([0] + [int(round(r * 100)) for r in RANDOM_RATIOS], dtype=float)
    for ax, clf in zip(axes, clfs):
        for j, s in enumerate(streams):
            if (s, clf, "clean") not in table:
                continue
            offset = (j - (len(streams) - 1) / 2) * 0.5     # lệch nhẹ để thanh sai số không chồng nhau
            m = [table[(s, clf, c)]["acc_mean"] for c in conds]
            sd = [table[(s, clf, c)]["acc_std"] for c in conds]
            ax.errorbar(xs + offset, m, yerr=_clipped_err(m, sd), label=s,
                        color=SERIES_COLORS[j % 4], marker=MARKERS[j % 4], markersize=6, linewidth=2,
                        capsize=3, markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(xs, [f"{int(v)}%" for v in xs])
        ax.set_xlabel("Tỉ lệ diện tích ảnh bị che")
        ax.set_title(clf, fontsize=10)
        _style(ax, chance)
    _finish(plt, fig, axes, path)


def plot_occluder_bars(summary, path, equalize=True, chance=1 / 40):
    """Biểu đồ cột sạch / kính râm / khẩu trang; mỗi nhóm một cột cho từng luồng."""
    plt, table, clfs, streams, fig, axes = _panels(summary, equalize)
    conds = ["clean", "eyes", "lower"]
    width = 0.8 / len(streams)
    for ax, clf in zip(axes, clfs):
        for j, s in enumerate(streams):
            if (s, clf, "clean") not in table:
                continue
            pos = np.arange(len(conds)) - 0.4 + width * (j + 0.5)
            m = [table[(s, clf, c)]["acc_mean"] for c in conds]
            sd = [table[(s, clf, c)]["acc_std"] for c in conds]
            ax.bar(pos, m, width, yerr=_clipped_err(m, sd), capsize=2, label=s,
                   color=SERIES_COLORS[j % 4], edgecolor="white", linewidth=2,
                   error_kw=dict(ecolor="#555555", elinewidth=1))
        ax.set_xticks(np.arange(len(conds)), [CONDITION_LABELS[c] for c in conds])
        ax.set_title(clf, fontsize=10)
        _style(ax, chance)
    _finish(plt, fig, axes, path)


def plot_band_check(raw_images, path):
    """Khuôn mặt trung bình của cả tập, kẻ vị trí dải kính râm và khẩu trang để chỉnh EYE_BAND / LOWER_START."""
    plt = _plt()
    mean = np.mean([np.asarray(im, dtype=np.float64) for im in raw_images], axis=0)
    h, w = mean.shape[:2]
    fig, ax = plt.subplots(figsize=(2.6, 3.2))
    ax.imshow(mean, cmap="gray")
    for yv, color, label in [(EYE_BAND[0] * h, "#f47230", "kính"), (EYE_BAND[1] * h, "#f47230", None),
                             (LOWER_START * h, "#257de0", "khẩu trang")]:
        ax.axhline(yv - 0.5, color=color, linewidth=1.5)
        if label:
            ax.text(w + 1, yv, label, va="center", fontsize=8, color=color)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_examples(raw_images, path, idx=(0,), fill="black", size=DEFAULT_SIZE, equalize=True):
    """Vài khuôn mặt dưới mọi kiểu che, SAU tiền xử lý (đúng thứ luồng đặc trưng nhìn thấy)."""
    plt = _plt()
    conds = make_conditions(fill=fill)
    idx = list(idx)
    fig, axes = plt.subplots(len(idx), len(conds), figsize=(1.6 * len(conds), 2.0 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        for c, (name, corrupt) in enumerate(conds.items()):
            ax = axes[r, c]
            ax.imshow(preprocess_image(corrupt(raw_images[i], i), size, equalize), cmap="gray", vmin=0, vmax=255)
            if r == 0:
                ax.set_title(CONDITION_LABELS.get(name, name), fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ===========================================================================
# 4. Cách dùng (chép vào notebook hoặc script chạy thí nghiệm)
# ===========================================================================
#
#   from <package>.evaluation import (stratified_kfold, PCAStream, LBPStream,
#                                     LDAStream, LBPPCAStream)
#   from <package> import occlusion as occ
#
#   raw_images, y = ...                         # ảnh ORL GỐC (chưa tiền xử lý) và nhãn 0..39
#   folds = stratified_kfold(y, n_splits=5, seed=0)   # đúng folds của phần đánh giá chính
#
#   make_knn = ...                              # đúng make_classifier nhóm dùng với cross_validate
#   make_knn_chi2 = ...                         # k-NN metric="chi2" cho luồng LBP
#   make_svm = ...                              # SVM tuyến tính
#
#   combos = {
#       ("LBP", "k-NN"):            (lambda: LBPStream(),    make_knn_chi2),
#       ("PCA", "k-NN"):            (lambda: PCAStream(50),  make_knn),
#       ("LDA", "k-NN"):            (lambda: LDAStream(),    make_knn),
#       ("LBP + PCA", "k-NN"):      (lambda: LBPPCAStream(), make_knn),
#       ("LBP", "SVM tuyến tính"):  (lambda: LBPStream(),    make_svm),
#       ... (tương tự cho 3 luồng còn lại)
#   }
#
#   occ.plot_band_check(raw_images, "figures/occlusion_band_check.png")
#   occ.plot_examples(raw_images, "figures/occlusion_examples.png", idx=(0, 57, 123))
#   rows = occ.run_experiment(combos, raw_images, y, folds, out_csv="results/occlusion_rows.csv")
#   summ = occ.summarize(rows, out_csv="results/occlusion_summary.csv")
#   occ.plot_accuracy_vs_ratio(summ, "figures/occlusion_random.png")
#   occ.plot_occluder_bars(summ, "figures/occlusion_glasses_mask.png")
#   print(occ.drop_table(summ, equalize=True))
#   print(occ.drop_table(summ, equalize=False))