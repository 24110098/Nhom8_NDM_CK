"""Chọn siêu tham số bằng tập validation (nested cross-validation).

Vì sao cần: nếu thử nhiều giá trị rồi báo cáo giá trị cho accuracy TEST cao nhất, con số đó lạc quan,
vì tập test đã được dùng để chọn. Ở đây mỗi fold ngoài chia ba phần:

    fold ngoài (80 ảnh)   : TEST, chỉ dùng MỘT lần, sau khi đã chọn xong siêu tham số
    320 ảnh còn lại       : chia tiếp thành 4 fold trong, mỗi lần 240 ảnh TRAIN + 80 ảnh VALIDATION
                            (với ORL: mỗi người 6 train + 2 validation + 2 test)

Hai việc tách thành hai hàm:
    1. choose_params: với từng bộ siêu tham số, fit trên TRAIN, đo accuracy trên VALIDATION, lấy trung bình
       4 fold trong, rồi chọn bộ cao nhất. Hàm chỉ nhận chỉ số 320 ảnh train + validation, không nhận chỉ số test.
    2. cross_validate_chosen: fit lại với bộ đã chọn trên cả 320 ảnh, đo một lần trên TEST.

Mọi phép fit (PCA, LDA, chuẩn hoá của SVM) chỉ thấy phần huấn luyện tương ứng.

Notebook 04 làm việc 1 cho mọi luồng × bộ phân lớp và lưu bằng save_params;
notebook 05, notebook 07 và app đọc lại bằng load_params.
"""
import csv
from itertools import product
from pathlib import Path

import numpy as np

from . import metrics
from .evaluation import cross_validate, stratified_kfold


# ------------------------------ Chọn trên validation -----------------------
def expand_grid(grid):
    """{"a": [1, 2], "b": [3]} -> [{"a": 1, "b": 3}, {"a": 2, "b": 3}], giữ thứ tự khai báo."""
    names = list(grid)
    return [dict(zip(names, values)) for values in product(*grid.values())]


def inner_folds(y, train_idx, n_splits=4, seed=0):
    """Chia tiếp phần huấn luyện của một fold ngoài thành train / validation (phân tầng).

    Trả về list (train, val), là chỉ số trên TOÀN BỘ dữ liệu và luôn nằm trong train_idx.
    """
    train_idx = np.asarray(train_idx)
    inner = stratified_kfold(np.asarray(y)[train_idx], n_splits=n_splits, seed=seed)
    return [(train_idx[tr], train_idx[va]) for tr, va in inner]


def validation_scores(stream_cls, stream_params, clf_cls, clf_params, images, y, inner):
    """Accuracy validation trung bình của từng ứng viên. Trả về mảng (len(stream_params), len(clf_params)).

    Với mỗi bộ tham số của luồng chỉ fit luồng một lần mỗi fold trong, rồi thử mọi bộ phân lớp trên đó.
    """
    scores = np.zeros((len(stream_params), len(clf_params)))
    for tr, va in inner:
        for i, sp in enumerate(stream_params):
            stream = stream_cls(**sp).fit(images[tr], y[tr])
            F_tr, F_va = stream.transform(images[tr]), stream.transform(images[va])
            for j, cp in enumerate(clf_params):
                pred = clf_cls(**cp).fit(F_tr, y[tr]).predict(F_va)
                scores[i, j] += metrics.accuracy(y[va], pred)
    return scores / len(inner)


def choose_params(stream_cls, stream_grid, clf_cls, clf_grid, images, y, train_idx, n_inner=4, seed=0):
    """Chọn siêu tham số cho MỘT luồng + MỘT bộ phân lớp trên MỘT fold ngoài, chỉ dùng ảnh trong train_idx.

    stream_grid, clf_grid : tên tham số -> list giá trị cần thử, ví dụ {"n_components": [30, 50]}, {"lr": [0.1, 1.0]}.
    Hoà điểm validation thì lấy ứng viên khai báo trước, nên hãy xếp giá trị đơn giản hơn lên đầu
    (ít chiều trước, k nhỏ trước).

    Trả về dict: "stream" và "clf" (tham số được chọn), "val_accuracy" (accuracy validation của bộ đó),
    "val_scores" (accuracy validation của mọi ứng viên).
    """
    y = np.asarray(y)
    sps, cps = expand_grid(stream_grid), expand_grid(clf_grid)
    scores = validation_scores(stream_cls, sps, clf_cls, cps, images, y, inner_folds(y, train_idx, n_inner, seed))
    # round: hai ứng viên đúng bằng nhau số ảnh phải được coi là hoà, không lệch vì sai số dấu phẩy động
    i, j = np.unravel_index(int(np.argmax(np.round(scores, 10))), scores.shape)
    return {"stream": sps[i], "clf": cps[j], "val_accuracy": float(scores[i, j]), "val_scores": scores}


def choose_all(tasks, images, y, folds, workers=6, threads=2):
    """choose_params cho mọi tổ hợp × mọi fold ngoài, chạy song song; kết quả giống hệt chạy tuần tự.

    tasks : tên -> (stream_cls, stream_grid, clf_cls, clf_grid)
    Trả về tên -> list kết quả của choose_params theo đúng thứ tự folds.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in names}
    os.environ.update({k: str(threads) for k in names})     # tiến trình con đọc lúc nạp NumPy: tránh tranh nhau CPU
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {name: [pool.submit(choose_params, *spec, images, y, train_idx) for train_idx, _ in folds]
                    for name, spec in tasks.items()}
            return {name: [job.result() for job in per_fold] for name, per_fold in jobs.items()}
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# ------------------------------ Đo trên test -------------------------------
def cross_validate_chosen(stream_cls, clf_cls, chosen, images, y, folds):
    """Giống evaluation.cross_validate, nhưng fold thứ i dùng bộ siêu tham số chosen[i] (kết quả của choose_params)."""
    if len(chosen) != len(folds):
        raise ValueError(f"Cần một bộ siêu tham số cho mỗi fold: có {len(chosen)} bộ, {len(folds)} fold")
    parts = [cross_validate(lambda: stream_cls(**c["stream"]), lambda: clf_cls(**c["clf"]), images, y, [fold])
             for c, fold in zip(chosen, folds)]
    accs, f1s = [p["accuracy_mean"] for p in parts], [p["f1_macro_mean"] for p in parts]
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "f1_macro_mean": float(np.mean(f1s)), "f1_macro_std": float(np.std(f1s)),
            "fold_accuracies": accs, "confusion_matrix": sum(p["confusion_matrix"] for p in parts)}


# ------------------------------ Lưu / đọc bảng tham số ----------------------
# Tên tham số -> cách đọc lại từ chữ trong CSV. Lưới LBP (3, 3) được ghi là "3x3" cho dễ đọc.
_STREAM_PARAMS = {"grid": lambda s: tuple(int(v) for v in s.split("x")), "n_pca": int, "n_components": int}
_CLF_PARAMS = {"k": int, "metric": str, "lr": float}


def describe(chosen):
    """Viết một bộ siêu tham số thành chữ: 'lưới 5×5, 100 chiều, k = 1' hoặc 'n_pca 50, 39 hướng, lr = 1'."""
    p, parts = {**chosen["stream"], **chosen["clf"]}, []
    if "grid" in p:
        parts.append("lưới {}×{}".format(*p["grid"]))
    if "n_pca" in p:
        parts.append(f"n_pca {p['n_pca']}")
    if "n_components" in p:
        parts.append(f"{p['n_components']} {'hướng' if 'n_pca' in p else 'chiều'}")
    return ", ".join(parts + [f"k = {p['k']}" if "k" in p else f"lr = {p['lr']:g}"])


def save_params(path, chosen):
    """Lưu kết quả choose_all: chosen là dict (luồng, bộ phân lớp) -> list theo fold. Mỗi dòng CSV là một fold."""
    cols = ["luong", "bo_phan_lop", "fold", *_STREAM_PARAMS, *_CLF_PARAMS, "acc_validation"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for (stream, clf), per_fold in chosen.items():
            for i, c in enumerate(per_fold):
                row = {**c["stream"], **c["clf"]}
                if "grid" in row:
                    row["grid"] = "x".join(str(v) for v in row["grid"])
                w.writerow({"luong": stream, "bo_phan_lop": clf, "fold": i, **row,
                            "acc_validation": round(c["val_accuracy"], 6)})


def load_params(path):
    """Đọc file của save_params. Trả về (luồng, bộ phân lớp) -> list theo fold: {"stream", "clf", "val_accuracy"}."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path.name}: chạy notebooks/04_chon_sieu_tham_so.ipynb trước")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["fold"]))

    def read(row, spec):
        return {name: parse(row[name]) for name, parse in spec.items() if row[name]}       # ô trống: luồng không có tham số đó

    out = {}
    for r in rows:
        out.setdefault((r["luong"], r["bo_phan_lop"]), []).append(
            {"stream": read(r, _STREAM_PARAMS), "clf": read(r, _CLF_PARAMS), "val_accuracy": float(r["acc_validation"])})
    return out
