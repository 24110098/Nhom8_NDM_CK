"""Huấn luyện và lưu mô hình cho web app.

Chạy MỘT LẦN từ thư mục gốc dự án, trước khi mở app:
    python app/train_models.py
Cần outputs/tables/04_sieu_tham_so.csv (notebook 04 tạo; đã có sẵn trong repo).
Kết quả: models/bank.pkl (khoảng vài chục MB), models/facefind.pkl (bộ tìm khuôn mặt) và,
nếu đã cài torch + facenet-pytorch, models/facenet_orl_pad.npz (embedding FaceNet, dùng chung với notebook 09).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import services  # noqa: E402


def main():
    print("Đang huấn luyện PCA, Fisherfaces, LBP + PCA trên gallery...")
    if services.FACENET in services.STREAMS:
        print("Có torch + facenet-pytorch: tính thêm embedding FaceNet (luồng v), lưu models/facenet_orl_pad.npz")
    else:
        print("Chưa cài torch / facenet-pytorch: app chạy với 4 luồng, không có FaceNet (xem README, mục Cài đặt)")
    bank = services.build_bank()
    path = services.save_bank(bank)
    print(f"Gallery: {len(bank.y_train)} ảnh, ảnh giữ lại: {len(bank.y_test)} ảnh")
    print("Kết quả trên ảnh giữ lại, với siêu tham số validation đã chọn (notebook 04, fold 0):")
    for clf in services.CLASSIFIERS:
        tuned = services.tuned(bank, clf)
        for stream in services.STREAMS:
            p = services.default_params(tuned, stream)
            acc, f1 = services.holdout_scores(tuned, stream, p["k_dim"], p["k"], clf)
            print(f"  {services.STREAM_NAMES[stream]:<32} + {clf:<14} {p['text']:<32} "
                  f"accuracy = {acc:.4f}, F1 macro = {f1:.4f}")
    print(f"Đã lưu {path} ({path.stat().st_size / 1e6:.1f} MB)")
    try:
        import facefind
        ff_path = path.parent / "facefind.pkl"
        if ff_path.exists():
            ff_path.unlink()                         # gallery mới -> học lại bộ tìm khuôn mặt
        print("Đang học bộ tìm khuôn mặt (LDA mặt / không phải mặt trên LBP, eigenface nhỏ)...")
        finder = facefind.load_or_train(bank, ff_path)
        if finder.lda is None:
            print("  Không có scikit-image: app sẽ chỉ dùng Haar (nếu có) và eigenface để tìm mặt.")
        print(f"Đã lưu {ff_path} ({finder.seconds:.1f} s)")
    except Exception as e:                           # không chặn việc lưu bank
        print(f"Bỏ qua bộ tìm khuôn mặt: {e}")


if __name__ == "__main__":
    main()