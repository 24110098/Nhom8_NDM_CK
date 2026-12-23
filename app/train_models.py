"""Huấn luyện và lưu mô hình cho web app.

Chạy MỘT LẦN từ thư mục gốc dự án, trước khi mở app:
    python app/train_models.py
Kết quả: models/bank.pkl (khoảng vài chục MB) và models/facefind.pkl (bộ tìm khuôn mặt).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import services  # noqa: E402


def main():
    print("Đang huấn luyện PCA, Fisherfaces, LBP + PCA trên gallery...")
    bank = services.build_bank()
    path = services.save_bank(bank)
    print(f"Gallery: {len(bank.y_train)} ảnh, ảnh giữ lại: {len(bank.y_test)} ảnh")
    for stream in services.STREAMS:
        acc, f1 = services.holdout_scores(bank, stream)
        print(f"  {services.STREAM_NAMES[stream]:<28} {bank.gallery[stream].shape[1]:>5} chiều | "
              f"1-NN trên ảnh giữ lại: accuracy = {acc:.4f}, F1 macro = {f1:.4f}")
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
