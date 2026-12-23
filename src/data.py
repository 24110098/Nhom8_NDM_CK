"""Đọc tập dữ liệu ORL/AT&T.

Cấu trúc thư mục mong đợi:
    data/orl/s1/1.pgm ... 10.pgm
    ...
    data/orl/s40/1.pgm ... 10.pgm

Đọc file ảnh không phải là phần tính toán lõi nên được dùng Pillow.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def load_orl(root="data/orl"):
    """Đọc toàn bộ ảnh ORL.

    Trả về
    -------
    images : ndarray uint8, kích thước (N, H, W) = (400, 112, 92)
    labels : ndarray int, kích thước (N,), giá trị 0..39 (người s1 -> nhãn 0)
    paths  : list[str], đường dẫn từng ảnh (tiện cho việc hiển thị / gỡ lỗi)
    """
    #kiểm tra thư mục gốc
    root = Path(root)       #chuyển chuỗi đường dẫn root thành đối tượng Path
    if not root.is_dir():   #kiểm tra đường dẫn root có tồn tại 
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root.resolve()}") #trả về đường dẫn tuyệt đối, không quan tâm thư mục, gọi thẳng ổ c

    # Lấy và sắp xếp danh sách thư mục người dùng (1-40)
    # Sắp xếp theo SỐ (s2 trước s10), không theo chuỗi, để nhãn ổn định.
    """Duyệt qua các thư mục con của root chỉ lấy những thư mục tồn tại 
        và phần tên từ ký tự thứ 2 trở đi (vd: s1 -> 1) -> d=1
       Sắp xếp theo key=lambda d với d đc ép từ str ->int"""
    subject_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and d.name[1:].isdigit()),
        key=lambda d: int(d.name[1:]),
    )
    images, labels, paths = [], [], []
    for label, subject_dir in enumerate(subject_dirs): #tự động gán 0-39 tương ứng 1-40
        files = sorted(subject_dir.glob("*.pgm"), key=lambda f: int(f.stem)) #tìm all ảnh .pgm bỏ đuôi, xếp theo int(tên)
        for f in files:  #chuyển ảnh sang số và lưu vào danh sách
            # convert("L") bảo đảm ảnh là xám 8 bit kể cả khi file nguồn là ảnh màu.
            #mở ảnh -> ép ảnh (điểm ảnh 0->255: cùng kênh màu)-> ép array 2c 112x92 uint8 
            #lưu ảnh, nhãn, đường dẫn file dạng chuỗi tương ứng
            images.append(np.asarray(Image.open(f).convert("L"), dtype=np.uint8))  
            labels.append(label)
            paths.append(str(f))
    return np.stack(images), np.asarray(labels), paths
