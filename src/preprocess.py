"""Tiền xử lý ảnh: chuyển xám, cân bằng histogram, chuẩn hoá kích thước.

Quy ước: ảnh là mảng NumPy (H, W) kiểu uint8. Kích thước ghi theo (cao, rộng).
"""
import numpy as np
from PIL import Image

# Kích thước chuẩn của ORL: cao 112, rộng 92.
DEFAULT_SIZE = (112, 92)


def to_gray(img):
    """Chuyển ảnh màu (H, W, 3) sang xám theo độ chói: Y = 0.299R + 0.587G + 0.114B.

    Ảnh đã là xám (H, W) thì trả về nguyên vẹn.
    """
    img = np.asarray(img)
    if img.ndim == 2:
        return img.astype(np.uint8)
    # Đổi sang float trước khi nhân để tránh tràn số của uint8.
    rgb = img[..., :3].astype(np.float64)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def equalize_hist(img):
    """Cân bằng histogram (tự cài).

    Ý tưởng: ánh xạ mức xám k sang s_k sao cho hàm phân phối tích luỹ (CDF)
    của ảnh mới gần tuyến tính, tức các mức xám được dùng đều hơn.

        s_k = round( (cdf(k) - cdf_min) / (H*W - cdf_min) * 255 )

    trong đó cdf_min là giá trị CDF tại mức xám nhỏ nhất có xuất hiện trong ảnh.
    """
    img = np.asarray(img, dtype=np.uint8)
    hist = np.bincount(img.ravel(), minlength=256)   # số pixel của từng mức xám
    cdf = np.cumsum(hist)                            # tổng tích luỹ
    cdf_min = cdf[cdf > 0][0]
    denom = img.size - cdf_min
    if denom == 0:
        # Ảnh chỉ có một mức xám: không có gì để cân bằng.
        return img.copy()
    lut = np.round((cdf - cdf_min) / denom * 255.0)  # bảng tra 256 phần tử
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[img]


def resize(img, size=DEFAULT_SIZE):
    """Đưa ảnh về kích thước (cao, rộng) bằng nội suy song tuyến tính.

    Lưu ý: Pillow nhận (rộng, cao) còn NumPy lưu (cao, rộng), nên phải đảo thứ tự.
    """
    h, w = size
    if img.shape == (h, w):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), dtype=np.uint8)


def preprocess_image(img, size=DEFAULT_SIZE, equalize=True):
    """Chuỗi tiền xử lý cho MỘT ảnh: xám -> resize -> cân bằng histogram."""
    out = to_gray(img)
    out = resize(out, size)
    if equalize:
        out = equalize_hist(out)
    return out


def preprocess_dataset(images, size=DEFAULT_SIZE, equalize=True):
    """Tiền xử lý cả tập ảnh. Trả về mảng uint8 (N, H, W)."""
    return np.stack([preprocess_image(im, size, equalize) for im in images])


def flatten_images(images):
    """Duỗi ảnh (N, H, W) thành ma trận (N, H*W) kiểu float trong [0, 1].

    Dùng cho luồng PCA/LDA trên pixel.
    """
    images = np.asarray(images)
    return images.reshape(len(images), -1).astype(np.float64) / 255.0


# ---------------------------------------------------------------------------
# KHUNG ĐỂ NHÓM TỰ HOÀN THIỆN (chỉ cần nếu tự thu thập ảnh)
# ---------------------------------------------------------------------------
def _bilinear_sample(img, src_x, src_y):
    """Lấy mẫu ảnh tại các tọa độ thực (src_x, src_y) bằng nội suy song tuyến tính.

    Tọa độ nằm ngoài ảnh được kẹp về mép, tức lặp lại pixel ở biên
    (tránh các góc đen làm thành đặc trưng giả).
    """
    h, w = img.shape[:2]
    x = np.clip(src_x, 0, w - 1)
    y = np.clip(src_y, 0, h - 1)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0                      # trọng số theo chiều ngang, trong [0, 1)
    wy = y - y0                      # trọng số theo chiều dọc
    if img.ndim == 3:                # ảnh màu: phát rộng trọng số cho mọi kênh
        wx, wy = wx[..., None], wy[..., None]

    f = img.astype(np.float64)
    top = f[y0, x0] * (1 - wx) + f[y0, x1] * wx       # nội suy hàng trên
    bottom = f[y1, x0] * (1 - wx) + f[y1, x1] * wx    # nội suy hàng dưới
    out = top * (1 - wy) + bottom * wy                # nội suy giữa hai hàng
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def align_face(img, left_eye, right_eye, size=DEFAULT_SIZE, desired_left_eye=(0.30, 0.38)):
    """Căn chỉnh khuôn mặt theo vị trí hai mắt.

    Tham số:
        img: ảnh đầu vào dạng mảng NumPy (H, W) hoặc (H, W, 3).
        left_eye: tọa độ (x, y) của mắt trái trong ảnh (bên trái khung hình).
        right_eye: tọa độ (x, y) của mắt phải trong ảnh (bên phải khung hình).
        size: kích thước đầu ra (cao, rộng), mặc định (112, 92).
        desired_left_eye: vị trí tương đối (tỷ lệ rộng, tỷ lệ cao) mong muốn
                          của mắt trái trên ảnh chuẩn (mắt phải đối xứng qua trục dọc).

    Trả về:
        Ảnh uint8 kích thước `size`, cùng số kênh với `img`, trong đó hai mắt
        nằm ngang tại (x_l*rộng, y*cao) và ((1-x_l)*rộng, y*cao).

    ORL đã được cắt sẵn nên KHÔNG cần hàm này. Nếu nhóm tự thu ảnh:
      1. Phát hiện mặt và hai mắt (ví dụ Haar cascade của OpenCV).
      2. Tính góc nghiêng: theta = arctan2(y_phai - y_trai, x_phai - x_trai).
      3. Xoay ảnh quanh trung điểm hai mắt một góc -theta.
      4. Co giãn để khoảng cách hai mắt bằng một hằng số, rồi cắt về `size`.

    Cách cài: dùng ánh xạ NGƯỢC. Với mỗi pixel của ảnh ra, tính điểm tương ứng
    trên ảnh gốc rồi nội suy, nên ảnh ra không có lỗ trống và bước cắt về
    `size` diễn ra luôn trong cùng một phép tính.
    """
    img = np.asarray(img)
    out_h, out_w = size
    lx, ly = map(float, left_eye)
    rx, ry = map(float, right_eye)

    # Góc nghiêng và khoảng cách thật giữa hai mắt.
    dx, dy = rx - lx, ry - ly
    dist = np.hypot(dx, dy)
    if dist < 1e-6:
        raise ValueError("Hai mắt trùng nhau, không căn chỉnh được.")
    theta = np.arctan2(dy, dx)

    # Khoảng cách mong muốn trên ảnh ra: từ x_l đến 1 - x_l (đối xứng).
    desired_dist = (1.0 - 2.0 * desired_left_eye[0]) * out_w
    if desired_dist <= 0:
        raise ValueError("desired_left_eye[0] phải nhỏ hơn 0.5.")
    scale = desired_dist / dist

    # Trung điểm hai mắt trên ảnh gốc (cx, cy) và vị trí đích của nó (tx, ty).
    cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
    tx, ty = 0.5 * out_w, desired_left_eye[1] * out_h

    # Ánh xạ ngược: điểm ra p -> điểm gốc  c + (1/scale) * R(theta) * (p - t).
    # R(theta) quay trục ngang của ảnh ra về đúng hướng đường nối hai mắt gốc.
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    u = (xs - tx) / scale
    v = (ys - ty) / scale
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    src_x = cx + cos_t * u - sin_t * v
    src_y = cy + sin_t * u + cos_t * v

    return _bilinear_sample(img, src_x, src_y)