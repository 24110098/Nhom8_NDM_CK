"""Local Binary Patterns (LBP) tự cài: bản cơ bản, bản uniform, histogram theo lưới ô.

Dùng lân cận 3x3 (P = 8 láng giềng, bán kính R = 1, không nội suy).
"""
import numpy as np

# Độ lệch (dy, dx) của 8 láng giềng, ĐI THEO VÒNG TRÒN theo chiều kim đồng hồ,
# bắt đầu từ góc trên-trái. Láng giềng thứ p đóng góp bit 2^p. 
# Thứ tự vòng tròn là bắt buộc: khái niệm "uniform" đếm số lần chuyển bit
# giữa các láng giềng KỀ NHAU trên vòng.
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

N_BINS_BASIC = 256
N_BINS_UNIFORM = 59   # 58 mẫu uniform + 1 bin chung cho mọi mẫu không uniform
N_BINS_RIU2 = 10      # P + 2: số bit 1 (0..8) của mẫu uniform + 1 bin chung cho mẫu không uniform
 

def lbp_basic(img):
    """Tính mã LBP cơ bản cho mọi pixel bên trong ảnh.

    LBP(x_c) = sum_{p=0}^{7} s(g_p - g_c) * 2^p,  với s(z) = 1 nếu z >= 0, ngược lại 0.

    Tham số: img (H, W) uint8.
    Trả về : mã LBP (H-2, W-2) uint8 (bỏ viền 1 pixel vì thiếu láng giềng).
    """
    img = np.asarray(img)
    H, W = img.shape
    center = img[1:H - 1, 1:W - 1]
    codes = np.zeros(center.shape, dtype=np.uint8)
    for p, (dy, dx) in enumerate(NEIGHBOR_OFFSETS):
        # Ảnh láng giềng thứ p = ảnh gốc dịch đi (dy, dx), cùng kích thước với center.
        neighbor = img[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        # So sánh trực tiếp bằng >= (KHÔNG trừ hai mảng uint8 vì sẽ tràn số).
        codes |= (neighbor >= center).astype(np.uint8) << p
    return codes


def count_transitions(code, P=8):
    """Số lần chuyển 0<->1 trong chuỗi P bit xét theo VÒNG TRÒN."""
    bits = [(code >> p) & 1 for p in range(P)]
    return sum(bits[p] != bits[(p + 1) % P] for p in range(P))


def uniform_table(P=8):
    """Bảng tra 2^P phần tử: mã LBP cơ bản -> nhãn uniform.

    Mẫu uniform (tối đa 2 lần chuyển bit) nhận nhãn riêng 0..57 theo thứ tự mã tăng dần.
    Mọi mẫu còn lại nhận chung nhãn 58.
    Với P = 8 có P*(P-1) + 2 = 58 mẫu uniform.
    """
    table = np.zeros(2 ** P, dtype=np.uint8)
    next_label = 0
    n_uniform = P * (P - 1) + 2
    for code in range(2 ** P):
        if count_transitions(code, P) <= 2:
            table[code] = next_label
            next_label += 1
        else:
            table[code] = n_uniform
    assert next_label == n_uniform
    return table


_UNIFORM_TABLE = uniform_table()


def lbp_uniform(img):
    """Ảnh nhãn LBP uniform (giá trị 0..58), kích thước (H-2, W-2)."""
    return _UNIFORM_TABLE[lbp_basic(img)]


def riu2_table(P=8):
    """Bảng tra 2^P phần tử: mã LBP cơ bản -> nhãn riu2 (uniform bất biến xoay).

    - Mẫu uniform (tối đa 2 lần chuyển bit trên vòng tròn): nhãn = số bit 1 trong mã, 0..P.
      Xoay ảnh chỉ làm chuỗi bit dịch vòng, KHÔNG đổi số bit 1, nên nhãn bất biến khi xoay.
    - Mẫu không uniform: nhãn chung P + 1.
    Với P = 8 có đúng P + 2 = 10 nhãn.
    """
    table = np.empty(2 ** P, dtype=np.uint8)
    for code in range(2 ** P):
        if count_transitions(code, P) <= 2:
            table[code] = bin(code).count("1")
        else:
            table[code] = P + 1
    return table


_RIU2_TABLE = riu2_table()


def lbp_riu2(img):
    """LBP uniform bất biến xoay (riu2): chỉ còn P + 2 = 10 nhãn.

    Tra bảng riu2_table() trên mã LBP cơ bản: cùng cách làm với lbp_uniform.
    Trả về ảnh nhãn (H-2, W-2) uint8, giá trị trong 0..9.
    So sánh số chiều và accuracy của 3 biến thể (256, 59, 10 bin) trong báo cáo.
    """
    return _RIU2_TABLE[lbp_basic(img)]


def grid_histogram(codes, grid=(7, 7), n_bins=N_BINS_UNIFORM):
    """Chia ảnh mã LBP thành lưới ô, tính histogram từng ô rồi nối lại.

    Tham số
    -------
    codes  : ảnh mã LBP (h, w), giá trị nguyên trong [0, n_bins).
    grid   : (số ô theo chiều dọc, số ô theo chiều ngang).
    n_bins : số bin của histogram mỗi ô (256 cho bản cơ bản, 59 cho uniform).

    Trả về vector dài grid[0] * grid[1] * n_bins. Mỗi histogram con được chuẩn hoá
    L1 (tổng bằng 1) để các ô có diện tích khác nhau đóng góp ngang nhau.
    """
    h, w = codes.shape
    gy, gx = grid
    # Biên các ô: chia đều, ô cuối tự nhận phần dư.
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    feats = []
    for i in range(gy):
        for j in range(gx):
            cell = codes[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            hist = np.bincount(cell.ravel(), minlength=n_bins).astype(np.float64)
            hist /= max(hist.sum(), 1.0)
            feats.append(hist)
    return np.concatenate(feats)


def lbp_features(images, grid=(7, 7), variant="uniform"):
    """Trích đặc trưng LBP cho cả tập ảnh.

    variant = "uniform": 59 bin/ô  -> lưới 7x7 cho 2891 chiều.
    variant = "basic"  : 256 bin/ô -> lưới 7x7 cho 12544 chiều.
    variant = "riu2"   : 10 bin/ô  -> lưới 7x7 cho 490 chiều (bất biến xoay).
    Trả về ma trận (N, số_chiều).
    """
    if variant == "uniform":
        coder, n_bins = lbp_uniform, N_BINS_UNIFORM
    elif variant == "basic":
        coder, n_bins = lbp_basic, N_BINS_BASIC
    elif variant == "riu2":
        coder, n_bins = lbp_riu2, N_BINS_RIU2
    else:
        raise ValueError("variant phải là 'uniform', 'basic' hoặc 'riu2'")
    return np.stack([grid_histogram(coder(im), grid, n_bins) for im in images])
