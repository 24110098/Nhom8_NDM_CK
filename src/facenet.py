"""FaceNet đã huấn luyện sẵn, dùng làm bộ trích đặc trưng (luồng v, phần nâng cao 4.1).

Khác phần còn lại của src/: đây là mô hình PRETRAINED nên được dùng thư viện (torch,
facenet-pytorch). Hai thư viện này chỉ được import bên trong fit()/transform(), 
nên `import src.evaluation` không đòi phải cài torch.
"""
import hashlib
import os
import pickle
import time
from pathlib import Path

import numpy as np

from .preprocess import resize


# File trọng số VGGFace2 chính thức của facenet-pytorch (bản phát hành v2.2.9) và mã SHA-256 của nó.
VGGFACE2_FILE = "20180402-114759-vggface2.pt"
VGGFACE2_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
VGGFACE2_CLASSES = 8631


def _load_net():
    """InceptionResnetV1 với trọng số VGGFace2, ở chế độ eval.

    Thường thư viện tự tải và nạp file. Từ torch 2.6, torch.load mặc định weights_only=True nên
    một số bản torch không đọc được file trọng số lưu theo định dạng cũ (UnpicklingError). Khi đó
    nạp tay với weights_only=False, nhưng CHỈ sau khi kiểm tra SHA-256 khớp file chính thức
    (weights_only=False chạy pickle, chỉ an toàn với file đã xác minh)."""
    import torch
    from facenet_pytorch import InceptionResnetV1
    try:
        return InceptionResnetV1(pretrained="vggface2").eval()
    except pickle.UnpicklingError:
        from facenet_pytorch.models.inception_resnet_v1 import get_torch_home
        path = Path(get_torch_home()) / "checkpoints" / VGGFACE2_FILE
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != VGGFACE2_SHA256:
            raise RuntimeError(f"File trọng số {path} không khớp SHA-256 của bản chính thức: "
                               "xoá file rồi tải lại.") from None
        net = InceptionResnetV1(pretrained=None, classify=False)
        net.logits = torch.nn.Linear(512, VGGFACE2_CLASSES)     # file có cả lớp logits 8631 người của VGGFace2
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        return net.eval()


class FaceNet:
    """Trích embedding khuôn mặt bằng FaceNet pretrained (InceptionResnetV1, trọng số VGGFace2).

    Khác PCA và LDA: mạng KHÔNG học gì từ dữ liệu đưa vào. Mọi tham số (trọng số) đã được học
    từ VGGFace2 (~3,3 triệu ảnh, ~9 nghìn người). fit() chỉ nạp mạng; vì vậy TH1 = TH2.

    Ảnh ORL đã là ảnh mặt chính diện cắt sát (112x92), nên chỉ cần đệm hai bên cho vuông
    (112x112) rồi resize về 160x160, giữ nguyên tỉ lệ khuôn mặt. Trên ORL cách này cho kết quả
    tốt nhất (0 lỗi ở 1 ảnh/người), hơn cả resize thẳng lẫn dò mặt bằng MTCNN.

    Tham số
    -------
    batch     : số ảnh chạy qua mạng mỗi lần.
    use_cache : True = nhớ embedding theo md5 của ảnh, ảnh đã gặp không chạy mạng lại.

    Đầu vào của transform: ảnh xám GỐC (N, H, W) uint8 0..255, KHÔNG cân bằng histogram
    (mạng được huấn luyện trên ảnh tự nhiên), đã cắt sát mặt như ORL.

    Thuộc tính sau khi fit
    ----------------------
    model_     : InceptionResnetV1 ở chế độ eval.
    load_time_ : số giây nạp trọng số (lần nạp đầu tiên trong tiến trình).
    timing_    : sau mỗi lần transform, {"prep_s", "net_s", "n"} thời gian chuẩn bị ảnh và chạy
                 mạng cho các ảnh vừa tính (ảnh lấy từ bộ đệm không tính).
    """

    SIZE = 160
    _models = {}      # dùng chung mọi đối tượng: trọng số chỉ nạp một lần
    _cache = {}       # md5 ảnh -> embedding; dùng chung vì cross_validate tạo đối tượng mới mỗi fold

    def __init__(self, batch=32, use_cache=True):
        self.batch = batch
        self.use_cache = use_cache

    def fit(self, images=None, y=None):
        """Nạp mạng. images, y không được dùng: giữ để cùng giao diện fit(images, y) với các luồng khác."""
        import torch
        if "net" not in FaceNet._models:
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            t = time.perf_counter()
            # Lần đầu thư viện tự tải trọng số 
            FaceNet._models["net"] = _load_net()
            FaceNet._models["load_s"] = time.perf_counter() - t
        self.model_ = FaceNet._models["net"]
        self.load_time_ = FaceNet._models["load_s"]
        return self

    def transform(self, images):
        """(N, H, W) uint8 ảnh gốc -> (N, 512) embedding đã chuẩn hoá L2."""
        if not hasattr(self, "model_"):
            raise RuntimeError("Gọi fit() trước transform().")
        images = np.asarray(images)
        if images.ndim == 2:
            images = images[None]
        if images.dtype != np.uint8:
            raise TypeError(f"Cần ảnh gốc uint8 0..255 (chưa cân bằng histogram), nhận {images.dtype}")

        self.timing_ = {"prep_s": 0.0, "net_s": 0.0, "n": 0}
        if not self.use_cache:
            return self._embed(images)
        keys = self._keys(images)
        missing = [i for i, k in enumerate(keys) if k not in FaceNet._cache]
        if missing:
            E = self._embed(images[missing])
            FaceNet._cache.update(zip([keys[i] for i in missing], E))
        return np.stack([FaceNet._cache[k] for k in keys])

    def fit_transform(self, images, y=None):
        return self.fit(images, y).transform(images)

    def _embed(self, images):
        # Bước 1: đệm hai bên cho vuông rồi resize về 160x160.
        t0 = time.perf_counter()
        faces = self.prepare(images)
        t1 = time.perf_counter()

        # Bước 2: ảnh xám -> 3 kênh R = G = B, chuẩn hoá (x - 127.5) / 128
        #         (đúng hàm fixed_image_standardization của facenet-pytorch).
        # Bước 3: chạy mạng ở chế độ eval, không tính gradient.
        import torch
        out = []
        for i in range(0, len(faces), self.batch):
            x = torch.from_numpy(faces[i:i + self.batch]).float()[:, None].repeat(1, 3, 1, 1)
            x = (x - 127.5) / 128.0
            with torch.no_grad():
                out.append(self.model_(x).numpy())
        E = np.concatenate(out)

        # Bước 4: chuẩn hoá L2 
        #         Sau bước này cosine và Euclid cho cùng thứ tự láng giềng: ||a-b||^2 = 2 - 2cos(a,b).
        E = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
        self.timing_ = {"prep_s": t1 - t0, "net_s": time.perf_counter() - t1, "n": len(images)}
        return E

    # ------------------------------------------------------------------ chuẩn bị ảnh
    def prepare(self, images):
        """(N, H, W) uint8 -> (N, 160, 160) uint8: đệm hai bên cho vuông (lặp cột biên), rồi resize.

        Với ORL 112x92: thêm 10 cột mỗi bên thành 112x112, rồi resize song tuyến tính lên 160x160
        (dùng src.preprocess.resize). Tỉ lệ khuôn mặt được giữ nguyên.
        """
        out = []
        for im in images:
            h, w = im.shape
            s = max(h, w)
            t, l = (s - h) // 2, (s - w) // 2
            sq = np.pad(im, ((t, s - h - t), (l, s - w - l)), mode="edge")
            out.append(resize(sq, (self.SIZE, self.SIZE)))
        return np.stack(out)

    def _keys(self, images):
        return ["pad:" + hashlib.md5(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images]

    def precompute(self, images, cache_file):
        """Tính embedding cả tập một lần và lưu .npz; lần sau nạp lại nếu đúng các ảnh đó."""
        if not hasattr(self, "model_"):
            self.fit()
        images = np.asarray(images, dtype=np.uint8)
        keys = self._keys(images)
        path = Path(cache_file)
        if path.exists():
            z = np.load(path, allow_pickle=False)
            if list(z["keys"]) == keys:
                FaceNet._cache.update(zip(keys, z["emb"]))
                self.timing_ = {"prep_s": float(z["prep_s"]), "net_s": float(z["net_s"]), "n": len(images)}
                return z["emb"]
        E = self._embed(images)
        FaceNet._cache.update(zip(keys, E))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(keys), emb=E, prep_s=self.timing_["prep_s"], net_s=self.timing_["net_s"])
        return E