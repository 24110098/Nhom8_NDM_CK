"""Sơ đồ pipeline có ảnh thật của từng bước (HTML + CSS, ảnh nhúng base64).

Mỗi khối là một bước xử lý trên CHÍNH khuôn mặt đầu vào, kèm thời gian đo được.
Các khối hiện ra lần lượt (CSS animation-delay) để người xem thấy dữ liệu chảy qua pipeline.
"""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw

try:
    from matplotlib import colormaps as _cmaps
    _VIRIDIS = _cmaps["viridis"]
except Exception:                                   # matplotlib cũ
    from matplotlib import cm as _cm
    _VIRIDIS = _cm.get_cmap("viridis")


def to_png64(img, height=110):
    """Ảnh numpy (xám hoặc RGB, uint8 hoặc [0,1]) -> chuỗi base64 PNG, cao `height` px."""
    a = np.asarray(img)
    if a.dtype.kind == "f":
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a)
    w = max(1, int(im.width * height / im.height))
    im = im.resize((w, height), Image.NEAREST if max(a.shape[:2]) < 120 else Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def colorize(codes, vmax=58):
    """Ảnh mã LBP -> ảnh màu viridis (để nhìn rõ các nhãn khác nhau)."""
    return (_VIRIDIS(np.asarray(codes, float) / vmax)[..., :3] * 255).astype(np.uint8)


def barcode(vec, width=92, height=112):
    """Vector đặc trưng vẽ thành "mã vạch": mỗi cột là một chiều, màu theo giá trị (đã chuẩn hoá)."""
    v = np.asarray(vec, float).ravel()
    if v.size == 0:
        return np.zeros((height, width, 3), np.uint8)
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    t = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
    cols = (_VIRIDIS(t)[:, :3] * 255).astype(np.uint8)          # (D, 3)
    idx = np.linspace(0, len(v) - 1, width).astype(int)
    return np.repeat(cols[idx][None], height, axis=0)


def draw_boxes(img, boxes, width=1):
    """Vẽ các khung màu lên ảnh. boxes: list (x, y, w, h, (r, g, b))."""
    im = Image.fromarray(np.asarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y, w, h, c in boxes:
        d.rectangle([x, y, x + w, y + h], outline=tuple(c), width=width)
    return np.asarray(im)


CSS = """
<style>
.flow {display:flex; flex-wrap:wrap; align-items:stretch; gap:6px; margin:4px 0 10px 0;}
.flow .st {background:var(--secondary-background-color, #f6f7f9); border:1px solid rgba(128,128,128,.25);
  border-radius:10px; padding:6px 6px 4px 6px; text-align:center; width:128px;
  opacity:0; animation:flowIn .5s ease-out forwards;}
.flow .st img {height:110px; max-width:116px; object-fit:contain; border-radius:4px; image-rendering:pixelated;}
.flow .st .t {font-weight:600; font-size:.80rem; margin-top:3px; line-height:1.15;}
.flow .st .s {font-size:.70rem; opacity:.75; line-height:1.2;}
.flow .st .ms {font-size:.68rem; color:#e8112d; font-variant-numeric:tabular-nums;}
.flow .ar {align-self:center; font-size:1.3rem; opacity:0; animation:flowIn .4s ease-out forwards; color:#888;}
.flow .res {width:150px; border:2px solid #59a14f;}
.flow .st.skip {border-style:dashed;}
.flow .st.skip img {filter:grayscale(1); opacity:.55;}
.flow-h {font-weight:600; font-size:.86rem; margin:8px 0 0 0;}
.flow-h span {font-weight:400; opacity:.7; font-size:.78rem;}
.flow .res.bad {border-color:#e15759;}
@keyframes flowIn {from {opacity:0; transform:translateX(-8px);} to {opacity:1; transform:none;}}
</style>
"""


def flow_html(stages, delay=0.18):
    """stages: list dict(title, sub, img, ms=None, result=False, bad=False, skip=False).

    skip=True: bước bị bỏ qua với nguồn / cấu hình này (viền nét đứt, ảnh mờ)."""
    parts = [CSS, '<div class="flow">']
    for i, s in enumerate(stages):
        d = i * delay
        if i:
            parts.append(f'<div class="ar" style="animation-delay:{d - delay / 2:.2f}s">➜</div>')
        cls = "st res" + (" bad" if s.get("bad") else "") if s.get("result") else "st"
        if s.get("skip"):
            cls += " skip"
        ms = f'<div class="ms">{s["ms"]:.1f} ms</div>' if s.get("ms") is not None else ""
        parts.append(f'<div class="{cls}" style="animation-delay:{d:.2f}s">'
                     f'<img src="data:image/png;base64,{to_png64(s["img"])}"/>'
                     f'<div class="t">{s["title"]}</div><div class="s">{s.get("sub", "")}</div>{ms}</div>')
    parts.append("</div>")
    return "".join(parts)


def section_html(title, stages, note="", delay=0.18):
    """Một hàng của sơ đồ có tiêu đề, ví dụ "A. Nguồn → khuôn mặt"."""
    head = f'<div class="flow-h">{title}' + (f" <span>· {note}</span>" if note else "") + "</div>"
    return CSS + head + flow_html(stages, delay)[len(CSS):]
